"""Offline cross-day identity retrieval on frozen CUDA backbone activations."""
import argparse
from datetime import datetime, UTC
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from coat_probe import describe, evaluate
from dashboard import ROOT, Store
from fit_guard import healthy, public_stats, reserve_reader, timer_gap
from gpu_trace import trace_summary
from recognition import digest, split_membership
from reviewed_dataset import FEATURE_VERSION, save, snapshot

BATCH = 16
EDGE = 128
LAYERS = (4, 6, 8)


def backbone(weights):
    """Extract just the feed-forward feature stages of the pinned detector."""
    import onnx
    from detection import MEGADETECTOR
    if sha256(weights).hexdigest() != MEGADETECTOR:
        raise ValueError("Expected the pinned detector")
    model = onnx.load_model_from_string(weights)
    graph = model.graph
    outputs = [f"/model/model.{i}/conv4/act/Mul_output_0" for i in LAYERS]
    required = set(outputs)
    nodes = []
    for node in reversed(graph.node):
        if required.intersection(node.output):
            nodes.append(node)
            required.update(node.input)
    params = [v for v in graph.initializer if v.name in required]
    del graph.node[:], graph.initializer[:], graph.output[:]
    graph.node.extend(reversed(nodes))
    graph.initializer.extend(params)
    for dim,n in zip(graph.input[0].type.tensor_type.shape.dim, (BATCH,3,EDGE,EDGE), strict=True):
        dim.dim_value = n
    for name in outputs:
        pooled = name+"_pool"
        graph.node.append(onnx.helper.make_node("GlobalAveragePool",[name],[pooled]))
        graph.output.append(onnx.helper.make_tensor_value_info(pooled,onnx.TensorProto.FLOAT,[BATCH,None,1,1]))
    onnx.checker.check_model(model)
    return model.SerializeToString()


def samples_for(manifest, audit):
    version = digest({k:v for k,v in manifest.items() if k!="dataset_version"})
    if (manifest["dataset_version"] != version or manifest["synthetic"] is not False
            or manifest["embedding_revision"] != FEATURE_VERSION or audit["dataset_version"] != version
            or audit["final"] is not False or audit["counts"]["cross_split"]):
        raise ValueError("Need screened reviewed crops")
    rows = [s for s in split_membership(manifest)["train"] if s["id"] not in audit["repeated_training"]]
    if not 1 <= len(rows) <= 256:
        raise ValueError("Expected one to 256 training examples")
    return rows


def batch(rows, read):
    import numpy as np
    from PIL import Image
    if not 1<=len(rows)<=BATCH or any(s["split"]!="train" for s in rows):
        raise ValueError("Only a bounded training batch is allowed")
    inputs = np.zeros((BATCH,3,EDGE,EDGE),dtype=np.float32)
    for i,row in enumerate(rows):
        raw = read(row["id"])
        if not raw or sha256(raw).hexdigest()!=row["id"]:
            raise ValueError("Training crop changed")
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            w,h = image.size
            inner = image.crop((w//8,h//8,w-w//8,h-h//8)).convert("RGB")
            rgb = inner.resize((EDGE,EDGE),Image.Resampling.BILINEAR)
            inputs[i] = np.asarray(rgb,dtype=np.float32).transpose(2,0,1)/255
    return inputs


def descriptors(maps, count):
    import numpy as np
    if len(maps)!=len(LAYERS) or not 1<=count<=BATCH:
        raise ValueError("Unexpected backbone output")
    vectors = [{} for _ in range(count)]
    for layer,values in zip(LAYERS,maps,strict=True):
        if values.ndim!=4 or values.shape[0]!=BATCH or values.shape[2:]!=(1,1):
            raise ValueError("Unexpected pooled feature shape")
        rows = values[:count,:,0,0]
        norms = np.linalg.norm(rows,axis=1,keepdims=True)
        if not np.isfinite(norms).all() or (norms<=0).any():
            raise ValueError("Invalid activation")
        for result,row in zip(vectors,rows/norms,strict=True):
            result[str(layer)] = row
    for result in vectors:
        result["combined"] = np.concatenate(list(result.values())) / np.sqrt(len(LAYERS))
    return vectors


def extract(rows, read, check):
    from detection import create_session, MEGADETECTOR
    check()
    graph = backbone((ROOT/"local/models/mdv6.onnx").read_bytes())
    vectors, timings = [], []
    with TemporaryDirectory() as folder:
        check()
        session = create_session(graph,"cuda",Path(folder)/"trace")
        for i in range(0,len(rows),BATCH):
            part = rows[i:i+BATCH]
            pixels = batch(part, read)
            check()
            start = time.monotonic()
            maps = session.run(None,{"images":pixels})
            timings.append(round((time.monotonic()-start)*1000,2))
            if i == 0:
                trace = trace_summary(json.loads(Path(session.end_profiling()).read_text()))
            vectors.extend(descriptors(maps,len(part)))
    return vectors,dict(detector=MEGADETECTOR,graph=sha256(graph).hexdigest(),trace=trace,
                        forward_ms=timings,dimensions=[v.shape[1] for v in maps])


def fusion(rows, vectors, read, health):
    """Compare equal-weight cosine fusion with a strict agreement rule."""
    import numpy as np
    from recognition import score_predictions
    coat, joint = [], []
    for i,(row,vector) in enumerate(zip(rows,vectors,strict=True)):
        if i%16==0:
            health()
        raw = read(row["id"])
        if sha256(raw).hexdigest()!=row["id"]:
            raise ValueError("Crop changed during fusion")
        color = describe(raw)["combined"]
        coat.append(dict(combined=color))
        joint.append(dict(combined=np.concatenate((color,vector["combined"]))/np.sqrt(2)))
    claims = [{},{}]
    components = [evaluate(rows,values,health,claims=output)["combined"]
                  for values,output in zip((coat,vectors),claims,strict=True)]
    consensus = {}
    for key in ("0","3"):
        predictions = [(row,a if a==b else "Abstain",True)
                       for row,a,b in zip(rows,claims[0][key],claims[1][key],strict=True)]
        result = score_predictions(predictions)
        consensus[key] = result["confusion"]
    return dict(scores=evaluate(rows,joint,health),agreement=consensus,
                components=[dict(sha256=c["feature_sha256"],nearest=c["trials"],
                                 three=c["agreement"]["3"]) for c in components])


def run(folder, fuse=False):
    from profile_trial import available
    from snapshot_review import SnapshotGuard
    guard = SnapshotGuard()
    def health():
        available()
        if not healthy(public_stats(ROOT/"local/obs-counters.json")):
            raise RuntimeError("OBS unavailable or degraded")
    def check():
        health()
        guard()
        health()

    started = time.monotonic()
    if not timer_gap():
        raise RuntimeError("Camera timer gap too short")
    health()
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"],config)
    manifest = json.loads((folder/"manifest.json").read_text())
    audit = json.loads((folder/"similarity.json").read_text())
    rows = samples_for(manifest,audit)
    def verify():
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if snapshot(store,days,"America/Denver") != manifest:
            raise ValueError("Reviewed manifest changed")
    verify()
    vectors, info = extract(rows,store.crops.image,check)
    result = fusion(rows,vectors,store.crops.image,health) if fuse else dict(scores=evaluate(rows,vectors,health))
    verify()
    health()
    report = dict(info,version=manifest["dataset_version"],selection=digest(rows),
                  audit=digest(audit),count=len(rows),batch=BATCH,edge=EDGE,**result,
                  sampled_vram_mib=guard.initial["free_mib"]-guard.minimum_free,
                  timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-started,3),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
    save(folder/("backbone-fusion.json" if fuse else "backbone-probe.json"),report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("scores","agreement","components")}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--fuse",action="store_true")
    args = parser.parse_args()
    with reserve_reader(ROOT/"local") as acquired:
        if not acquired:
            raise RuntimeError("Camera work already in progress")
        run(args.folder,args.fuse)
