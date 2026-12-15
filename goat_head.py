"""Private single-class adaptation of the final MegaDetector classifiers."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image

from dashboard import ROOT
from detection import create_session, MEGADETECTOR, prepare, Proposal, source_box, suppress, views
from detector_audit import match
from detector_features import instrument, overlaps, unpack
from detector_dataset import examples
from gpu_trace import trace_summary
from host_pressure import obs_running
from recognition import digest
from scene_audit import scores
from vision_control import collection_allowed

RECIPE = dict(seed=1729, steps=160, rate=.04, penalty=.002, positive=.55, negative=.25,
              positives_per_target=6, negatives_per_level=48, cutoff=.4, max_training=256)


def sample(outputs,heads,padding,labels,rng):
    boxes,features,levels,_ = unpack(outputs,heads)
    overlap = overlaps(boxes,padding,labels)
    peak = overlap.max(axis=0,initial=0)
    selected = np.zeros(len(boxes),dtype=bool)
    for values in overlap:
        candidates = np.flatnonzero(values >= RECIPE["positive"])
        order = np.argsort(-values[candidates],kind="stable")
        selected[candidates[order[:RECIPE["positives_per_target"]]]] = True
    logits = outputs[2][0,:,0]
    result = []
    for level in range(len(heads)):
        positive = np.flatnonzero(selected & (levels==level))
        negative = np.flatnonzero((peak < RECIPE["negative"]) & (levels==level))
        count = RECIPE["negatives_per_level"]
        ranked = negative[np.argsort(-logits[negative],kind="stable")]
        hard,rest = ranked[:count//2],ranked[count//2:]
        other = rng.choice(rest,size=min(len(rest),count-len(hard)),replace=False)
        indices = np.concatenate([positive,hard,other])
        result.append((features[indices],selected[indices].astype(float)))
    return result


def fit_level(batches,original,checkpoint):
    """Fit a regularized logistic classifier. Sparse levels keep the pretrained head."""
    x,y = (np.concatenate(blocks) for blocks in zip(*batches))
    count = int(y.sum())
    info = dict(positive=count,negative=len(y)-count,adapted=False)
    if count == 0 or count == len(y):
        return None,info
    mean = x.mean(axis=0,dtype=float)
    scale = np.maximum(x.std(axis=0,dtype=float),.01)
    z = (x-mean)/scale
    weight,bias = original
    initial = np.r_[weight[0]*scale,weight[0]@mean + bias[0]]
    theta = initial.copy()
    # Give all positives together the same weight as all sampled negatives.
    importance = np.where(y>0,.5/count,.5/(len(y)-count))
    first,second = np.zeros_like(theta),np.zeros_like(theta)
    for step in range(1,RECIPE["steps"]+1):
        checkpoint()
        logits = z@theta[:-1]+theta[-1]
        errors = (1/(1+np.exp(-np.clip(logits,-60,60)))-y)*importance
        gradient = np.r_[z.T@errors,errors.sum()]
        gradient[:-1] += RECIPE["penalty"]*(theta[:-1]-initial[:-1])
        first = .9*first+.1*gradient
        second = .999*second+.001*gradient**2
        theta -= RECIPE["rate"]*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)
    w = theta[:-1]/scale
    candidate = np.r_[w,theta[-1]-w@mean].astype(np.float32)
    if not np.isfinite(candidate).all():
        raise ValueError("Invalid candidate parameters")
    return candidate.tolist(),info | {"adapted":True}


def apply(weights,parameters):
    """Rebuild a private candidate from the exact parent and three compact updates."""
    import onnx
    if sha256(weights).hexdigest()!=MEGADETECTOR or len(parameters)!=3:
        raise ValueError("Invalid detector parent or head count")
    model = onnx.load_model_from_string(weights)
    initial = {v.name:v for v in model.graph.initializer}
    for i,values in enumerate(parameters):
        if values is None:
            continue
        vector = np.asarray(values,dtype=np.float32)
        if vector.shape!=(129,) or not np.isfinite(vector).all():
            raise ValueError("Invalid head vector")
        prefix = f"model.model.22.heads.{i}.class_conv.2."
        for key,update in (("weight",vector[:-1,None,None]),("bias",vector[-1])):
            tensor = initial[prefix+key]
            array = onnx.numpy_helper.to_array(tensor).copy()
            array[0] = update
            tensor.CopyFrom(onnx.numpy_helper.from_array(array,name=tensor.name))
    return model.SerializeToString()


def decode_view(final,padding,region):
    proposals = []
    for x,y,r,b,score,label in final[0]:
        if label==0 and score>=RECIPE["cutoff"]:
            box = source_box((x,y,r,b),padding,region)
            if box[2]>box[0] and box[3]>box[1]:
                proposals.append(Proposal(box,float(score)))
    return proposals


def measure(proposals,size,labels):
    w,h = size
    targets = [[round((x-a/2)*w),round((y-b/2)*h),round((x+a/2)*w),round((y+b/2)*h)]
               for _,x,y,a,b in labels]
    kept = [dict(box=p.box,score=p.score) for p in suppress(proposals)]
    hits = set(match(targets,kept))
    small = {i for i,(x,y,r,b) in enumerate(targets) if 100*(r-x)*(b-y)<w*h}
    group = len(targets)>=3
    counts = scores(targets,kept) | dict(small=len(small),small_hits=len(small & hits),
        larger=len(targets)-len(small),larger_hits=len(hits-small),group_frames=int(group),
        group_targets=len(targets) if group else 0,group_hits=len(hits) if group else 0,
        empty_flagged=int(not targets and bool(kept)))
    return dict(counts=counts,matched=sorted(hits),detections=kept)


def validation_frame(image,labels,forward):
    """Keep the full-view result before global suppression across all five views."""
    proposals = []
    result = {}
    for index,region in enumerate(views(*image.size,tiled=True)):
        final,padding = forward(image.crop(region))
        proposals.extend(decode_view(final,padding,region))
        if index==0:
            result["full"] = measure(proposals,image.size,labels)
    result["tiled"] = measure(proposals,image.size,labels)
    return result


def compare_frames(baseline,candidate):
    if not baseline or set(baseline)!=set(candidate):
        raise ValueError("Validation receipts differ or are empty")
    result = {}
    for layout in ("full","tiled"):
        gains = losses = both = neither = 0
        for key,frame in baseline.items():
            other = candidate[key]
            if frame["annotation"]!=other["annotation"]:
                raise ValueError("Validation annotations changed")
            old,new = set(frame[layout]["matched"]),set(other[layout]["matched"])
            gains += len(new-old)
            losses += len(old-new)
            both += len(old & new)
            neither += frame[layout]["counts"]["targets"]-len(old|new)
        def totals(rows):
            counts = [v[layout]["counts"] for v in rows.values()]
            return {k:sum(row[k] for row in counts) for k in counts[0]}
        result[layout] = dict(baseline=totals(baseline),candidate=totals(candidate),
                              gained=gains,lost=losses,both=both,neither=neither)
    return result


def run(store,manifest,checkpoint):
    from profile_trial import available
    from snapshot_review import SnapshotGuard
    guard = SnapshotGuard()
    def safe():
        checkpoint()
        if obs_running() or not collection_allowed():
            raise RuntimeError("Offline detector training only")
    def gpu():
        safe()
        available()
        guard()
        safe()
        available()

    safe()
    start = time.monotonic()
    parent = (ROOT/"local/models/mdv6.onnx").read_bytes()
    graph,heads = instrument(parent)
    rng = np.random.default_rng(RECIPE["seed"])
    samples = []
    traces = []
    runs = {}
    with TemporaryDirectory() as folder:
        def load(model):
            gpu()
            return create_session(model,"cuda",Path(folder)/"profile")
        def forward(session,image,first):
            tensor,padding = prepare(image)
            gpu()
            output = session.run(None,{"images":tensor})
            if first:
                trace = Path(session.end_profiling())
                traces.append(trace_summary(json.loads(trace.read_text())))
                trace.unlink()
            return output,padding

        session = load(graph)
        for raw,labels in examples(store,manifest,"train"):
            if len(samples)>=RECIPE["max_training"]:
                raise ValueError("Training sample limit exceeded")
            with Image.open(BytesIO(raw),formats=["JPEG"]) as frame:
                output,padding = forward(session,frame.convert("RGB"),not samples)
            samples.append(sample(output,heads,padding,labels,rng))
        del session,graph
        if not samples:
            raise ValueError("No training frames")
        levels = [fit_level(batch,head,safe) for batch,head in zip(zip(*samples),heads,strict=True)]
        parameters,stats = zip(*levels)
        if not any(p is not None for p in parameters):
            raise ValueError("No trainable levels")
        safe()
        candidate = apply(parent,parameters)
        for name,model in (("baseline",parent),("candidate",candidate)):
            session = load(model)
            rows = {}
            for raw,labels in examples(store,manifest,"validation"):
                calls = []
                def view(image):
                    output,padding = forward(session,image,not rows and not calls)
                    calls.append(True)
                    return output[0],padding
                with Image.open(BytesIO(raw),formats=["JPEG"]) as frame:
                    report = validation_frame(frame.convert("RGB"),labels,view)
                rows[sha256(raw).hexdigest()] = report | {"annotation":digest(labels)}
            del session
            if not rows:
                raise ValueError("No validation images")
            runs[name] = rows
    safe()
    return dict(kind="private-goat-head",dataset=manifest["version"],recipe=RECIPE,
                parent=MEGADETECTOR,model=sha256(candidate).hexdigest(),parameters=parameters,
                parameter_digest=digest(parameters),training_frames=len(samples),levels=stats,
                traces=traces,validation=compare_frames(runs["baseline"],runs["candidate"]),
                frames=runs,elapsed_s=round(time.monotonic()-start,3))
