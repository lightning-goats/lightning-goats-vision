"""Check frozen detector features and localization on reviewed training scenes. No fitting."""

import argparse
from datetime import datetime, UTC
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image

from dashboard import ROOT, Store
from detection import create_session, MEGADETECTOR, prepare
from detector_dataset import examples
from gpu_trace import trace_summary
from recognition import digest


def instrument(weights):
    import onnx
    if sha256(weights).hexdigest() != MEGADETECTOR:
        raise ValueError("Expected pinned MegaDetector weights")
    graph = onnx.load_model_from_string(weights)
    initial = {v.name:v for v in graph.graph.initializer}
    def expose(name, shape):
        graph.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,shape))
    expose("boxes_clipped",[1,8400,4])
    expose("logits",[1,8400,3])
    heads = []
    for index,edge in enumerate((80,40,20)):
        prefix = f"model.model.22.heads.{index}.class_conv.2."
        node, = [n for n in graph.graph.node if n.op_type == "Conv" and n.input[1] == prefix+"weight"]
        matrix,bias = [onnx.numpy_helper.to_array(initial[name]) for name in node.input[1:]]
        if matrix.shape != (3,128,1,1) or bias.shape != (3,):
            raise ValueError("Unexpected classifier dimensions")
        heads.append((matrix[:,:,0,0],bias))
        expose(node.input[0],[1,128,edge,edge])
    return graph.SerializeToString(), heads


def unpack(outputs, heads):
    _,boxes,logits,*maps = outputs
    features,levels,replay = [],[],[]
    for level,(values,(weights,bias)) in enumerate(zip(maps,heads,strict=True)):
        rows = values[0].transpose(1,2,0).reshape(-1,128)
        replay.append(rows @ weights.T + bias)
        features.append(rows)
        levels.append(np.full(len(rows),level))
    error = np.abs(np.concatenate(replay)-logits[0])
    if not np.isfinite(error).all() or error.max() > .002 or not np.isfinite(boxes).all():
        raise ValueError("Frozen feature reconstruction mismatch")
    return boxes[0],np.concatenate(features),np.concatenate(levels),float(error.max())


def overlaps(boxes, padding, rows):
    """Compare normalized scene labels with decoded anchors in letterbox coordinates."""
    left,top,width,height = padding
    a,b,c,d = boxes.T
    a,c = np.clip([a,c],left,left+width)
    b,d = np.clip([b,d],top,top+height)
    area = np.maximum(0,c-a)*np.maximum(0,d-b)
    result = np.zeros((len(rows),len(boxes)),dtype=np.float32)
    for i,(_,x,y,w,h) in enumerate(rows):
        x,y,w,h = left+x*width,top+y*height,w*width,h*height
        intersection = (np.maximum(0,np.minimum(c,x+w/2)-np.maximum(a,x-w/2)) *
                        np.maximum(0,np.minimum(d,y+h/2)-np.maximum(b,y-h/2)))
        result[i] = intersection/(area+w*h-intersection)
    return result


def inspect(store,manifest,limit):
    from profile_trial import available
    from snapshot_review import SnapshotGuard
    guard = SnapshotGuard()
    def check():
        available()
        guard()
        available()

    if not 1 <= limit <= 5:
        raise ValueError("Select one to five training frames")
    check()
    graph,heads = instrument((ROOT/"local/models/mdv6.onnx").read_bytes())
    frames = []
    with TemporaryDirectory() as folder:
        check()
        session = create_session(graph,"cuda",Path(folder)/"trace")
        for raw,rows in examples(store,manifest,"train"):
            with Image.open(BytesIO(raw),formats=["JPEG"]) as image:
                tensor,padding = prepare(image.convert("RGB"))
            check()
            start = time.monotonic()
            outputs = session.run(None,{"images":tensor})
            elapsed = round((time.monotonic()-start)*1000,2)
            if not frames:
                trace = trace_summary(json.loads(Path(session.end_profiling()).read_text()))
            boxes,features,levels,error = unpack(outputs,heads)
            scores = overlaps(boxes,padding,rows)
            targets = [dict(small=w*h < .01,best=float(v.max()),eligible=int((v>=.5).sum()),
                            best_level=int(levels[v.argmax()])) for (_,x,y,w,h),v in zip(rows,scores)]
            frames.append(dict(source=sha256(raw).hexdigest(),forward_ms=elapsed,
                               logit_error=error,shape=features.shape,targets=targets))
            if len(frames)==limit:
                break
    if not frames:
        raise ValueError("No training receipts")
    return dict(timestamp=datetime.now(UTC).isoformat(),dataset=manifest["version"],
                graph=sha256(graph).hexdigest(),detector=MEGADETECTOR,trace=trace,
                selection=digest([f["source"] for f in frames]),frames=frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit",type=int,default=5)
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"],config)
    manifest = json.loads((store.path.parent/"detector-dataset.json").read_text())
    print(json.dumps(inspect(store,manifest,args.limit)))
