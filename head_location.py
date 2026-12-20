"""Private day-held-out head localization on screened training crops only."""
from collections import Counter
from hashlib import sha256
from io import BytesIO

from head_region_probe import selection
from recognition import digest

CONFIG = dict(sides=[6,9,12,15], step=2, cells=24, positive=.5, negative=.2,
              ridge=.01, minimum=.8, hard_per_image=3, seed=None)


def windows(raw):
    """Scan square windows on an aspect-preserving grid. No annotation inputs."""
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw), formats=["PNG"]) as source:
        width,height = source.size
        scale = CONFIG["cells"]/max(width,height)
        w,h = max(6,round(width*scale)),max(6,round(height*scale))
        gray = np.asarray(source.convert("L").resize((4*w,4*h),Image.Resampling.BILINEAR),float)
    dy,dx = np.gradient(gray)
    bins = np.floor(np.arctan2(dy,dx)*8/np.pi+.5).astype(int)%8
    hist = np.eye(8)[bins]*np.hypot(dx,dy)[:,:,None]
    cells = hist.reshape(h,4,w,4,8).mean((1,3))
    integral = np.pad(cells.cumsum(0).cumsum(1),((1,0),(1,0),(0,0)))
    positions, patches, boxes = [],[],[]
    for side in CONFIG["sides"]:
        if side>min(w,h):
            continue
        def starts(n):
            return np.unique(np.r_[0:n-side:CONFIG["step"],n-side])
        x,y = (v.ravel() for v in np.meshgrid(starts(w),starts(h)))
        block = side//3
        xx = x[:,None,None]+np.arange(4)[None,None,:]*block
        yy = y[:,None,None]+np.arange(4)[None,:,None]*block
        bands = np.diff(np.diff(integral[yy,xx],axis=1),axis=2)/block**2
        patches.append((bands/np.sqrt((bands**2).sum(3,keepdims=True)+16)).reshape(len(x),-1))
        u,v = abs((x+side/2)/w-.5)*2,(y+side/2)/h
        positions.append(np.column_stack([u,v,u*u,v*v,u*v, np.full(len(x),side/24)]))
        boxes.append(np.rint(np.column_stack([x*width/w,y*height/h,
                                              (x+side)*width/w,(y+side)*height/h])).astype(int))
    return np.vstack(boxes),np.vstack(positions),np.vstack(patches)


def overlaps(boxes, target, size):
    import numpy as np
    if target is None:
        return np.zeros(len(boxes))
    if (not isinstance(target,list) or len(target)!=4 or any(type(v)!=int for v in target)
            or not 0<=target[0]<target[2]<=size[0] or not 0<=target[1]<target[3]<=size[1]):
        raise ValueError("Invalid target")
    lo,hi = np.maximum(boxes[:,:2],target[:2]),np.minimum(boxes[:,2:],target[2:])
    area = np.maximum(hi-lo,0).prod(1)
    union = (boxes[:,2:]-boxes[:,:2]).prod(1)+(target[2]-target[0])*(target[3]-target[1])-area
    return area/union


def fit(x, iou, hard=None):
    """Balanced least squares with unpenalized intercept and an IoU gray zone."""
    import numpy as np
    pos,neg = x[iou>=CONFIG["positive"]],x[iou<=CONFIG["negative"]]
    if not len(pos) or not len(neg):
        raise ValueError("Need both classes on other days")
    if hard is not None:
        # Give the strongest distractors half of the total negative mass.
        copies = max(1,round(len(neg)/len(hard)))
        neg = np.vstack([neg,np.tile(hard,(copies,1))])
    center = (pos.mean(0)+neg.mean(0))/2
    a,b = pos-center,neg-center
    gram = .5*(a.T@a/len(a)+b.T@b/len(b))
    gram.flat[::len(gram)+1] += CONFIG["ridge"]
    weights = np.linalg.solve(gram,.25*(pos.mean(0)-neg.mean(0)))
    return weights,float(.5-center@weights)


def compare(gallery, boxes, read, check):
    rows = selection(gallery)
    if not rows or set(boxes)!={r["id"] for r in rows}:
        raise ValueError("Need exact training selection")
    return locate(rows, boxes, read, check)


def eligible(rows, day, references, queries):
    excluded = {(k, r[k]) for r in rows if r["day"] == day and r["id"] in queries
                for k in ("session", "related_group")}
    return [i for i, r in enumerate(rows) if r["day"] != day and r["id"] in references
            and all((k, r[k]) not in excluded for k in ("session", "related_group"))]


def align_patches(patches, boxes, width):
    """Reflect right-side candidates toward the left edge, without using annotations."""
    import numpy as np
    right = boxes[:, 0] + boxes[:, 2] > width
    result = patches.copy()
    # A horizontal reflection takes unsigned gradient angle theta to pi - theta.
    grid = patches[right].reshape(-1, 3, 3, 8)
    result[right] = grid[:, :, ::-1, :][:, :, :, (-np.arange(8)) % 8].reshape(-1, 72)
    return result


def locate(rows, boxes, read, check, *, references=None, queries=None, aligned=False, validation=False):
    import numpy as np
    if validation:
        if (not references or not queries or references & queries
                or any(r["split"] != ("train" if r["id"] in references else "validation")
                       for r in rows)
                or any(boxes.get(i) is not None for i in queries)):
            raise ValueError("Expected independent validation queries")
        for key in ("day", "session", "related_group"):
            if ({r[key] for r in rows if r["id"] in references}
                    & {r[key] for r in rows if r["id"] in queries}):
                raise ValueError("Overlapping validation inputs")
    elif not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Training only")
    separate = references is not None or queries is not None
    if separate:
        if (not references or not queries or len(rows) > 160 or len(rows) != len(boxes)
                or set(boxes) != references | queries or {r["id"] for r in rows} != set(boxes)
                or any(not r["session"] or not r["related_group"]
                       for r in rows)):
            raise ValueError("Need complete independent training inputs")
    data = []
    for i,row in enumerate(rows):
        if i%8==0:
            check()
        raw = read(row["id"])
        if not raw or sha256(raw).hexdigest()!=row["id"]:
            raise ValueError("Changed crop")
        proposals,location,patch = windows(raw)
        size = (int.from_bytes(raw[16:20],"big"),int.from_bytes(raw[20:24],"big"))
        truth = overlaps(proposals,boxes[row["id"]],size)
        if aligned:
            patch = align_patches(patch, proposals, size[0])
        joined = np.hstack([location,patch])
        data.append((proposals,truth,dict(position=location,appearance=patch,
                                         combined=joined,mined=joined)))
    config = CONFIG | dict(aligned=True) if aligned else CONFIG
    predictions,models = [],{}
    for day in sorted({r["day"] for r in rows if not separate or r["id"] in queries}):
        train = (eligible(rows, day, references, queries) if separate else
                 [i for i,r in enumerate(rows) if r["day"]!=day])
        if not train:
            raise ValueError("Need independent training days")
        y = np.concatenate([data[i][1] for i in train])
        models[day] = {}
        for method in (("combined", "mined") if separate else data[0][2]):
            check()
            x = np.vstack([data[i][2][method] for i in train])
            weights,bias = fit(x,y)
            if method=="mined":
                hard = []
                for i in train:
                    _,overlap,values = data[i]
                    candidates = values[method][overlap<=CONFIG["negative"]]
                    order = (candidates@weights+bias).argsort(kind="stable")
                    hard.extend(candidates[order[-CONFIG["hard_per_image"]:]])
                check()
                weights,bias = fit(x,y,np.asarray(hard))
            models[day][method] = digest(dict(config=config, training=[rows[i]["id"] for i in train],
                                             weights=weights.tolist(),bias=bias))
            for r,(regions,truth,vectors) in zip(rows,data,strict=True):
                if r["day"]!=day or (separate and r["id"] not in queries):
                    continue
                scores = vectors[method]@weights+bias
                best = int(scores.argmax())
                predictions.append(dict(method=method,id=r["id"],day=day,box=regions[best].tolist(),
                                        visible=boxes[r["id"]] is not None,score=float(scores[best]),
                                        iou=float(truth[best]),oracle=float(truth.max())))
    summary = {}
    for method in sorted({p["method"] for p in predictions}):
        counts = Counter()
        for p in predictions:
            if p["method"]!=method:
                continue
            accepted = p["score"]>=CONFIG["minimum"]
            if p["visible"]:
                counts["visible"]+=1
                counts["possible"]+=int(p["oracle"]>=.5)
                counts["hits"]+=int(p["iou"]>=.5)
                counts["accepted_hits"]+=int(accepted and p["iou"]>=.5)
                counts["misplaced"]+=int(accepted and p["iou"]<.5)
            else:
                counts["unclear"]+=1
                counts["unclear_accepted"]+=int(accepted)
        summary[method] = dict(counts)
    return dict(config=config,selection=digest(boxes),models=models,summary=summary,predictions=predictions)


if __name__ == "__main__":
    from head_region_probe import run
    run(compare, "head-location.json", __doc__)
