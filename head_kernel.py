"""Compare head localization using a Gaussian kernel with the original linear fit."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,UTC
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from coat_validation import partition
from dashboard import ROOT,Store
from fit_guard import diagnostic
from head_location import CONFIG,align_patches,fit,overlaps,windows
from recognition import digest
from recurring_views import select,unchanged
from replay_inputs import read_crops
from reviewed_dataset import save,snapshot

RECIPE = dict(ridge=.1,hard=2,spread=2,scale="median squared distance",seed=None)


def training_examples(features,weights,bias):
    """Sample a best positive, two high-scoring distractors and two spread negatives."""
    import numpy as np
    positive,negative = [],[]
    for x,truth in features:
        best = int(truth.argmax())
        if truth[best]>=CONFIG["positive"]:
            positive.append(x[best])
        neg = x[truth<=CONFIG["negative"]]
        if len(neg):
            order = np.argsort(-(neg@weights+bias),kind="stable")
            indices = set(order[:RECIPE["hard"]].tolist())
            indices.update(np.linspace(0,len(neg)-1,RECIPE["spread"],dtype=int))
            negative.extend(neg[sorted(indices)])
    if not positive or not negative:
        raise ValueError("Need both positive and negative windows")
    return np.vstack(positive+negative),np.r_[np.ones(len(positive)),np.zeros(len(negative))]


def distances(a,b):
    import numpy as np
    return np.maximum(0.,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)


def kernel_fit(x,y):
    import numpy as np
    if not np.isfinite(x).all() or set(y)!={0.,1.} or len(x)!=len(y):
        raise ValueError("Expected finite binary training data")
    d = distances(x,x)
    scale = float(np.median(d[np.triu_indices(len(x),1)]))
    if scale<=0:
        raise ValueError("No feature variation")
    k = np.exp(-d/scale)
    # Equal total loss weight per class with unpenalized intercept.
    k.flat[::len(k)+1] += RECIPE["ridge"]*2*np.where(y,y.sum(),len(y)-y.sum())/len(y)
    a,b = np.linalg.solve(k,np.column_stack((y,np.ones(len(y))))).T
    offset = float(a.sum()/b.sum())
    return scale,a-offset*b,offset


def compare(rows,data,baseline,check):
    import numpy as np
    predictions = []
    models = {}
    for day in sorted({r["day"] for r in rows}):
        check()
        train,test = select(rows,day,None,"baseline")
        selected = [(data[i][1],data[i][2]) for i in train]
        x = np.vstack([v for v,t in selected])
        y = np.concatenate([t for v,t in selected])
        w,b = fit(x,y)
        refs,targets = training_examples(selected,w,b)
        check()
        scale,alpha,offset = kernel_fit(refs,targets)
        models[day] = digest(dict(inputs=[rows[i]["id"] for i in train],
            recipe=RECIPE,scale=scale,alpha=alpha.tolist(),offset=offset,
            features=sha256(refs.tobytes()).hexdigest()))
        for j,i in enumerate(test):
            if j%10==0:
                check()
            key = rows[i]["id"]
            boxes,features,truth = data[i]
            k = np.exp(-distances(features,refs)/scale)
            scores = k@alpha+offset
            best = int(scores.argmax())
            old = baseline[key]
            if old["day"]!=day or abs(float(truth.max())-old["oracle"])>1e-8:
                raise ValueError("Changed proposal geometry")
            predictions.append(dict(id=key,visible=old["visible"],day=day,score=float(scores[best]),
                                    box=boxes[best].tolist(),iou=float(truth[best])))
    return predictions,models


def audit(rows,boxes,tags,predictions):
    names = {r["id"]:r["label"] for r in rows}
    if len(predictions)!=len(names) or {p["id"] for p in predictions}!=set(names):
        raise ValueError("Missing or repeated prediction")
    totals = defaultdict(Counter)
    for p in predictions:
        key = p["id"]
        b = boxes[key]
        if p["visible"]!=(b is not None):
            raise ValueError("Visibility mismatch")
        groups = ["all",names[key]]
        if key in tags:
            groups.extend(f"{i}:{c}" for i,c in enumerate(tags[key]))
        if b:
            size = max(b[2]-b[0],b[3]-b[1])
            groups.append("small" if size<40 else "medium" if size<80 else "large")
        outcome = "unclear" if not b else "hit" if p["iou"]>=.5 else "miss"
        for group in groups:
            totals[group][outcome]+=1
            if p["score"]>=CONFIG["minimum"]:
                totals[group]["accepted_"+outcome]+=1
    return dict(totals)


def run(store,folder,check):
    import numpy as np
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        r = load(name)
        if r.pop("checksum")!=digest(r):
            raise ValueError("Changed "+name)
        return r
    manifest = load("manifest")
    gallery,_ = partition(manifest,load("similarity"))
    tags,annotations,prior = [checked(n) for n in ("view-tags","ear-boxes","ear-locate")]
    boxes = annotations["boxes"]
    rows = [r for r in gallery if r["id"] in boxes]
    if (len(rows)!=len(boxes) or len(rows)>160 or annotations["selection"]!=digest(gallery)
            or prior["source"]!=digest([tags,annotations,manifest["dataset_version"]])
            or prior["location"]["config"]!=CONFIG | dict(aligned=True)):
        raise ValueError("Changed training data or features")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
    verify()
    baseline = {p["id"]:p for p in prior["location"]["predictions"] if p["method"]=="mined"}
    before = audit(rows,boxes,tags["views"],list(baseline.values()))
    data = []
    for r,raw in read_crops(store,rows,check):
        proposals,position,features = windows(raw)
        size = (int.from_bytes(raw[16:20],"big"),int.from_bytes(raw[20:24],"big"))
        x = np.hstack([position,align_patches(features,proposals,size[0])])
        data.append((proposals,x,overlaps(proposals,boxes[r["id"]],size)))
    predictions,models = compare(rows,data,baseline,check)
    after = audit(rows,boxes,tags["views"],predictions)
    verify()
    report = dict(source=digest(prior),models=models,config=RECIPE,predictions=predictions,
                  before=before,after=after,elapsed_s=time.monotonic()-start,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  timestamp=datetime.now(UTC).isoformat())
    save(folder/"head-kernel.json",report | dict(checksum=digest(report)))
    print(report["elapsed_s"],before["all"],after["all"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check)
