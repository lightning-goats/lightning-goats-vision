"""Audit thin repeated vertical bars against archived training-only decisions."""
from datetime import UTC, datetime
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from coat_validation import partition
from dashboard import ROOT, Store
from fence_probe import periodicity
from fit_guard import diagnostic
from recognition import digest
from recurring_views import unchanged
from replay_inputs import read_crops
from reviewed_dataset import save, snapshot


def response(raw):
    """Score four regularly spaced, locally contrasting lines with a common slant."""
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw),formats=["PNG"]) as image:
        grey = np.asarray(image.convert("L"),dtype=np.float32)
    h,w = grey.shape
    if min(h,w)<32:
        return None
    strip = grey[h//6:h-h//6]
    rows = np.arange(len(strip))[:,None]
    strength = 0.
    for drift in (-2,0,2):
        offsets = np.rint(np.linspace(-drift,drift,len(strip))).astype(int)
        view = strip[rows,np.arange(2,w-2)[None,:]+offsets[:,None]]
        center = view[:,2:-2]
        left,right = center-view[:,:-4],center-view[:,4:]
        contrast = np.where(left*right>0,np.minimum(abs(left),abs(right)),0)
        line = np.mean(np.minimum(contrast,40),axis=0)
        # Allow rounding the pitch to a half pixel and each site to one pixel.
        line = np.maximum.reduce([line[:-2],line[1:-1],line[2:]])
        for half in range(12,37):
            _,a,b,c = [round(i*half/2) for i in range(4)]
            n = len(line)-c
            if n<=0:
                break
            strength = max(strength,float(np.minimum.reduce(
                [line[:n],line[a:a+n],line[b:b+n],line[c:c+n]]).max()))
    return strength


def stats(gallery,results,blocked):
    rows = []
    for mode in ("none","goat","goat-day"):
        for method in ("ridge","daily"):
            hits = wrong = lost = avoided = 0
            for sample,pred,hide in zip(gallery,results[mode]["predictions"],blocked,strict=True):
                claim = pred[method]
                if not claim:
                    continue
                if sample["label"]==claim[0]:
                    hits += not hide
                    lost += hide
                else:
                    wrong += not hide
                    avoided += hide
            rows.append(dict(mode=mode,method=method,correct=hits,wrong=wrong,lost=lost,avoided=avoided))
    return rows


def run(folder,paths,check):
    start = time.monotonic()
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    manifest,audit=[json.loads((folder/name).read_text()) for name in ("manifest.json","similarity.json")]
    gallery,_=partition(manifest,audit)
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Training reviews changed")
    verify()
    records = []
    for path in paths:
        record=json.loads(path.read_text())
        if (record.pop("checksum")!=digest(record) or record["selection"]!=digest(gallery)
                or record["version"]!=manifest["dataset_version"]):
            raise ValueError("Mismatched training report")
        records.append(record)
    values = [dict(id=s["id"],old=periodicity(raw),wire=response(raw))
              for s,raw in read_crops(store,gallery,check)]
    verify()
    report = dict(version=manifest["dataset_version"],revision=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),timestamp=datetime.now(UTC).isoformat(),
        values=values,comparisons=[])
    for record in records:
        res=record["results"]
        for feature,limit in (("old",.35),("wire",8.),("wire",12.),("wire",16.)):
            blocked=[v[feature] is not None and v[feature]>=limit for v in values]
            scores=stats(gallery,res,blocked)
            print(record["omitted"],feature,limit,sum(blocked),[(s["lost"],s["avoided"]) for s in scores])
            report["comparisons"].append(dict(source=digest(record),feature=feature,
                                                limit=limit,scores=scores))
        for i,r in enumerate(res["goat"]["predictions"]):
            if (r["ridge"] and r["ridge"][0]=="Dexter" and not res["none"]["predictions"][i]["ridge"]):
                print(i,gallery[i]["label"],values[i]["old"],values[i]["wire"])
    report["elapsed_s"]=round(time.monotonic()-start,3)
    key=digest(report)
    save(folder/("wire-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    paths=list(map(Path,sys.argv[1:]))
    with diagnostic(True) as check:
        run(paths[0].parent,paths,check)
