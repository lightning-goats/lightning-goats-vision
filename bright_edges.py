"""Measure query-only removal of contiguous bright edge colors across training dates."""
from collections import Counter
from datetime import datetime,UTC
import json
from pathlib import Path
import subprocess
import time

from coat_probe import coat_features,pixels
from coat_ridge import CONFIG,predict
from coat_validation import partition
from dashboard import Store,ROOT
from exposure_review import checked
from fit_guard import diagnostic
from recognition import digest
from replay_inputs import cached_matrix,read_crops
from reviewed_dataset import save,snapshot
from sequence_identity import frozen_replay
from visibility_audit import flags

RULE=dict(min_brightness=144,maximum_columns=12)
METHODS=("ridge","daily","agreement")


def transform(rgb,original):
    import numpy as np
    if rgb.shape!=(48,48,3) or original.shape!=(630,):
        raise ValueError("Unexpected descriptor dimensions")
    bright=rgb.mean(axis=2)>=RULE["min_brightness"]
    mask=np.ones((48,48),dtype=bool)
    n=RULE["maximum_columns"]
    for edge,keep in ((bright,mask),(bright[:,::-1],mask[:,::-1])):
        keep[:,:n]=~np.logical_and.accumulate(edge[:,:n],axis=1)
    count=int((~mask).sum())
    if not count:
        return original,count
    vector=original.copy()
    vector[:144]=coat_features(rgb,mask=mask)["combined"][:144]
    return vector,count


def label(p,method):
    return p[method][0] if p[method] else None


def tally(rows,method):
    counts=Counter()
    for row in rows:
        actual=row["actual"]
        before,after=row[method]
        for prefix,name in (("before",before),("after",after)):
            outcome="withheld" if name is None else "correct" if actual==name else "wrong"
            counts[prefix+"_"+outcome]+=1
        if before!=after:
            counts["changed"]+=1
            counts["lost"]+=int(before==actual)
            counts["gained"]+=int(after==actual)
            counts["avoided"]+=int(before is not None and before!=actual and after in (None,actual))
            counts["introduced"]+=int(after is not None and after!=actual and before in (None,actual))
    return counts


def run(store,path,check):
    import numpy as np
    start=time.monotonic()
    folder=path.parent
    prior=checked(path)
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest=load("manifest")
    gallery,_=partition(manifest,load("similarity"))
    old=prior["results"]["none"]
    if (digest(gallery)!=prior["selection"] or prior["omitted"] is not None
            or prior["config"]!=CONFIG or prior["version"]!=manifest["dataset_version"]):
        raise ValueError("Expected original five-goat fit")
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not frozen_replay(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reference revisions changed")
    verify()
    matrix=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),prior["feature_sha256"])
    with store.connect() as db:
        metadata=[json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                  for s in gallery]
    if digest(metadata)!=prior["geometry"]:
        raise ValueError("Changed provenance")
    marks=flags(metadata)
    queries=matrix.copy()
    rows=[]
    for i,(s,raw) in enumerate(read_crops(store,gallery,check)):
        rgb,_=pixels(raw)
        queries[i],removed=transform(rgb,matrix[i])
        rows.append(dict(id=s["id"],actual=s["label"],day=s["day"],removed=removed))
    for day in sorted({r["day"] for r in gallery}):
        check()
        test=[i for i,r in enumerate(gallery) if r["day"]==day]
        related={(k,gallery[i][k]) for i in test for k in ("session","related_group")}
        fit=[i for i,r in enumerate(gallery) if r["day"]!=day and
             not any((k,r[k]) in related for k in ("session","related_group"))]
        model,decisions=predict([gallery[i] for i in fit],matrix[fit],np.vstack((matrix[test],queries[test])),
                                [marks[i] for i in test]*2)
        if model!=old["models"][day]:
            raise ValueError("Fit differs")
        for i,before,after in zip(test,decisions[:len(test)],decisions[len(test):],strict=True):
            for method in METHODS:
                if label(before,method)!=label(old["predictions"][i],method):
                    raise ValueError("Baseline decision changed")
                rows[i][method]=[label(before,method),label(after,method)]
    verify()
    report=dict(source=digest(prior),rule=RULE,rows=rows,scores={m:tally(rows,m) for m in METHODS},
                elapsed_s=time.monotonic()-start,timestamp=datetime.now(UTC).isoformat(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    key=digest(report)
    save(folder/("bright-edges-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],sum(bool(r["removed"]) for r in rows),report["scores"])


if __name__=="__main__":
    import sys
    config=json.loads((ROOT/"config.json").read_text())
    with diagnostic(True) as check:
        run(Store(ROOT/config["database"],config),Path(sys.argv[1]),check)
