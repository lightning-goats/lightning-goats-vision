"""Replay the frozen coat variants on the reused validation day and missing targets."""
from datetime import datetime,UTC
import json
from pathlib import Path
import subprocess
import time

from coat_probe import coat_features,pixels
from coat_ridge import predict
from coat_validation import partition
from dashboard import ROOT,Store
from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from lighting_projection import basis,project
from missing_validation import score
from proposal_identity import receipts,score_boxes,measure
from recognition import digest
from replay_inputs import read_crops,check_budget
from reviewed_dataset import save
from vertical_coat import blend,transitions,CONFIG


def challenge(rows,preds):
    trials={}
    for method in ("ridge","agreement","daily"):
        item=score(rows,preds,method)
        item["transfers"]=sum(len(r["false"]) for r in item["missing"])
        trials[method]=item
    return trials


def run(source,cache,tags,check):
    import numpy as np
    start=time.monotonic()
    base,gallery,matrix,_,_,verify=training_inputs(source,check)
    data,notes=map(checked,(cache,tags))
    folder=source.parent
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    _,queries=partition(load("manifest"),load("similarity"))
    prior=load("proposal-identity")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    rows,reports=receipts(store,queries)
    check_budget(len(gallery),len(rows))
    if (prior["selection"]!=digest([gallery,rows,reports]) or prior["version"]!=base["version"]
            or prior["gallery_sha256"]!=base["feature_sha256"] or notes["selection"]!=digest(gallery)
            or data["source"]!=digest(base) or data["config"]!=CONFIG):
        raise ValueError("Mismatched validation archive")
    for field in ("day","session","related_group","id"):
        if {r[field] for r in queries}&{r[field] for r in gallery}:
            raise ValueError("Overlapping validation inputs")
    images=[pixels(raw)[0] for r,raw in read_crops(store,rows,check)]
    query=np.stack([coat_features(rgb)["combined"] for rgb in images])
    if measure(rows,score_boxes(gallery,rows,query@matrix.T)[-1])!=prior["guarded"]:
        raise ValueError("Reference retrieval replay changed")
    middle=blend(matrix,np.asarray(data["data"]),"middle")
    extra=blend(query,np.stack([transitions(rgb) for rgb in images]),"middle")
    q,counts=basis(gallery,middle,notes["lighting"])
    results={}
    for arm,train,test in (("baseline",matrix,query),("middle",middle,extra),
                           ("projected",project(middle,q),project(extra,q))):
        check()
        model,preds=predict(gallery,train,test,[set() for _ in rows])
        trials=challenge(rows,preds)
        results[arm]=dict(model=model,predictions=preds,trials=trials)
        print(arm,{k:(r["guarded"]["correct"],r["guarded"]["wrong"],r["transfers"]) for k,r in trials.items()})
    verify()
    if receipts(store,queries)!=(rows,reports):
        raise ValueError("Changed proposal reviews")
    report=dict(source=digest([prior,data,notes]),version=base["version"],evaluation=prior["evaluation_set"],
                seed=None,counts=counts,rows=rows,results=results,revision=subprocess.check_output(
                    ["git","rev-parse","HEAD"],text=True).strip(),timestamp=datetime.now(UTC).isoformat(),
                elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    check()
    save(folder/("projected-validation-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
