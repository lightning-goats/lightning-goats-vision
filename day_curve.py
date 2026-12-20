"""Compare all subsets of complete training days on fixed cross-day queries."""
from datetime import UTC, datetime
from itertools import combinations
import json
from math import comb
from pathlib import Path
import subprocess
import time

from coat_ridge import CONFIG, predict
from coat_validation import partition
from dashboard import ROOT, Store
from exposure_review import checked
from fit_guard import diagnostic
from recognition import NAMES, digest
from recurring_views import unchanged
from replay_inputs import cached_matrix
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def splits(rows):
    if any(r["split"]!="train" for r in rows) or len(rows)>320:
        raise ValueError("Bounded training export required")
    days=sorted(d for d in {r["day"] for r in rows}
                if set(NAMES)<={r["label"] for r in rows if r["day"]==d})
    if not 3<=len(days)<=5:
        raise ValueError("Expected three to five complete days")
    for day in days:
        test=[i for i,r in enumerate(rows) if r["day"]==day]
        related={(k,rows[i][k]) for i in test for k in ("session","related_group")}
        for size in range(1,len(days)):
            repeats=comb(len(days)-1,size)
            for dates in combinations([d for d in days if d!=day],size):
                fit=[i for i,r in enumerate(rows) if r["day"] in dates and
                     all((k,r[k]) not in related for k in ("session","related_group"))]
                if not set(NAMES)<={rows[i]["label"] for i in fit}:
                    raise ValueError("Missing identity after related exclusions")
                yield day,test,dates,fit,repeats


def summarize(trials):
    result={}
    for t in trials:
        size=len(t["dates"])
        part=result.setdefault(size,dict(repeats=t["repeats"],goats={
            n:dict(support=0,correct=0,false_calls=0,wrong_identity=0) for n in NAMES}))
        if part["repeats"]!=t["repeats"]:
            raise ValueError("Unequal query weights")
        for actual,claim in zip(t["actual"],t["calls"],strict=True):
            if actual in NAMES:
                row=part["goats"][actual]
                row["support"]+=1
                row["correct"]+=int(claim==actual)
                row["wrong_identity"]+=int(bool(claim) and claim!=actual)
            if claim and claim!=actual:
                part["goats"][claim]["false_calls"]+=1
    return result


def training_inputs(path,check):
    folder=path.parent
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    manifest,screen=[json.loads((folder/n).read_text()) for n in ("manifest.json","similarity.json")]
    gallery,_=partition(manifest,screen)
    base=checked(path)
    with store.connect() as db:
        records=[json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                          (s["id"],)).fetchone()[0]) for s in gallery]
    if (base["selection"]!=digest(gallery) or base["config"]!=CONFIG or base["omitted"] is not None
            or base["geometry"]!=digest(records) or base["version"]!=manifest["dataset_version"]):
        raise ValueError("Mismatched training export")
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed reviews")
    verify()
    marks=flags(records)
    matrix=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),base["feature_sha256"])
    return base,gallery,matrix,marks,records,verify


def run(path,check):
    start=time.monotonic()
    folder=path.parent
    base,gallery,matrix,marks,_,verify=training_inputs(path,check)
    trials=[]
    for day,test,dates,fit,repeats in splits(gallery):
        check()
        key,preds=predict([gallery[i] for i in fit],matrix[fit],matrix[test],[marks[i] for i in test])
        trials.append(dict(day=day,dates=dates,model=key,fit_size=len(fit),repeats=repeats,
                           ids=[gallery[i]["id"] for i in test],actual=[gallery[i]["label"] for i in test],
                           calls=[p["ridge"][0] if p["ridge"] else None for p in preds]))
    verify()
    summary=summarize(trials)
    report=dict(source=digest(base),config=CONFIG,trials=trials,summary=summary,seed=None,
                version=base["version"],timestamp=datetime.now(UTC).isoformat(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    save(folder/("day-curve-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],summary)


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(Path(sys.argv[1]),check)
