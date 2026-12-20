"""Compare appearance continuity with other-day recognition on reviewed training groups."""
import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time

from arrival_absence import choose
from coat_ridge import CONFIG
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest
from recurring_views import unchanged
from reviewed_dataset import save, snapshot

METHODS = ("ridge","daily","retrieval","agreement")


def select(name,claims,keys,nearest):
    candidates = [k for k in keys if claims[k]==name]
    unique = candidates[0] if len(candidates)==1 else None
    return {"identity":unique, "both":nearest if nearest and unique==nearest else None}


def replay(groups,rows,vectors,predictions,check):
    index = {r["id"]:r for r in rows}
    if len(index)!=len(rows) or any(r["split"]!="train" for r in rows):
        raise ValueError("Training crops only")
    claims = {m:{} for m in METHODS}
    for r,p in zip(rows,predictions,strict=True):
        for m in METHODS:
            if p[m]:
                name,ref,_ = p[m]
                if (name not in NAMES or index[ref]["label"]!=name or
                        any(index[ref][k]==r[k] for k in ("session","day","related_group"))):
                    raise ValueError("Invalid other-day reference")
            claims[m][r["id"]] = p[m][0] if p[m] else None
    stats = defaultdict(Counter)
    by_name = defaultdict(lambda:defaultdict(Counter))
    errors = []
    seen = set()
    for i,g in enumerate(groups):
        if i%15==0:
            check()
        a,b,keys = g["prior"],g["target"],g["choices"]
        name = index[a]["label"]
        if (name not in NAMES or b in seen or name!=index[b]["label"] or b not in keys
                or index[a]["day"]!=index[b]["day"] or index[a]["session"]==index[b]["session"]
                or len(keys)<2 or any(index[k]["session"]!=index[b]["session"] for k in keys)
                or len({index[k]["label"] for k in keys})!=len(keys)):
            raise ValueError("Invalid comparison")
        seen.add(b)
        for missing,current in ((False,keys),(True,[k for k in keys if k!=b])):
            nearest = choose(a,current,vectors).get("nearest")
            if not missing and nearest!=g["winner"]:
                raise ValueError("Changed appearance baseline")
            results = {"appearance":nearest}
            for m,labels in claims.items():
                for rule,key in select(name,labels,current,nearest).items():
                    results[m+"_"+rule] = key
                if nearest and nearest!=b:
                    prefix = "missing_" if missing else "present_"
                    verdict = ("agree" if labels[nearest]==name else "silent" if not labels[nearest]
                               else "correct_peer" if labels[nearest]==index[nearest]["label"] else "other")
                    stats[m+"_handoff"][prefix+verdict]+=1
            for rule,key in results.items():
                outcome = (("false" if key else "rejected") if missing else
                           "held" if not key else "correct" if key==b else "wrong")
                stats[rule][outcome]+=1
                by_name[rule][name][outcome]+=1
                if key and key!=b and rule!="appearance":
                    errors.append(dict(rule=rule,missing=missing,prior=a,target=b,selected=key))
    return dict(stats=stats,by_name=by_name,errors=errors)


def run(folder,store,check):
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        item = load(name)
        if item.pop("checksum")!=digest(item):
            raise ValueError("Changed "+name)
        return item
    manifest = load("manifest")
    rows,_ = partition(manifest,load("similarity"))
    base = checked("recurring-baseline")
    quality = checked("arrival-quality")
    previous = checked("arrival-appearance")
    if (base["stage"]!="baseline" or base["ridge"]!=CONFIG or
            base["metadata"]["selection"]!=digest(rows) or previous["selection"]!=digest(rows)
            or base["metadata"]["version"]!=manifest["dataset_version"]
            or previous["version"]!=manifest["dataset_version"]
            or digest(previous)!=quality["source"] or digest(quality["vectors"])!=previous["features"]
            or set(base["models"])!={r["day"] for r in rows}):
        raise ValueError("Mismatched training replay")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
    verify()
    report = replay(quality["groups"],rows,quality["vectors"],base["predictions"],check)
    verify()
    report.update(source=digest(quality),baseline=digest(base),models=base["models"],
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  elapsed_s=time.monotonic()-start,timestamp=datetime.now(UTC).isoformat())
    save(folder/"arrival-identity.json",report | dict(checksum=digest(report)))
    print(report["elapsed_s"],json.dumps(report["stats"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(args.folder,Store(ROOT/config["database"],config),check)
