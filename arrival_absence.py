"""Remove the true candidate from reviewed groups to measure false continuations."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, UTC
import json
from pathlib import Path
import subprocess
import time

from arrival_quality import brightness, distance
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest
from recurring_views import unchanged
from reviewed_dataset import save, snapshot


def choose(prior,choices,vectors):
    if not choices or len(set(choices))!=len(choices):
        raise ValueError("Need distinct candidates")
    ranked = sorted((distance(vectors[prior],vectors[k]),k) for k in choices)
    best,key = ranked[0]
    other = min(1.,ranked[1][0]) if len(ranked)>1 else 1.
    if best>=other:
        return {}
    light = abs(brightness(vectors[prior])-brightness(vectors[key]))
    return {rule:key for rule,allowed in {
        "nearest":True, "margin":other-best>=.10,
        "margin_light":other-best>=.10 and light<.15,
        "margin_close":other-best>=.10 and best<=.60,
        "margin_multi":other-best>=.10 and len(choices)>1,
    }.items() if allowed}


def evaluate(groups,rows,vectors,check):
    labels = {r["id"]:r["label"] for r in rows}
    counts = defaultdict(Counter)
    failures = []
    for i,g in enumerate(groups):
        if i%20==0:
            check()
        a,b,keys = g["prior"],g["target"],g["choices"]
        if (labels[a]!=labels[b] or b not in keys or len(keys)<2
                or len({labels[k] for k in keys})!=len(keys)):
            raise ValueError("Invalid arrival group")
        present = choose(a,keys,vectors)
        absent = choose(a,[k for k in keys if k!=b],vectors)
        if present.get("nearest")!=g["winner"]:
            raise ValueError("Changed match")
        for rule in ("nearest","margin","margin_light","margin_close","margin_multi"):
            stats = counts[rule]
            stats["held" if rule not in present else "correct" if present[rule]==b else "wrong"]+=1
            stats["false" if rule in absent else "rejected"]+=1
            if len(keys)>2:
                stats["multi"]+=1
                stats["multi_false"]+=int(rule in absent)
        if "margin_close" in absent:
            failures.append([a,b,absent["margin_close"]])
    return dict(counts=dict(counts),failures=failures)


def publish(report,rows,store):
    index = {r["id"]:r for r in rows}
    cases = {}
    for ids in report["failures"]:
        a,b,c = [index[k] for k in ids]
        if (a["label"]!=b["label"] or b["label"]==c["label"] or b["session"]!=c["session"]
                or any(r["split"]!="train" for r in (a,b,c))):
            raise ValueError("Invalid absence example")
        cases.setdefault(a["label"],[dict(id=x["id"],label=x["label"],captured=x["captured_utc"])
                                     for x in (a,b,c)])
    key = "arrival-absence-"+digest([report["source"],report["counts"],report["failures"]])[:18]
    counts = report["counts"]
    metrics = counts["margin_close"]
    total = metrics.get("false",0)+metrics.get("rejected",0)
    record = dict(id=key,title="Appearance when the correct goat disappears",
                  timestamp=report["timestamp"],revision=report["revision"],
                  recipe="arrival_quality.py followed by arrival_absence.py",
                  status="Training diagnostic",input=f"{total} groups, synthetic equal distances. Remove the true candidate and repeat.",
                  result=f"With cost ≤ 0.60 and margin ≥ 0.10, {metrics.get('correct',0)} correct when present and {metrics.get('false',0)} false continuations when absent.",
                  decision="Do not use appearance alone to authorize names.",
                  next="Check fresh evidence after loss.",absence_cases=list(cases.values()),counts=counts)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,len(cases))


def run(folder,store,check):
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest = load("manifest")
    rows,_ = partition(manifest,load("similarity"))
    previous = load("arrival-appearance")
    quality = load("arrival-quality")
    source = quality.pop("checksum")
    if (digest(quality)!=source or previous.pop("checksum")!=quality["source"]
            or digest(previous)!=quality["source"] or previous["selection"]!=digest(rows)
            or previous["version"]!=manifest["dataset_version"]
            or digest(quality["vectors"])!=previous["features"]):
        raise ValueError("Changed input")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
    verify()
    report = evaluate(quality["groups"],rows,quality["vectors"],check)
    verify()
    report.update(source=source,revision=subprocess.check_output(
                  ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  elapsed_s=time.monotonic()-start,timestamp=datetime.now(UTC).isoformat())
    save(folder/"arrival-absence.json",report | dict(checksum=digest(report)))
    publish(report,rows,store)
    print(report["elapsed_s"],json.dumps(report["counts"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(args.folder,Store(ROOT/config["database"],config),check)
