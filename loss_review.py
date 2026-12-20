"""Show scripted loss durations and costs privately without retaining extra images."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from loss_timing import RULES,SETTINGS
from recognition import digest


def details(trials,rows):
    index={r["id"]:r for r in rows}
    if len(index)!=len(rows) or any(r["split"]!="train" for r in rows):
        raise ValueError("Expected training crops")
    cases=[]
    for t in trials:
        excluded=index[t["id"]]
        if excluded["label"]!=t["name"] or set(t["metrics"])!=set(RULES):
            raise ValueError("Loss mismatch")
        baseline=t["metrics"]["baseline"]["transfers"]
        if not baseline:
            if any(m["transfers"] for m in t["metrics"].values()):
                raise ValueError("Veto added a transfer")
            continue
        for key in sorted({v["id"] for v in baseline}):
            row=index[key]
            if (row["label"]==t["name"] or
                    any(row[k]!=excluded[k] for k in ("session","captured_utc"))):
                raise ValueError("Mixed loss pair")
            timeline={}
            for rule in RULES:
                ticks=[]
                for v in t["metrics"][rule]["transfers"]:
                    if v not in baseline or v["actual"]!=index[v["id"]]["label"] or not 0<=v["tick"]<SETTINGS["missing"]:
                        raise ValueError("Changed transfer")
                    if v["id"]==key:
                        ticks.append(v["tick"])
                timeline[rule]=ticks
            cases.append(dict(id=key,actual=row["label"],excluded=t["id"],name=t["name"],timeline=timeline))
    return cases


def publish(source,prior_path,paths):
    base,prior=checked(source),checked(prior_path)
    rows,_=partition(*[json.loads((source.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if prior["source"]!=digest(base) or base["selection"]!=digest(rows):
        raise ValueError("Changed training sample")
    groups={}
    revisions=set()
    stamps=[]
    for path in paths:
        report=checked(path)
        method=report["method"]
        if report["source"]!=digest(prior) or report["settings"]!=SETTINGS or method in groups:
            raise ValueError("Changed experiment")
        revisions.add(report["revision"])
        stamps.append(report["timestamp"])
        groups[method]=dict(totals=report["totals"],cases=details(report["trials"],rows),
                            trials=len(report["trials"]))
    if len(revisions)!=1 or set(groups)!={"ridge","agreement"}:
        raise ValueError("Expected a paired comparison")
    key="timing-"+digest(groups)[:18]
    record=dict(id=key,title="How long does the wrong name survive a missed detection?",
                status="Scripted training replay",timestamp=max(stamps),revision=revisions.pop(),
                recipe="Repeat still-photo votes at 5 Hz. Remove one detection for eight updates after three warm-up updates, then restore it.",
                input="These are scripted losses using reviewed training photos. No live video was scored.",
                result="Counts cover the eight missing updates only. Transfers count wrong names matching the removed goat. Other wrong names also count toward total errors.",
                decision="Compare the default with a two-pixel edge hold, one second of overlap history, both together and both with fresh votes required after holds.",
                next="Look for delayed errors after the overlap hold expires.",loss_panels=groups)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(Path(sys.argv[1]),Path(sys.argv[2]),list(map(Path,sys.argv[3:])))
