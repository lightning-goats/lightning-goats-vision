"""Publish matched archived training diagnostics to the private comparison panel."""
import json
from pathlib import Path
import sys

from coat_ridge import CONFIG, summarize
from coat_validation import partition
from dashboard import ROOT, Store
from recognition import NAMES, digest


def entries(gallery, trials):
    by_name = {}
    for record in trials:
        trial = dict(record)
        if (trial.pop("checksum")!=digest(trial) or trial["config"]!=CONFIG
                or trial["selection"]!=digest(gallery) or trial["omitted"] in by_name
                or trial["omitted"] not in (None,*NAMES)):
            raise ValueError("Unmatched trials")
        by_name[trial["omitted"]] = trial
    base = by_name[None]
    for trial in by_name.values():
        if any(trial[k]!=base[k] for k in ("version","revision","geometry","feature_sha256")):
            raise ValueError("Different inputs")
    omissions = [n for n in NAMES if n in by_name]
    for mode in ("none","goat","goat-day"):
        def get(omitted):
            return by_name[omitted]["results"][mode]
        _,reports = summarize(gallery,gallery,get,omissions=omissions)
        for method in ("ridge","daily"):
            metrics = reports[method]
            correct = sum(r["correct"] for r in metrics["per_goat"].values())
            named = sum(r["named"] for r in metrics["per_goat"].values())
            yield dict(id="balance-"+digest([mode,method,metrics])[:18],
                       title=f"Training days · balance {mode} · {method}",recognition=metrics,
                       timestamp=base["timestamp"],revision=base["revision"],status="Training diagnostic",
                       recipe="balanced_coat.py · exclude query date and related groups",
                       input=f"{len(gallery)} training crops · omitted trials " + ", ".join(omissions),
                       result=f"{correct} correct, {named-correct} wrong, {len(gallery)-named} withheld",
                       decision="No promotion. Check new mistakes alongside additional correct claims.",
                       next="Inspect omitted-goat errors and nearest references.")


def main(paths):
    folder = paths[0].parent
    gallery,_ = partition(*[json.loads((folder/name).read_text())
                             for name in ("manifest.json","similarity.json")])
    reports = list(entries(gallery,[json.loads(path.read_text()) for path in paths]))
    config = json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        for report in reports:
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",
                       (report["id"],json.dumps(report,allow_nan=False)))
            print(report["id"],report["title"],report["result"])


if __name__=="__main__":
    main(list(map(Path,sys.argv[1:])))
