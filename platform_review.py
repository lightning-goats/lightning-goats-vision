"""Publish only the measured platform votes and review locations to the private dashboard."""
import argparse
import json
from pathlib import Path

from dashboard import ROOT,Store
from platform_identity import score
from recognition import digest


def project(report):
    if report["checksum"]!=digest({k:v for k,v in report.items() if k!="checksum"}):
        raise ValueError("Changed recording replay")
    methods=("ridge","daily","retrieval","agreement")
    results=report["results"]
    rows=results["ridge"]["rows"]
    times=[ms/1000 for ms,*_ in rows]
    ids=[r[1] for r in rows]
    if (set(results)!=set(methods) or len(set(report["marks"]))<3
            or any(not 0<=i<len(rows) or ids[i] is None for i in report["marks"])
            or any(score(ids,times,report["predictions"],report["reference"],m)!=results[m] for m in methods)):
        raise ValueError("Inconsistent timeline")
    return {k:report[k] for k in ("reference","marks","results")}


def publish(store,folder):
    report=json.loads((folder/"platform-identity.json").read_text())
    view=project(report)
    key="platform-"+report["checksum"][:18]
    record=dict(id=key,timestamp=report["timestamp"],title="Recorded votes before and after a missed detection",
                revision=report["revision"],status="Training recording replay",
                input=f'{len(view["marks"])} reviewed samples identify {view["reference"]}. Other reference names rely on continuity of one provisionally marked goat.',
                recipe=f'platform_identity.py on {report["train"]} references excluding the entire recording date. Three fresh votes required.',
                result=" · ".join(m+" "+str(r["correct"])+" correct" for m,r in view["results"].items()),
                decision="Offline diagnostic only. No public activation.",
                next="Check additional animals and crowding on independent encounters.",platform=view)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    config=json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),parser.parse_args().folder)
