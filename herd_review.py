"""Inspect paired changes after expanding head training to the herd."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from head_transfer import cohorts
from herd_heads import paired
from recognition import digest
from regions import iou


def publish(annotations,previous,archive,transfer,result):
    tags,old,rank,extra,report=map(checked,(annotations,previous,archive,transfer,result))
    gallery,_=partition(*[json.loads((result.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    pair,other=cohorts(gallery,tags,old,rank["models"])
    if report["source"]!=digest(extra) or extra["source"]!=digest(rank):
        raise ValueError("Changed archive")
    cases,summary=paired(pair+other,old["boxes"]|tags["boxes"],rank["cases"]+extra["cases"],
                         [c["after"] for c in report["cases"]])
    if cases!=report["cases"] or summary!=report["summary"]:
        raise ValueError("Changed comparison")
    for case in cases:
        if case["manual"]:
            for arm in ("before","after"):
                for m in ("balanced","rank"):
                    pred=case[arm][m]
                    if abs(iou(pred["box"],case["manual"])-pred["iou"])>1e-9:
                        raise ValueError("Changed overlap")
    cases.sort(key=lambda c:(not c["manual"],c["after"]["balanced"]["iou"]-c["before"]["balanced"]["iou"]))
    key="herd-review-"+digest(cases)[:18]
    record=dict(id=key,title="Head placement before and after adding three goats",
                status="Training diagnostic",timestamp=report["timestamp"],revision=report["revision"],
                recipe="Compare Cosmo and Nova training with all five goats. Exclude the query date and related groups.",
                input="The same 208 screened training crops in both arms. The list starts with the largest equal-weight declines.",
                result="Hits require IoU ≥ 0.50 with the provisional head outline. Counts exclude unclear crops.",
                decision="Keep both offline. Compare lost hits before using these head regions for identity.",
                next="Check whether the missed boxes fall on other animals or similar coat markings.",herd_cases=cases)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
