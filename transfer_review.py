"""Publish the private, training-only cross-goat locator comparison."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from head_transfer import cohorts
from recognition import digest
from regions import iou


def publish(annotations,previous,archive,result):
    tags,old,rank,report=map(checked,(annotations,previous,archive,result))
    gallery,_=partition(*[json.loads((result.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    _,other=cohorts(gallery,tags,old,rank["models"])
    if report["source"]!=digest(rank):
        raise ValueError("Changed archive")
    cases=report["cases"]
    for row,c in zip(other,cases,strict=True):
        if any(c[k]!=row[k] for k in ("id","day","label")):
            raise ValueError("Changed query")
        manual=old["boxes"][row["id"]]
        c["manual"]=manual or None
        for m in ("balanced","rank"):
            if manual and abs(iou(c[m]["box"],manual)-c[m]["iou"])>1e-9:
                raise ValueError("Changed overlap")
    key="transfer-review-"+digest(cases)[:18]
    record=dict(id=key,title="Can a head finder trained on Cosmo and Nova locate other goats?",
                status="Training diagnostic",timestamp=report["timestamp"],revision=report["revision"],
                recipe="Freeze both locators with the query date and related groups excluded.",
                input="Training crops of Rowan, Newton and Dexter from matching camera dates.",
                result="A hit needs at least 0.50 intersection over union with the provisional head outline.",
                decision="These scores measure head location only. Unclear photos have no reference outline.",
                next="Review missed heads before using facial markings for identity.",transfer_cases=cases)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
