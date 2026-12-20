"""Compare confirmed and withheld Dexter claims from the two frozen trials."""
from pathlib import Path
import json

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest


def compare(gallery,queries,missing,validation):
    if (missing["version"]!=validation["version"] or missing["revision"]!=validation["revision"]
            or missing["gain"]!=1.15 or validation["gain"]!=1.15):
        raise ValueError("Different trial settings")
    panels=[]
    for title,rows,trial,method,role in (
        ("Training dates with Rowan omitted",gallery,missing,"ridge","train"),
        ("Validation after overlap and duplicate checks",queries,validation,"guarded-ridge","validation")):
        labels={r["id"]:r["label"] for r in rows}
        if len(labels)!=len(rows) or any(r["split"]!=role for r in rows):
            raise ValueError("Wrong split or duplicate")
        record=trial["scores"][method]
        items=record["dexter"]
        if len({c["id"] for c in items})!=len(items) or any(
                labels.get(c["id"])!=c["actual"] or c["kept"]!=(c["bright"]=="Dexter") for c in items):
            raise ValueError("Inconsistent claim or unregistered proposal")
        for stage in ("original","filtered"):
            calls=[c for c in items if stage=="original" or c["kept"]]
            scores=record[stage]["goats"]["Dexter"]
            if scores["named"]!=len(calls) or scores["correct"]!=sum(c["actual"]=="Dexter" for c in calls):
                raise ValueError("Unmatched totals")
        panels.append(dict(title=title,items=items))
    return panels


def publish(path,other):
    folder=path.parent
    gallery,queries=partition(*[json.loads((folder/name).read_text())
                                for name in ("manifest.json","similarity.json")])
    missing,validation=checked(path),checked(other)
    if missing["version"]!=json.loads((folder/"manifest.json").read_text())["dataset_version"]:
        raise ValueError("Changed export")
    panels=compare(gallery,queries,missing,validation)
    key="dexter-review-"+digest(panels)[:18]
    report=dict(id=key,title="Dexter predictions under brighter lighting",
        recipe="Keep an original ridge claim for Dexter only if the 15% brighter pass also selects Dexter.",
        input="Training crops with Rowan omitted and separate validation with all five goats.",
        status="Private diagnostic",timestamp=validation["timestamp"],revision=validation["revision"],
        result="Compare mistaken names prevented and correct names lost below.",
        decision="No promotion. Photos show the original pixels. Predictions do not change saved reviews.",
        next="Inspect lost correct Dexter examples and unknown rejection.",dexter_panels=panels)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(report)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
