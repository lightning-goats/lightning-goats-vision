"""Publish paired validation calls without exposing pending votes or training images."""
import json
from pathlib import Path

from assisted_trial import score
from coat_validation import partition
from dashboard import ROOT, Store
from recognition import digest, NAMES

RULES = ("agreement","daily","ridge")


def calls(queries, metrics, saved=None):
    if any(q["split"]!="validation" for q in queries) or len({q["id"] for q in queries})!=len(queries):
        raise ValueError("Validation queries required")
    if saved is None:
        # Original trials saved only the first 20 failures. Infer successes only
        # when the complete failure list and recomputed confusion matrix agree.
        failures = metrics["failures"]
        if len(failures)!=metrics["failure_count"]:
            raise ValueError("Incomplete failure list")
        errors = {f["crop_id"]:f["shown"] for f in failures}
        saved = [errors.get(q["id"],q["label"] if q["label"] in NAMES else "Abstain") for q in queries]
    if (len(saved)!=len(queries) or any(n not in (*NAMES,"Abstain") for n in saved)
            or score(queries,saved)!=metrics):
        raise ValueError("Inconsistent validation calls")
    return saved


def panel(gallery,queries,trial):
    if trial["queries"]!=digest(queries):
        raise ValueError("Changed validation order")
    extra=trial["provisional"]
    if not extra or any(r["split"]!="train" for r in gallery+extra):
        raise ValueError("Expected training additions")
    for field in ("day","session","related_group","id"):
        if {r[field] for r in gallery+extra}.intersection(q[field] for q in queries):
            raise ValueError("Related validation images")
    rows=[dict(id=q["id"],actual=q["label"]) for q in queries]
    for key,training in (("base",gallery),("assisted",gallery+extra)):
        result=trial["results"][key]
        if result["selection"]!=digest(training) or result["count"]!=len(training):
            raise ValueError("Changed selection")
        for rule in RULES:
            predictions=calls(queries,result["scores"][rule],result.get("calls",{}).get(rule))
            for row,name in zip(rows,predictions,strict=True):
                row.setdefault(rule,{})[key]=name
    return rows


def publish(path):
    trial=json.loads(path.read_text())
    checksum=digest(trial)
    if path.name!="prospective-"+checksum[:16]+".json":
        raise ValueError("Changed artifact")
    manifest=json.loads((path.parent/"manifest.json").read_text())
    if manifest["dataset_version"]!=trial["dataset"]:
        raise ValueError("Changed export")
    gallery,queries=partition(manifest,json.loads((path.parent/"similarity.json").read_text()))
    rows=panel(gallery,queries,trial)
    changes=[sum(r[k]["base"]!=r[k]["assisted"] for r in rows) for k in RULES]
    key="paired-fit-"+checksum[:16]
    report=dict(id=key,title="Validation with and without assistant suggestions",
                timestamp=trial["timestamp"],revision=trial["revision"],status="Private diagnostic",
                recipe="Compare the two fits on each reviewed validation crop. Pending suggestions stay hidden.",
                input=f'{len(gallery)} reviewed references, {len(trial["provisional"])} tentative additions and {len(rows)} validation crops.',
                result="Changed predictions for agreement, daily support and ridge respectively · "+", ".join(map(str,changes)),
                decision="Keep the verified baseline. This is a reused crop test.",
                next="Inspect wrong names and withheld views for each goat.",paired_fit=rows)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(report)))
    print(key,changes)


if __name__=="__main__":
    import sys
    publish(Path(sys.argv[1]))
