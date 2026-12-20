"""Link validation failures and training-only handoffs to private dashboard records."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

from arrival_identity import METHODS
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from proposal_identity import receipts
from recognition import digest
from recurring_views import unchanged
from reviewed_dataset import snapshot


def validation_cases(results,rows,methods=METHODS):
    index = {r["id"]:r for r in rows}
    cases = {}
    for method in methods:
        for trial in results[method]["missing"]:
            target = index[trial["target"]]
            for key in trial["false"]:
                other = index[key]
                if (target["session"]!=other["session"] or target["label"]!=trial["name"]
                        or target["label"]==other["label"] or target["split"]!="validation"
                        or other["split"]!="validation"):
                    raise ValueError("Invalid exclusion")
                case = cases.setdefault((target["id"],key),dict(
                    excluded=target["id"],shown=target["label"],actual=other["label"],
                    selected=key,methods=[]))
                case["methods"].append(method)
    return list(cases.values())


def publish(folder,store,check,*,reject=False):
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        r = load(name)
        if r.pop("checksum")!=digest(r):
            raise ValueError("Report changed")
        return r
    manifest = load("manifest")
    gallery,queries = partition(manifest,load("similarity"))
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    if not unchanged(manifest,snapshot(store,days,"America/Denver")):
        raise ValueError("Changed reviews")
    check()
    rows,reports = receipts(store,queries)
    prior = load("proposal-identity")
    val = checked("missing-validation")
    if (prior["selection"]!=digest([gallery,rows,reports]) or digest(prior)!=val["source"]
            or val["version"]!=manifest["dataset_version"]):
        raise ValueError("Changed validation set")
    training = checked("arrival-identity")
    base = checked("recurring-baseline")
    if training["baseline"]!=digest(base) or base["metadata"]["selection"]!=digest(gallery):
        raise ValueError("Changed training set")
    index = {r["id"]:r for r in gallery}
    cases = []
    for error in training["errors"]:
        if error["rule"]=="ridge_both" and error["missing"]:
            cases.append([dict(id=x["id"],label=x["label"],captured=x["captured_utc"])
                          for x in (index[error[k]] for k in ("prior","target","selected"))])
    now = datetime.now(UTC).isoformat()
    records = [dict(id="arrival-identity-"+digest(training)[:18],timestamp=now,revision=training["revision"],
                    title="When appearance and identity both chose the wrong goat",
                    recipe="arrival_identity.py",input="Training images scored from other days. The earlier name is assumed correct.",
                    result=f"Removing the target caused {len(cases)} false continuations with ridge and appearance together.",
                    decision="Recheck the animal before reusing a name.",next="Inspect the selected goat and excluded crop.",
                    status="Training replay",absence_cases=cases,counts=training["stats"]),
               dict(id="missing-validation-"+digest(val)[:18],timestamp=now,revision=val["revision"],
                    title="Validation · what happens if a detection disappears?",
                    recipe="missing_validation.py",input="December 17 validation. All archived proposals, including duplicate boxes.",
                    result="Each trial removes one reviewed animal and all its duplicate detections. Remaining names are recomputed.",
                    decision="Keep live names disabled.",next="Check false matches when a competitor disappears.",
                    status="Validation replay",missing_cases=validation_cases(val["results"],rows),
                    missing_scores=val["results"])]
    if reject:
        nested = checked("identity-rejection")
        candidate = checked("rejection-validation")
        if (candidate["training_report"]!=digest(nested) or candidate["baseline"]!=digest(val)
                or candidate["settings"]!=nested["settings"] or nested["source"]!=digest(base)
                or any(candidate["results"][k]!=v for k,v in val["results"].items())):
            raise ValueError("Changed rejection comparison")
        methods = ["ridge","retrieval"]+[str(t) for t in candidate["settings"]["thresholds"]]
        scores = {k:candidate["results"][k] for k in methods}
        records = [dict(id="rejection-"+digest(candidate)[:18],timestamp=candidate["timestamp"],
                        revision=candidate["revision"],title="Withholding uncertain names · validation",
                        recipe="identity_rejection.py and missing_validation.py --reject",
                        input="December 17, 36 proposals and 33 named animals across receipts. Scores are experimental.",
                        result="The second model learns from other-day mistakes and may only remove names. Its cutoffs are not measured precision.",
                        decision="Keep retrieval as the reference. Public labels remain off.",
                        next="Collect more distinct Rowan and Cosmo examples.",
                        status="Validation replay",missing_cases=validation_cases(scores,rows,methods),
                        missing_scores=scores,rejection=True)]
    check()
    with store.connect() as db:
        for record in records:
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(record["id"],json.dumps(record)))
            print(record["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    parser.add_argument("--reject",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        publish(args.folder,Store(ROOT/config["database"],config),check,reject=args.reject)
