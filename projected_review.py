"""Display frozen validation results without exposing receipt metadata."""
from pathlib import Path
import json

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from missing_examples import validation_cases
from projected_validation import challenge
from proposal_identity import receipts
from recognition import digest


def panels(report):
    rows=report["rows"]
    if not rows or any(r["split"]!="validation" for r in rows):
        raise ValueError("Validation proposals only")
    out=[]
    for arm in ("baseline","middle","projected"):
        data=report["results"][arm]
        trials=data["trials"]
        if len(rows)!=len(data["predictions"]) or challenge(rows,data["predictions"])!=trials:
            raise ValueError("Changed validation decisions")
        errors={}
        for method,t in trials.items():
            for r,call in zip(rows,t["decisions"],strict=True):
                if call and call!=r["label"]:
                    errors.setdefault((r["id"],call),dict(id=r["id"],actual=r["label"],name=call,
                                      methods=[]))["methods"].append(method)
        out.append(dict(arm=arm,scores=trials,errors=list(errors.values()),
                        cases=validation_cases(trials,rows,methods=tuple(trials))))
    return out


def publish(cache,tags,archive):
    report=checked(archive)
    def load(name):
        return json.loads((archive.parent/(name+".json")).read_text())
    gallery,queries=partition(load("manifest"),load("similarity"))
    prior=load("proposal-identity")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    rows,reports=receipts(store,queries)
    if (rows!=report["rows"] or report["evaluation"]!=prior["evaluation_set"]
            or prior["selection"]!=digest([gallery,rows,reports])
            or report["source"]!=digest([prior,checked(cache),checked(tags)])):
        raise ValueError("Changed validation set")
    results=panels(report)
    key="projected-review-"+digest(results)[:18]
    record=dict(id=key,title="Coat recognition on another recording day",
                status="Reused validation",timestamp=report["timestamp"],revision=report["revision"],
                recipe="Use the same archived detector proposals for all three models. Withhold overlapping and conflicting names.",
                input="Previously inspected December 17 validation views. Keep the final evaluation separate.",
                result="Compare intact frames with removal of every detection of one reviewed goat at a time.",
                decision="Diagnostic only. Repeated views can share an encounter.",
                next="Inspect wrong names and false transfers before any deployment decision.",projected_panels=results)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
