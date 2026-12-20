"""Publish reviewed proposal calls separately from hand-selected negatives."""
import json
from pathlib import Path

from dashboard import ROOT,Store
from detector_names import rules,measure
from exposure_review import checked
from recognition import NAMES,digest


def panel(report):
    rows=report["rows"]
    if (not rows or any(r["split"]!="train" or r["meta"].get("proposal") or
                        r["meta"].get("backend")!="cuda" for r in rows)
            or len(rows)!=len(report["predictions"]) or len({r["id"] for r in rows})!=len(rows)):
        raise ValueError("Invalid detector replay")
    methods={}
    for method in ("agreement","ridge","daily"):
        methods[method]={}
        for k,calls in rules(rows,report["predictions"],method).items():
            metrics=measure(rows,calls)
            if dict(calls=calls,metrics=metrics)!=report["trials"][method][k]:
                raise ValueError("Changed score")
            methods[method][k]=dict(calls=calls,targets=metrics["targets"],right=metrics["correct"],
                                    wrong=metrics["wrong"],goats=metrics["goats"])
    photos=[dict(id=r["id"],actual=r["label"],score=r["meta"]["score"],day=r["day"],
                 duplicate=r["id"]!=r["canonical"]) for r in rows]
    manual=[]
    for n in report["negative"]:
        if n["source"]=="automatic":
            if n["id"] not in {r["id"] for r in rows}:
                raise ValueError("Missing automatic crop")
            continue
        if n["score"] is not None or n["label"] in NAMES:
            raise ValueError("Expected a manual negative or unknown")
        claim=n["prediction"]["agreement"]
        manual.append(dict(id=n["id"],actual=n["label"],proposed=n["proposed"],overlap=n["overlap"],
                           name=claim[0] if claim else None,reference=claim[1] if claim else None))
    return dict(photos=photos,methods=methods,manual=manual)


def publish(archive):
    report=checked(archive)
    result=panel(report)
    key="detector-names-review-"+digest(result)[:18]
    stats=report["stats"]
    record=dict(id=key,title="Which detector proposals would receive a name?",
                status="Training diagnostic",timestamp=report["timestamp"],revision=report["revision"],
                recipe="Replay other-date identity fits on saved CUDA boxes. Apply detector score limits after first-frame overlap and name conflict checks.",
                input=f'{stats["frames"]} training frames. Exclude {stats["excluded_frames"]} frames with unresolved reviews. Count each named target once.',
                result="Scores measure identity on detected targets. Missed goats are outside the denominator.",
                decision="Keep offline. A strong detection score cannot establish identity.",
                next="Compare surviving errors and correct names lost to each score limit.",detector_names=result)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(Path(sys.argv[1]))
