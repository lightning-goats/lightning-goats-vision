"""Publish paired border-test decisions to the Dell's private experiment archive."""
import argparse
import json
from pathlib import Path

from backbone_probe import samples_for
from border_probe import changes
from dashboard import ROOT, Store
from recognition import digest, NAMES, score_predictions


def comparison(rows, marking, trimmed, days):
    if days not in (1,2) or not rows or any(s["split"]!="train" for s in rows):
        raise ValueError("Expected training decisions")
    labels = {s["id"]:s["label"] for s in rows}
    def checked(report):
        claims = report["calls"]
        if (len({s["id"] for s in claims})!=len(claims) or
                any(s["id"] not in labels or labels[s["id"]]!=s["actual"] or
                    s["shown"] not in NAMES or type(s["days"])!=int or s["days"]<1 for s in claims)):
            raise ValueError("Unmatched training decisions")
        return {s["id"]:s["shown"] for s in claims if s["days"]>=days}
    a,b = checked(marking), checked(trimmed)
    delta = changes(rows,set(labels),marking["calls"],trimmed["calls"],days)
    if delta != trimmed["results"]["trim"][str(days)]:
        raise ValueError("Stored differences do not reproduce")
    evaluation = digest(sorted((s["id"],s["label"],s["day"]) for s in rows))
    records = []
    for side,report,claims in (("Original",marking,a),("Corners excluded",trimmed,b)):
        predictions = [(s,claims.get(s["id"],"Abstain"),True) for s in rows]
        predictions.sort(key=lambda p:(p[1]=="Abstain",a.get(p[0]["id"])==b.get(p[0]["id"])))
        metrics = score_predictions(predictions)
        for row in metrics["per_goat"].values():
            row["detection_recall"] = None
        metrics.update(split="training-day retrieval",synthetic=False,evaluation_set=evaluation)
        correct = sum(row["correct"] for row in metrics["per_goat"].values())
        key = "trim-" + digest([evaluation,days,side,report["version"],report["revision"],metrics,delta])[:20]
        records.append(dict(id=key,title=f"{side} · {days} supporting "+("day" if days==1 else "days")+
            " · training "+report["version"][:8],status="Private paired replay",timestamp=trimmed["timestamp"],
            revision=report["revision"],recipe="marking_probe.py then border_probe.py --trim on the same screened export",
            input=f'{len(rows)} training queries · three receipts · margin above 0.02 · shape and overlap checks',
            result=f'{correct} correct · {len(claims)-correct} wrong · {len(rows)-len(claims)} unnamed',
            decision="Keep the original descriptor. No validation or final evaluation.",
            next="Review changed calls using the original crops.",recognition=metrics,
            border_cases=delta["changes"]))
    return records


def publish(store, folder):
    manifest,audit,marking,trimmed = [json.loads((folder/(name+".json")).read_text())
        for name in ("manifest","similarity","marking-probe","trim-probe")]
    rows = samples_for(manifest,audit)
    if (marking["version"]!=manifest["dataset_version"] or trimmed["version"]!=marking["version"]
            or trimmed["selection"]!=digest(rows) or trimmed["included"]!=digest(sorted(s["id"] for s in rows))):
        raise ValueError("Unmatched training reports")
    records = [r for d in (1,2) for r in comparison(rows,marking,trimmed,d)]
    with store.connect() as db:
        db.executemany("INSERT OR IGNORE INTO experiments VALUES (?,?)",
                       [(r["id"],json.dumps(r,allow_nan=False)) for r in records])
    for r in records:
        print(r["id"],r["title"],r["result"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),args.folder)
