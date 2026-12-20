"""Publish only the reviewed differences and the registered video comparison."""
import json
from pathlib import Path

from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest


def panel(report,train,val):
    if report["source"]!=digest([train,val]):
        raise ValueError("Changed trials")
    changed=[]
    scores={}
    for split,original in (("train",train),("validation",val)):
        trial=report["results"][split]
        rows={r["id"]:r for r in original["rows"]}
        if len(rows)!=len(trial["cases"]) or set(rows)!={c["id"] for c in trial["cases"]}:
            raise ValueError("Changed detector boxes")
        for c in trial["cases"]:
            row=rows[c["id"]]
            meta=row.get("meta",row.get("provenance"))
            if (row["split"]!=split or c["actual"]!=row["label"] or c["box"]!=meta["box"]
                    or c["context"]!=meta.get("context_box")):
                raise ValueError("Changed view")
            before,after=c["ticks"]
            if not set(after)<=set(before)<=set(range(report["ticks"])):
                raise ValueError("Invalid votes")
            if before!=after:
                changed.append(c|dict(split=split))
        scores[split]=[dict(correct=s["last"]["correct"],wrong=s["last"]["wrong"],
                            targets=s["last"]["targets"],wrong_ms=s["wrong"]*report["step_ms"])
                       for s in trial["summary"]]
    return dict(changed=changed,scores=scores,step=report["step_ms"],video=report["video"])


def publish(archive,validation,path):
    train,val,report=map(checked,(archive,validation,path))
    result=panel(report,train,val)
    key="edge-review-"+digest(result)[:18]
    record=dict(id=key,title="Withholding names at the frame boundary",status="Offline replay",
                timestamp=report["timestamp"],revision=report["revision"],
                recipe="Require three fresh observations more than two pixels from the edge. Preserve competing claims and switch delays.",
                input="Repeat each still for five seconds at 5 Hz to test persistent errors. Compare the separate recorded sequence using its own votes.",
                result="Still durations are simulated. Totals describe the final tick across frames. Gold outlines mark detector proposals.",
                decision="Keep this rule private. A clipped animal may remain identifiable.",
                next="Test real entries and exits before using the boundary rule on a stream.",edge_panel=result)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
