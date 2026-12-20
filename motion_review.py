"""Dashboard accounting for same-location motion tests on reviewed training crops."""
import json
from pathlib import Path

from dashboard import ROOT,Store
from exposure_review import checked
from motion_controls import summary
from paired_motion import STEPS
from recognition import NAMES,digest


def paired(reports):
    first=reports[0]
    results={}
    for report in reports:
        if any(first[k]!=report[k] for k in ("day","source","model")):
            raise ValueError("Different fold")
        name,other=report["names"]
        if (name not in NAMES or other not in NAMES or name==other or name in results
                or len(set(report["ids"]))!=2):
            raise ValueError("Bad pairing")
        frames=report["frames"]
        if tuple(f["step"] for f in frames)!=STEPS:
            raise ValueError("Unexpected motion")
        comparisons={}
        for mode in ("global","local"):
            rows=[]
            for f in frames:
                values=f[mode]
                if len(values)!=2 or any(v is not None and v not in NAMES for v in values):
                    raise ValueError("Invalid track name")
                rows.append(["clear" if v is None else "correct" if v==n else "wrong"
                             for n,v in zip(report["names"],values,strict=True)])
            comparisons[mode]=rows
        results[name]=dict(other=other,calls=comparisons)
    if set(results)!=set(NAMES):
        raise ValueError("Need all five targets")
    return dict(steps=STEPS,targets=results)


def publish(path,paths):
    crops=checked(path)
    reports=list(map(checked,paths))
    if crops["source"]!=reports[0]["source"] or crops["summary"]!=summary(crops["rows"]):
        raise ValueError("Mismatched crop controls")
    labels={r["id"]:r["label"] for r in crops["rows"] if r["correct"]}
    for r in reports:
        if [labels.get(k) for k in r["ids"]]!=r["names"]:
            raise ValueError("Unverified pair")
    data=paired(reports)|dict(crops=crops["summary"])
    key="motion-controls-"+digest(data)[:18]
    report=dict(id=key,title="Which names disappear when movement slows?",
        timestamp=max(r["timestamp"] for r in reports),status="Private simulation",
        revision=", ".join(dict.fromkeys(r["revision"][:8] for r in [crops]+reports)),
        recipe="Move two reviewed training crops independently. Stop one for four updates and restart it slowly. Compare the global check alone with the added local check.",
        input="Five selected examples from one training day. Each had a correct ridge prediction using other days. The moving companion can repeat across pairs.",
        result="Each step is 200 ms. The first two steps establish identity. All subjects remain present throughout.",
        decision="Identical pictures can come from a still animal or a frozen feed. This exercise measures suppression on controlled inputs.",
        next="Check stationary animals in independently reviewed video before enabling a local guard.",
        motion_controls=data)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(report)))
    print(key)


if __name__=="__main__":
    import sys
    publish(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
