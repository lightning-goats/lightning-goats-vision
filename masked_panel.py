"""View previously masked fit decisions after independent crop reviews."""
import json
from pathlib import Path

from assisted_trial import score
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from reviewed_dataset import snapshot


def panel(data,current):
    if data["scope"]!="training":
        raise ValueError("Expected training replay")
    approved={s["id"]:s for s in current["samples"] if s["split"]=="train"}
    queries=data["queries"]
    if not queries or any(approved.get(q["id"])!=q or q["day"]!=data["day"] for q in queries):
        raise ValueError("Training queries changed")
    if any(approved.get(q["id"])!=q for q in data["reviews"]):
        raise ValueError("Masked reviews changed")
    rows=[dict(id=q["id"],actual=q["label"]) for q in queries]
    for rule in ("agreement","daily","ridge"):
        for arm in ("base","assisted","reviewed"):
            result=data["results"][arm]
            calls=result["calls"][rule]
            if score(queries,calls)!=result["scores"][rule]:
                raise ValueError("Inconsistent score")
            if arm=="reviewed":
                if calls!=data["results"]["base"]["calls"][rule]:
                    raise ValueError("Reviewed fit needs separate display")
                continue
            for row,name in zip(rows,calls,strict=True):
                row.setdefault(rule,{})[arm]=name
    return rows


def publish(store,path):
    data=checked(path)
    current=snapshot(store,json.loads((store.path.parent/"recording-days.json").read_text()),"America/Denver")
    rows=panel(data,current)
    key="followup-"+digest(data)[:16]
    report=dict(id=key,title="Later training day · assistant suggestions",status="Training replay",
                timestamp=data["timestamp"],revision=data["revision"],
                recipe="Compare the two original models on later reviewed training crops. Both original checksums reproduced.",
                input=f'{len(rows)} later training crops. The comparison excludes the entire query date from fitting.',
                result="The separate fit with all newly reviewed examples repeated every baseline decision.",
                decision="Keep the baseline. These observations do not establish release precision.",
                next="Inspect the incorrect names and withheld decisions under each rule.",
                paired_scope="training",paired_fit=rows)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(report)))
    print(key)


if __name__=="__main__":
    import sys
    config=json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),Path(sys.argv[1]))
