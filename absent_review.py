"""Compare real scene absences with one-at-a-time detection loss on the Dell."""
import json
from pathlib import Path

from absent_scene import complete
from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest,NAMES


def panel(rows,scenes,result):
    index={r["id"]:r for r in rows}
    if len(index)!=len(rows) or any(r["split"]!="train" for r in rows):
        raise ValueError("Expected distinct training rows")
    for scene in result["natural"]:
        items=scene["items"]
        keys=sorted(c["id"] for c in items)
        session=index[keys[0]]["session"]
        if (scenes[session]["keys"]!=keys or
                any(index[c["id"]]["label"]!=c["actual"] for c in items) or
                scene["missing"]!=[n for n in NAMES if n not in {c["actual"] for c in items}]):
            raise ValueError("Incorrect scene absence")
    for f in result["failures"]:
        a,b=index[f["excluded"]],index[f["selected"]]
        if (a["label"]!=f["shown"] or b["label"]!=f["actual"] or f["shown"]==f["actual"]
                or any(a[k]!=b[k] for k in ("session","captured_utc"))):
            raise ValueError("Inconsistent loss example")
    return result


def publish(path,source):
    trial,base=checked(path),checked(source)
    rows,_=partition(*[json.loads((path.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if trial["source"]!=digest(base) or base["selection"]!=digest(rows):
        raise ValueError("Mismatched reports")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    with store.connect() as db:
        db.execute("BEGIN")
        scenes=complete(db,rows)
        if digest(scenes)!=trial["scenes"]:
            raise ValueError("Updated scenes")
        data={m:panel(rows,scenes,r) for m,r in trial["results"].items()}
        key="absent-"+digest(trial)[:18]
        record=dict(id=key,title="Who gets a missing goat’s name?",status="Cross-day training diagnostic",
                    timestamp=trial["timestamp"],revision=trial["revision"],absence_panels=data,
                    recipe="Withhold the query day. Recheck overlap and conflicting calls after one reviewed crop disappears.",
                    input="Natural absences use operator scenes with matching reviewed crops. Simulated losses use multi-crop training snapshots.",
                    result="A transfer counts any remaining crop given the removed name, including existing errors. Strict also blocks conflicts from obscured crops.",
                    decision="Keep names private. A missing crop can release an incorrect name.",
                    next="Compare the actual scene without Nova with simulated failures. These are still photos, not tracked encounters.")
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
