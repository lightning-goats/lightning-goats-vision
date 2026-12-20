"""Compare inclusive and conservative visibility assumptions outside the review DB."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess

from clip_metrics import score
from clip_review import frame, permitted
from dashboard import ROOT, Store
from recognition import digest
from reviewed_dataset import save


def audit(store, notes):
    key = notes["session"]
    with store.connect() as db:
        db.execute("BEGIN")
        row = db.execute("""SELECT manifest,report FROM clip_index JOIN clip_runs USING(session)
                            WHERE session=?""",(key,)).fetchone()
        if not row:
            raise ValueError("Training replay required")
        index, run = map(json.loads,row)
        if not permitted(db,store.path.parent,key,index) or run.pop("checksum") != digest(run):
            raise ValueError("Training scope or predictions changed")
    edits = scenarios(store,key,index,notes)
    return dict(source="assistant-training-only",notes=digest(notes),
                results={mode:score(key,index,rows,run) for mode,rows in edits.items()})


def scenarios(store,key,index,notes):
    if key!=notes["session"]:
        raise ValueError("Wrong notes session")
    edits = dict(conservative=[],inclusive=[])
    for i,(f,seen) in enumerate(zip(index["frames"],notes["frames"],strict=True)):
        if seen["hash"] != f["hash"] or seen["ms"] != f["ms"]:
            raise ValueError("Changed frame")
        frame(store,key,i,image=True)
        for target in seen["targets"]:
            if type(target["uncertain"]) is not bool:
                raise ValueError("Explicit visibility required")
        for mode,rows in edits.items():
            boxes = [{k:v for k,v in t.items() if k!="uncertain"} for t in seen["targets"]
                     if mode=="inclusive" or not t["uncertain"]]
            rows.append(dict(frame=i,revision=1,crossing=seen["crossing"],boxes=boxes))
    return edits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes",type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"],config)
    report = audit(store,json.loads(args.notes.read_text()))
    report.update(revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  timestamp=datetime.now(UTC).isoformat())
    save(store.path.parent/("sensitivity-"+report["notes"][:16]+".json"),report)
    for mode,r in report["results"].items():
        print(mode,r["breakdown"],r["overall"]["all_visible_coverage"],r["overall"]["coverage"])
