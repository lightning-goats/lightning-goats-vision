"""Expose one checksummed edge comparison in private replay without editing the baseline."""
import json
from pathlib import Path

from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from sequence_identity import project,read_index
from sequence_preview import timeline


def publish(store,trial,pair):
    key=trial["session"]
    if (trial["scope"]!="offline-left-comparison" or trial["comparison"]!=digest(pair)
            or trial["trace"]!=digest(pair["trace"]) or pair["trace"]["region"]!="full-plus-left"
            or pair["trace"]["source"]!=key):
        raise ValueError("Changed comparison")
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        index=read_index(store,db,key)
        base=db.execute("SELECT report FROM clip_runs WHERE session=?",(key,)).fetchone()
        if not base:
            raise ValueError("Missing baseline")
        original=json.loads(base[0])
        if (original.pop("checksum")!=digest(original) or original["model"]!=trial["model"]
                or original["session"]!=key or not original["index"]==trial["index"]==pair["index"]==digest(index)):
            raise ValueError("Unpaired baseline")
        timeline(index,trial["frames"])
        data=dict(session=key,index=digest(index),frames=project(trial["frames"]),
                  model=trial["model"],source=digest(trial))
        raw=json.dumps(data|dict(checksum=digest(data)),sort_keys=True)
        db.execute("INSERT OR IGNORE INTO clip_trials VALUES (?,?)",(key,raw))
        if db.execute("SELECT report FROM clip_trials WHERE session=?",(key,)).fetchone()[0]!=raw:
            raise ValueError("Different comparison already saved")


if __name__=="__main__":
    import sys
    config=json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),checked(Path(sys.argv[1])),checked(Path(sys.argv[2])))
