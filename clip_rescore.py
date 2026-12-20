"""Read-only paired replay scoring against the latest complete clip review."""
from datetime import datetime,UTC
import json
from pathlib import Path
import subprocess

from clip_metrics import latest_edits
from clip_pair import compare
from clip_review import permitted
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from reviewed_dataset import save


def rescore(store,sequence,pair):
    if (pair["source"]!=digest(sequence) or pair["model"]!=sequence["model"]
            or pair["index"]!=sequence["index"] or set(pair["frames"])!={"baseline","fixed"}):
        raise ValueError("Wrong paired replay")
    key=sequence["session"]
    with store.connect() as db:
        db.execute("BEGIN")
        row=db.execute("SELECT manifest FROM clip_index WHERE session=?",(key,)).fetchone()
        if not row:
            raise ValueError("Missing training recording")
        index=json.loads(row[0])
        if digest(index)!=sequence["index"] or not permitted(db,store.path.parent,key,index):
            raise ValueError("Changed index or training permission")
        edits=latest_edits(db,key)
    total=len(index["frames"])
    pending=[i for i in range(total) if i not in edits]
    if pending:
        return dict(total=total,pending=pending)
    reviews=[edits[i] for i in range(total)]
    baseline=pair["frames"]["baseline"]
    for sample,observed in zip(sequence["frames"],baseline,strict=True):
        if (sample["ms"]!=observed["ms"] or
                [d["box"] for d in sample["detections"]]!=[d["box"] for d in observed["detections"]]):
            raise ValueError("Changed replay proposals")
    report=compare(key,index,{"reviewed":reviews},pair["frames"])
    report.pop("frames")
    return report|dict(scope="training",pair=digest(pair),review=digest(reviews),
                       rule=pair["rule"],total=total,pending=[])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence",type=Path)
    parser.add_argument("pair",type=Path)
    args=parser.parse_args()
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    result=rescore(store,checked(args.sequence),checked(args.pair))
    if result["pending"]:
        print(len(result["pending"]),"of",result["total"],"frames awaiting review")
    else:
        result.update(timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(
            ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
        key=digest(result)
        save(args.pair.parent/("clip-rescore-"+key[:16]+".json"),result|dict(checksum=key))
        print(key[:16],len(result["differences"]),"changed decisions")
