"""Private training comparison of query colors before and after edge removal."""
import json
from pathlib import Path

from bright_edges import METHODS,RULE,tally
from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from reviewed_dataset import snapshot
from sequence_identity import frozen_replay


def panel(data,gallery):
    if data["rule"]!=RULE or any(tally(data["rows"],k)!=data["scores"][k] for k in METHODS):
        raise ValueError("Changed rule or totals")
    result=[]
    for row,sample in zip(data["rows"],gallery,strict=True):
        if (sample["split"]!="train" or sample["id"]!=row["id"] or sample["day"]!=row["day"]
                or sample["label"]!=row["actual"]):
            raise ValueError("Changed training crop")
        item=dict(id=row["id"],actual=row["actual"])
        for method in METHODS:
            a,b=row[method]
            item[method]=dict(base=a or "Abstain",assisted=b or "Abstain")
        result.append(item)
    return result


def publish(store,path):
    data=checked(path)
    folder=path.parent
    manifest=json.loads((folder/"manifest.json").read_text())
    current=snapshot(store,json.loads((store.path.parent/"recording-days.json").read_text()),"America/Denver")
    if not frozen_replay(manifest,current):
        raise ValueError("Changed reviews")
    gallery,_=partition(manifest,json.loads((folder/"similarity.json").read_text()))
    rows=panel(data,gallery)
    key="bright-edges-"+digest(data)[:16]
    s=data["scores"]["ridge"]
    report=dict(id=key,title="Bright edges · name changes by goat",status="Training diagnostic",
                timestamp=data["timestamp"],revision=data["revision"],
                recipe="Remove contiguous bright side pixels from query colors. Preserve texture and the original model for each excluded training day.",
                input=f"{len(rows)} training crops. Each query date was excluded from its own fit.",
                result=f'Ridge lost {s["lost"]} correct names and gained {s["gained"]}. It prevented {s["avoided"]} errors and introduced {s["introduced"]}.',
                decision="Keep the original colors. Check the Nova losses before considering another rule.",
                next="Use Changed to inspect both gains and losses.",paired_scope="bright-edges",paired_fit=rows)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(report)))
    print(key)


if __name__=="__main__":
    import sys
    config=json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),Path(sys.argv[1]))
