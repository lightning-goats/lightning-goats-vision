"""Publish a private, paired gallery comparison without touching any crop reviews."""
import argparse
from datetime import UTC,datetime
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from ear_balance import paired
from recognition import digest
from recurring_views import unchanged
from reviewed_dataset import snapshot


def examples(batches,rows):
    index = {r["id"]:r for r in rows if r["split"]=="train"}
    cases = []
    for batch in batches:
        for r in batch["results"]:
            before,after = r["original"],r["balanced"]
            query,ref = index[r["id"]],index[before["reference"]]
            if (r["actual"]!=query["label"] or ref["label"]!=before["name"]
                    or any(query[k]==ref[k] for k in ("session","day","related_group"))):
                raise ValueError("Mismatched reference")
            def shown(d):
                return d["name"] if d["margin"]>batch["margin"] else None
            cases.append(dict(id=query["id"],reference=ref["id"],nearest=ref["label"],
                              actual=query["label"],original=shown(before),balanced=shown(after),
                              before=before["margin"],after=after["margin"],k=after["k"]))
    return sorted(cases,key=lambda x:-x["after"])


def publish(store,folder):
    def read(name):
        return json.loads((folder/(name+".json")).read_text())
    batches = [read(f"ear-balance-{i}") for i in (0,1)]
    stats = paired(batches)
    manifest = read("manifest")
    rows,_ = partition(manifest,read("similarity"))
    source = read("ear-visibility")
    boxes = read("ear-boxes")
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    if (not unchanged(manifest,snapshot(store,days,"America/Denver"))
            or source.pop("checksum")!=digest(source) or batches[0]["source"]!=digest(source)
            or boxes.pop("checksum")!=digest(boxes) or boxes["selection"]!=digest(rows)
            or digest([r["id"] for r in rows if r["id"] in boxes["boxes"]])!=batches[0]["selection"]):
        raise ValueError("Changed training data")
    cases = examples(batches,rows)
    key = "balance-"+digest(batches)[:18]
    def summary(method):
        s = stats[method]
        return f'{s["correct"]} correct and {s["wrong"]} wrong'
    record = dict(id=key,title="Does equal reference support help?",status="Training diagnostic",
                  revision=batches[0]["revision"],timestamp=datetime.now(UTC).isoformat(),
                  recipe="ear_support.py --balance 0 and 1, followed by balance_review.py",
                  input=f"{len(cases)} reviewed training queries with references from other days.",
                  result=f"Original {summary('original')}. Balanced {summary('balanced')}.",
                  decision="Private comparison only. Keep live output disabled.",
                  next="Inspect errors and lost correct matches.",
                  balance=dict(stats=stats,cases=cases))
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,record["result"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    config = json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),parser.parse_args().folder)
