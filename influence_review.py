"""Attach cross-day receipt-removal evidence to a private dashboard diagnostic."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from proposal_identity import receipts
from recognition import digest


def panels(gallery,queries,record):
    by_id={s["id"]:s for s in gallery}
    labels={r["id"]:r["label"] for r in queries}
    split="validation" if record["validation"] else "train"
    if any(r["split"]!="train" for r in gallery) or any(r["split"]!=split for r in queries):
        raise ValueError("Wrong image split")
    def example(key):
        return dict(id=key,label=by_id[key]["label"])
    for case in record["cases"]:
        if case["name"]!="Nova" and case["actual"]!="Rowan":
            continue
        if labels[case["id"]]!=case["actual"] or by_id[case["reference"]]["label"]!=case["name"]:
            raise ValueError("Wrong identity")
        session=by_id[case["worst"][0]]["session"]
        eligible=gallery
        if not record["validation"]:
            day=by_id[case["id"]]["day"]
            related={(k,r[k]) for r in gallery if r["day"]==day for k in ("session","related_group")}
            eligible=[r for r in gallery if r["day"]!=day and
                      all((k,r[k]) not in related for k in ("session","related_group"))]
        if (case["worst"]!=[r["id"] for r in eligible if r["session"]==session]
                or by_id[case["reference"]] not in eligible
                or case["tested"]!=len({r["session"] for r in eligible})):
            raise ValueError("Unexpected supporting receipt")
        yield case|dict(scope=split,reference=example(case["reference"]),
                        worst=[example(k) for k in case["worst"]])


def main(path,train,validation):
    gallery,queries=partition(*[json.loads((path.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    base=checked(path)
    a,b=checked(train),checked(validation)
    if (a["validation"] or not b["validation"] or a["revision"]!=b["revision"]
            or a["source"]!=b["source"] or a["source"]!=digest(base)
            or base["selection"]!=digest(gallery) or base["omitted"] is not None):
        raise ValueError("Mismatched trials")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    props,_=receipts(store,queries)
    rows=list(panels(gallery,props,b))+list(panels(gallery,gallery,a))
    key="influence-"+digest(rows)[:18]
    report=dict(id=key,title="Which training snapshots affect Nova and Rowan decisions?",
                status="Private diagnostic",timestamp=b["timestamp"],revision=a["revision"],
                recipe="Remove every training snapshot in turn, with kernel scale and thresholds fixed.",
                input="Cross-day training claims and separate validation after overlap holds.",
                result="The first photo shows the reviewed query. The second is the nearest reference for the predicted name. Remaining photos belong to the snapshot whose removal most weakened acceptance.",
                decision="This is a sensitivity check. It does not assign blame or change any review.",
                next="Compare stable wrong names with correct names lost after removal.",influence=rows)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(report,allow_nan=False)))
    print(key,len(rows))


if __name__=="__main__":
    import sys
    main(*map(Path,sys.argv[1:]))
