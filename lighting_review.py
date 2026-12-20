"""Publish the paired, training-only lighting audit."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from lighting_matches import summarize
from recognition import digest,NAMES
from recurring_views import select


def validate(rows,notes,cases):
    labels=notes["lighting"]
    if (notes["selection"]!=digest(rows) or set(labels)!={r["id"] for r in rows if r["label"] in NAMES}
            or len(cases)!=len(labels) or {c["id"] for c in cases}!=set(labels)):
        raise ValueError("Different query gallery")
    indexed={r["id"]:r for r in rows}
    eligible={day:{rows[i]["id"] for i in select(rows,day,None,"baseline")[0]}
              for day in {r["day"] for r in rows}}
    for c in cases:
        for r in [c,*[v for k in ("own","rival") for v in (c[k],c[k]["alternative"]) if v]]:
            if (r["id"] not in labels or labels[r["id"]]!=r["tag"] or indexed[r["id"]]["label"]!=r["label"]
                    or indexed[r["id"]]["day"]!=r["day"]
                    or (r is not c and r["id"] not in eligible[c["day"]])):
                raise ValueError("Invalid lighting reference")
        for k in ("own","rival"):
            ref=c[k]
            other=ref["alternative"]
            if c["complete"] and not other:
                raise ValueError("Missing alternative")
            if other and other["tag"]==c["tag"]:
                raise ValueError("Same condition")
            for r in (ref,other):
                if r and (r["label"]==c["label"])!=(k=="own"):
                    raise ValueError("Different reference identity")


def publish(prior,tags,archive):
    support,notes,report=map(checked,(prior,tags,archive))
    rows,_=partition(*[json.loads((archive.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    cases=report["cases"]
    validate(rows,notes,cases)
    if report["source"]!=digest([support,notes]) or summarize(cases)!=report["stats"]:
        raise ValueError("Changed lighting audit")
    key="lighting-review-"+digest(cases)[:18]
    record=dict(id=key,title="How often does the closest rival share the same lighting?",
                status="Training diagnostic",timestamp=report["timestamp"],revision=report["revision"],
                recipe="Compare each nearest rival with photos of that same rival on its reference day.",
                input="Provisional visual tags on named training crops. Each reference comes from another date.",
                result="A rival leads if its similarity equals or exceeds the closest same-goat score. This can happen even when the classifier withholds a name.",
                decision="The second row excludes references sharing the query condition. This is a diagnostic comparison only.",
                next="Check the goat, pose and background before interpreting a change in rank.",lighting_cases=cases)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
