"""Compare the review with the nearest same-goat and competing photo."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from herd_pairs import accepts
from recognition import digest,NAMES
from recurring_views import select


def panels(rows,support,pairs):
    lookup={r["id"]:r for r in rows}
    if (len(lookup)!=len(rows) or set(lookup)!=set(pairs["scores"])
            or len(rows)!=len(support["cases"]) or {c["id"] for c in support["cases"]}!=set(lookup)):
        raise ValueError("Different gallery")
    eligible={day:{rows[i]["id"] for i in select(rows,day,None,"baseline")[0]}
              for day in {r["day"] for r in rows}}
    result=[]
    for c in support["cases"]:
        r=lookup[c["id"]]
        if r["label"]!=c["label"] or r["day"]!=c["day"]:
            raise ValueError("Changed query")
        if r["label"] not in NAMES:
            continue
        for k in ("own","rival"):
            ref=c[k]
            if (ref["id"] not in eligible[c["day"]] or lookup[ref["id"]]["label"]!=ref["label"]
                    or lookup[ref["id"]]["day"]!=ref["day"] or (ref["label"]==c["label"])!=(k=="own")):
                raise ValueError("Ineligible reference")
        p=c["pred"]
        votes=pairs["scores"][c["id"]]
        ridge=p["ridge"]
        result.append(dict(id=c["id"],day=c["day"],label=c["label"],own=c["own"],rival=c["rival"],
                           lead=c["lead"],sessions=c["sessions"],days=c["days"],
                           ridge=ridge[0] if ridge else None,retrieval=p["retrieval"][0] if p["retrieval"] else None,
                           failed=c["support"]["failed"] if ridge else None,
                           tested=c["support"]["tested"] if ridge else None,
                           passed=accepts(ridge,votes),votes=votes[ridge[0]] if ridge else {}))
    return sorted(result,key=lambda c:(c["label"]!="Rowan",c["label"] not in (c["ridge"],c["retrieval"]),c["day"]))


def publish(source,archive,prior,omitted,result):
    base,report,support,missing,pairs=map(checked,(source,archive,prior,omitted,result))
    rows,_=partition(*[json.loads((source.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if (digest(rows)!=base["selection"] or base["version"]!=report["version"]
            or support["source"]!=digest(report) or pairs["source"]!=digest([support,missing])):
        raise ValueError("Changed comparison")
    cases=panels(rows,support,pairs)
    key="middle-review-"+digest(cases)[:18]
    record=dict(id=key,title="Why did the coat methods disagree?",
                status="Training diagnostic",timestamp=pairs["timestamp"],revision=pairs["revision"],
                recipe="Exclude the query date and related groups. Compare the closest reviewed match with the closest other named goat.",
                input="Named training views only. The reviewed identity is used to explain the result after prediction.",
                result="Retrieval needs a lead above 0.02 and three sessions ahead of all competing photos, including negatives.",
                decision="Positive pair scores favor the ridge name. A veto can remove a name only.",
                next="Inspect shared backgrounds, overlapping goats and small margins.",middle_cases=cases)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
