"""Show new Dexter claims beside their closest cross-day references on the Dell."""
import json
from pathlib import Path
import sys

from coat_validation import partition
from dashboard import ROOT, Store
from recognition import digest


def cases(gallery,wire,trials):
    selection=digest(gallery)
    if (wire["selection"]!=selection or any(s["split"]!="train" for s in gallery)
            or [r["id"] for r in wire["values"]]!=[s["id"] for s in gallery]):
        raise ValueError("Training selection changed")
    ids={r["id"]:i for i,r in enumerate(gallery)}
    def image(i):
        row=gallery[i]
        return dict(id=row["id"],label=row["label"],captured=row["captured_utc"],
                    score=wire["values"][i]["wire"])
    for trial in trials:
        if (trial["selection"]!=selection or trial["version"]!=wire["version"]
                or digest(trial) not in {c["source"] for c in wire["comparisons"]}):
            raise ValueError("Different coat trial")
        res=trial["results"]
        for i,s in enumerate(gallery):
            new=res["goat"]["predictions"][i]
            vote=new["ridge"]
            if not vote or vote[0]!="Dexter" or res["none"]["predictions"][i]["ridge"]:
                continue
            j=ids[vote[1]]
            ref=gallery[j]
            if ref["label"]!="Dexter" or any(ref[k]==s[k] for k in ("day","session","related_group")):
                raise ValueError("Unexpected training reference")
            yield dict(query=image(i),reference=image(j),omitted=trial["omitted"],
                       daily=bool(new["daily"]),margin=vote[2])


def main(folder,paths):
    def read(path):
        data=json.loads(path.read_text())
        if data.pop("checksum")!=digest(data):
            raise ValueError("Changed diagnostic")
        return data
    gallery,_=partition(*[json.loads((folder/name).read_text()) for name in ("manifest.json","similarity.json")])
    wire,*trials=map(read,paths)
    rows=list(cases(gallery,wire,trials))
    key="wire-cases-"+digest(rows)[:18]
    report=dict(id=key,timestamp=wire["timestamp"],revision=wire["revision"],
                title="Extra Dexter claims after equal weighting",status="Training diagnostic",
                recipe="Coat ridge with equal total weight per goat. Only changes from unnamed to Dexter.",
                input="Training images from other days supply the nearest references.",
                result=f"{len(rows)} additional claims across the selected trials.",
                decision="No changes to training labels or public names.",
                next="Compare the thin lines across the query and its nearest reference.",wire_cases=rows)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(report,allow_nan=False)))
    print(key,len(rows))


if __name__=="__main__":
    paths=list(map(Path,sys.argv[1:]))
    main(paths[0].parent,paths)
