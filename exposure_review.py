"""Compare fixed-model brightness trials and attach provisional training poses."""
from collections import Counter
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT, Store
from exposure_replay import GAINS
from recognition import digest,NAMES
from training_views import FIELDS


def checked(path):
    item=json.loads(path.read_text())
    if item.pop("checksum")!=digest(item):
        raise ValueError("Altered artifact")
    return item


def merge(samples,source,parts,tags):
    if len(parts)!=3 or any(r["split"]!="train" for r in samples):
        raise ValueError("Incomplete training trial")
    ordered = [None]*len(samples)
    for i,part in enumerate(parts):
        if (part["source"]!=digest(source) or part["revision"]!=parts[0]["revision"]
                or part["batch"]!=i or tuple(part["gains"])!=GAINS):
            raise ValueError("Different run")
        for j,row in zip(range(i,len(samples),3),part["rows"],strict=True):
            sample=samples[j]
            if row["id"]!=sample["id"]:
                raise ValueError("Different query")
            for method in ("ridge","daily"):
                scores=row[method]
                original=source["results"]["none"]["predictions"][j][method]
                if (len(scores)!=len(GAINS) or any(n is not None and n not in NAMES for n in scores)
                        or scores[1]!=(original[0] if original else None)):
                    raise ValueError("Unmatched original decision")
            tag=tags.get(row["id"])
            if tag is not None and (len(tag)!=3 or any(c not in field for c,field in zip(tag,FIELDS))):
                raise ValueError("Unexpected pose")
            ordered[j]=dict(row,label=sample["label"],tag=tag)
    return ordered


def summary(rows,method):
    counts=Counter()
    for row in rows:
        actual=row["label"]
        dim,base,bright=row[method]
        counts["n"]+=1
        if base:
            key="correct" if base==actual else "wrong"
            counts[key]+=1
            if dim==base==bright:
                counts["stable_"+key]+=1
            if any(p and p!=base for p in (dim,bright)):
                counts["switch"]+=1
                counts["switched_"+key]+=1
        majority=next((p for p,n in Counter(row[method]).items() if p and n>=2),None)
        if majority:
            counts["majority_correct" if majority==actual else "majority_wrong"]+=1
        for side,p in (("dim",dim),("bright",bright)):
            if p:
                counts[side+"_correct" if p==actual else side+"_wrong"]+=1
    return counts


def main(path,archive,publish=False):
    def gallery(folder):
        return partition(*[json.loads((folder/name).read_text())
                           for name in ("manifest.json","similarity.json")])[0]
    samples,previous=gallery(path.parent),gallery(archive)
    source=checked(path)
    tagged=checked(archive/"head-views.json")
    tags=tagged["views"]
    if (digest(previous)!=tagged["selection"] or digest(samples)!=source["selection"]
            or tagged["source"]!="assistant" or source["omitted"] is not None
            or not set(tags)<={r["id"] for r in previous}&{r["id"] for r in samples}):
        raise ValueError("Unmatched training selection")
    parts=[checked(path.parent/f"exposure-{i}.json") for i in range(3)]
    rows=merge(samples,source,parts,tags)
    groups=dict(all=rows,tagged=[r for r in rows if r["tag"]])
    for name,rule in (("shade",lambda t:t[2]=="D"),("away shade",lambda t:t[0]=="X" and t[2]=="D"),
                      ("resting",lambda t:t[1]=="R"),("rest shade",lambda t:t[1:]=="RD"),
                      ("other light",lambda t:t[2]!="D")):
        groups[name]=[r for r in groups["tagged"] if rule(r["tag"])]
    for method in ("ridge","daily"):
        for name,group in groups.items():
            s=summary(group,method)
            print(method,name,*[s[k] for k in ("n","correct","wrong","stable_correct","stable_wrong",
                                              "switch","dim_correct","dim_wrong","bright_correct","bright_wrong",
                                              "switched_correct","switched_wrong","majority_correct","majority_wrong")])
    if publish:
        key="exposure-"+digest(parts)[:18]
        s=summary(rows,"ridge")
        record=dict(id=key,title="Lighting changes on reviewed training photos",
            timestamp=parts[-1]["timestamp"],revision=parts[0]["revision"],
            recipe="Original cross-day models with darker and brighter query features.",
            input=f"{len(samples)} training crops including {len(tags)} with provisional pose notes.",
            result=f'Keeping only stable original calls retains {s["stable_correct"]} correct and {s["stable_wrong"]} wrong names.',
            status="Training diagnostic",decision="No changes to public names or reviews.",
            next="Inspect which calls disappear or switch to a different goat.",exposure=rows)
        config=json.loads((ROOT/"config.json").read_text())
        with Store(ROOT/config["database"],config).connect() as db:
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record,allow_nan=False)))
        print(key)
    for r in rows:
        if r["label"]=="Rowan" and r["ridge"][1]=="Dexter":
            print(r["tag"],r["ridge"],r["daily"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    main(args.report,args.archive,args.publish)
