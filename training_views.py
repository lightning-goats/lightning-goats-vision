"""Summarize provisional pose tags and provide reviewed examples for comparison."""
import argparse
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess

from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest
from recurring_views import unchanged
from reviewed_dataset import snapshot

GOATS = ("Cosmo","Rowan")
FIELDS = [
    dict(L="Facing left",R="Facing right",F="Facing camera",X="Head unclear or away"),
    dict(U="Upright",R="Resting",Q="Posture unclear"),
    dict(S="Striped light",D="Deep shade",M="Mesh or posts",O="Other lighting")
]


def summarize(rows,tags,guesses,pairs,*,heads=None):
    from recognition import NAMES
    goats = GOATS if heads is None else NAMES
    if any(r["split"]!="train" for r in rows) or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Expected distinct training crops")
    expected = {r["id"] for r in rows if r["label"] in goats}
    if heads is not None:
        if not set(heads)<=expected or not heads:
            raise ValueError("Invalid marked cohort")
        expected = set(heads)
    if set(tags)!=expected:
        raise ValueError("Expected complete view tags")
    parent = list(range(len(rows)))
    def root(i):
        while i!=parent[i]:
            i = parent[i]
        return i
    for i,j,_ in pairs:
        if not 0<=i<j<len(rows):
            raise ValueError("Invalid view pair")
        if rows[i]["label"]==rows[j]["label"]:
            parent[root(i)] = root(j)
    items = []
    for i,(r,p) in enumerate(zip(rows,guesses,strict=True)):
        if r["id"] not in tags:
            continue
        tag = tags[r["id"]]
        if len(tag)!=3 or any(v not in field for v,field in zip(tag,FIELDS)):
            raise ValueError("Bad view tag")
        others = [s for s in rows if s["label"]==r["label"] and s["id"] in tags and all(
            r[k]!=s[k] for k in ("day","session","related_group"))]
        extra = {}
        if heads is not None:
            others = [s for s in others if heads[s["id"]]]
            known = tag[0]!="X" and tag[1]!="Q"
            if not known:
                others = []
            poses = {s["day"] for s in others if tags[s["id"]][:2]==tag[:2]}
            extra = dict(marked=bool(heads[r["id"]]),pose_days=len(poses) if known else None)
        days = sorted({s["day"] for s in others if tags[s["id"]]==tag})
        items.append(dict(id=r["id"],name=r["label"],captured=r["captured_utc"],day=r["day"],
                          group=root(i),tag=tag,other_days=len(days),
                          call=(p["ridge"][0] if p["ridge"] else None) if heads is None else p,**extra))
    stats = {}
    for name in goats:
        subset = [x for x in items if x["name"]==name]
        stats[name] = dict(total=len(subset),groups=len({x["group"] for x in subset}),
                           fields=[Counter(x["tag"][j] for x in subset) for j in range(3)],
                           support={})
        for label,available in [("matched",True),("missing",False)]:
            sample = [x for x in subset if bool(x["other_days"])==available]
            stats[name]["support"][label] = dict(total=len(sample),
                correct=sum(x["call"]==name for x in sample),
                wrong=sum(bool(x["call"] and x["call"]!=name) for x in sample))
    items.sort(key=lambda x:(x["other_days"],x["captured"],x["id"]))
    return dict(items=items,fields=FIELDS,stats=stats)


def publish(folder,store,check):
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        r = load(name)
        if r.pop("checksum")!=digest(r):
            raise ValueError("Changed "+name)
        return r
    check()
    manifest = load("manifest")
    rows,_ = partition(manifest,load("similarity"))
    tags,base,scan = [checked(n) for n in ("view-tags","recurring-baseline","recurring-scan")]
    if (tags["selection"]!=digest(rows) or tags["source"]!="assistant"
            or base["metadata"]["selection"]!=digest(rows) or base["metadata"]!=scan["metadata"]
            or base["metadata"]["version"]!=manifest["dataset_version"]
            or base["stage"]!="baseline" or base["scan"]!=digest(scan)):
        raise ValueError("Changed view selection")
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    if not unchanged(manifest,snapshot(store,days,"America/Denver")):
        raise ValueError("Reviews changed")
    report = summarize(rows,tags["views"],base["predictions"],scan["pairs"])
    check()
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip()
    key = "training-views-"+digest([report,digest(tags)])[:18]
    record = dict(id=key,title="Cosmo and Rowan · training photo guide",status="Training reference",
                  timestamp=datetime.now(UTC).isoformat(),revision=revision,
                  input="Reviewed identities, provisional assistant tags for direction, posture and lighting or obstructions.",
                  recipe="training_views.py with view-tags, recurring-scan and recurring-baseline",
                  result="Compare the two goats under similar conditions. Each photo shows the ridge prediction from other days.",
                  decision="Use visible markings and context when reviewing. Defer if the animal is unclear.",
                  next="Prioritize views missing on other days. Similar images are grouped by default.",
                  training_views=report)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,json.dumps(report["stats"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        publish(args.folder,Store(ROOT/config["database"],config),check)
