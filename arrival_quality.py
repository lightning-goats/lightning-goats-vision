"""Diagnose appearance handoffs and evaluate one incumbent against all visible peers."""
import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from arrival_examples import examples
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest
from recurring_views import unchanged
from replay_inputs import read_crops
from reviewed_dataset import save, snapshot
from tracking import Detection, Track, appearance, cost
from visibility_audit import flags


def distance(prior,current):
    # Use equal displacement for every candidate, just as in the paired replay.
    old = Track((50,0,150,100),0,(0.,0.),prior)
    return cost(old,Detection((0,0,100,100),current),1,"appearance",False)


def brightness(v):
    return sum(.299*r+.587*g+.114*b for r,g,b in zip(v[::3],v[1::3],v[2::3],strict=True))/9


def rank(prior,choices,vectors):
    scores = sorted((distance(vectors[prior],vectors[k]),k) for k in choices)
    if len(scores)<2:
        raise ValueError("Missing competitor")
    score,key = scores[0]
    if score>=1 or score==scores[1][0]:
        return None,0.
    return key,scores[1][0]-score


def analyze(details,rows,vectors,geometry,check):
    marks = {r["id"]:f for r,f in zip(rows,flags(geometry),strict=True)}
    def aspect(box):
        x,y,u,v = box
        return (u-x)/(v-y)
    ratios = {r["id"]:aspect(g["box"]) for r,g in zip(rows,geometry,strict=True)}
    groups = defaultdict(set)
    counts = defaultdict(Counter)
    results = []
    for i,d in enumerate(details):
        if i%20==0:
            check()
        a,b,c = d["ids"]
        groups[a,b].update([b,c])
        winner,gap = rank(a,[b,c],vectors)
        result = "lost" if winner is None else "correct" if winner==b else "wrong"
        if d["appearance"]!=[result,result]:
            raise ValueError("Pair failed to reproduce")
        # True mate is available for diagnosis only.
        risks = dict(light=abs(brightness(vectors[a])-brightness(vectors[b]))>=.15,
                     shape=max(ratios[a],ratios[b])>=2*min(ratios[a],ratios[b]),
                     overlap=bool((marks[a]|marks[b]) & {"covered","tracker"}),
                     partial="tag_partial" in marks[a]|marks[b],edge="edge" in marks[a]|marks[b])
        for risk,flag in risks.items():
            counts[risk+"_"+str(flag)][result]+=1
        counts["pair"][result]+=1
        counts["pair_margin"][result if gap>=.10 else "held"]+=1
    for (a,b),choices in sorted(groups.items()):
        winner,gap = rank(a,choices,vectors)
        result = "lost" if winner is None else "correct" if winner==b else "wrong"
        counts["group"][result]+=1
        counts["group_margin"][result if gap>=.10 else "held"]+=1
        results.append(dict(prior=a,target=b,choices=sorted(choices),winner=winner,gap=gap))
    return dict(counts=dict(counts),groups=results)


def run(folder,store,check):
    from PIL import Image
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest = load("manifest")
    rows,_ = partition(manifest,load("similarity"))
    previous = load("arrival-appearance")
    source = previous.pop("checksum")
    if (digest(previous)!=source or previous["version"]!=manifest["dataset_version"]
            or previous["selection"]!=digest(rows)):
        raise ValueError("Changed training baseline")
    examples(rows,previous["details"])
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
    verify()
    with store.connect() as db:
        geometry = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                                         (r["id"],)).fetchone()[0]) for r in rows]
    keys = {k for d in previous["details"] for k in d["ids"]}
    vectors = {}
    for r,raw in read_crops(store,[r for r in rows if r["id"] in keys],check):
        with Image.open(BytesIO(raw),formats=["PNG"]) as image:
            vectors[r["id"]] = appearance(image,(0,0,*image.size))
    if digest(vectors)!=previous["features"]:
        raise ValueError("Appearance vectors changed")
    report = analyze(previous["details"],rows,vectors,geometry,check)
    verify()
    report.update(source=source,geometry=digest(geometry),vectors=vectors,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  elapsed_s=time.monotonic()-start,timestamp=datetime.now(UTC).isoformat())
    save(folder/"arrival-quality.json",report | dict(checksum=digest(report)))
    print(report["elapsed_s"],json.dumps(report["counts"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(args.folder,Store(ROOT/config["database"],config),check)
