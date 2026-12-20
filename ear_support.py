"""Check high-margin training predictions against independent days and frame locations."""
import argparse
from collections import Counter
from datetime import datetime, UTC
from hashlib import sha256
import json
from math import dist
from pathlib import Path
import subprocess
import time

from coat_validation import partition
from dashboard import ROOT, Store
from ear_color import CONFIG, combine_visibility, extract
from fit_guard import diagnostic
from recognition import digest
from recurring_views import unchanged
from replay_inputs import read_crops
from reviewed_dataset import save, snapshot

MIN_DISTANCE = .20


def center(meta):
    w,h = meta["frame_size"]
    x,y,u,v = meta["box"]
    if not (0<=x<u<=w and 0<=y<v<=h):
        raise ValueError("Invalid frame coordinates")
    return ((x+u)/(2*w),(y+v)/(2*h))


def support(ranked,choice,positions):
    best,near = ranked[0]
    other = next(v for v,r in ranked if r["label"]!=near["label"])
    if (choice["reference"]!=near["id"] or choice["name"]!=near["label"]
            or abs(best-other-choice["margin"])>1e-10):
        raise ValueError("Changed nearest match")
    first = positions[near["id"]]
    days = set()
    out = {}
    for value,r in ranked:
        if r["day"] in days:
            continue
        days.add(r["day"])
        if r["label"]!=near["label"]:
            continue
        # A vote requires a competing identity on that same date.
        rival = next((v for v,s in ranked if s["day"]==r["day"] and s["label"]!=r["label"]),None)
        if rival is None or value<=rival:
            continue
        out[r["day"]] = dict(id=r["id"],margin=value-rival,
                             distance=dist(first,positions[r["id"]]),score=value)
    peers = [v for day,v in out.items() if day!=near["day"]]
    return dict(votes=out,day=near["day"] in out and bool(peers),
                place=near["day"] in out and any(v["distance"]>=MIN_DISTANCE for v in peers),
                strict=near["day"] in out and any(v["score"]>other for v in peers))


def run(folder,store,check,batch=None):
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        d = load(name)
        if d.pop("checksum")!=digest(d):
            raise ValueError("Changed report")
        return d
    manifest = load("manifest")
    gallery,_ = partition(manifest,load("similarity"))
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
    verify()
    tags = checked("view-tags")
    annotations,loc,old,vis = [checked("ear-"+n) for n in ("boxes","locate","automatic","visibility")]
    boxes = annotations["boxes"]
    rows = [r for r in gallery if r["id"] in boxes]
    if (len(rows)!=len(boxes) or len(rows)>160 or annotations["selection"]!=digest(gallery)
            or vis["baseline"]!=digest(old) or vis["config"]!=CONFIG or vis["locator"]!=digest(loc)
            or vis["source"]!=digest([tags,annotations,manifest["dataset_version"]])):
        raise ValueError("Inconsistent comparison")
    decisions = combine_visibility(rows,boxes,old["five"]["decisions"],vis["unclear"]["decisions"])
    auto = {p["id"]:p["box"] for p in loc["location"]["predictions"] if p["method"]=="mined"}
    kept = {d["id"]:d["results"]["fused"] for d in decisions if d["results"]["fused"]["margin"]>CONFIG["margin"]}
    if batch is not None:
        from ear_balance import balance
        selected = {r["id"] for r in rows[batch::2]}
        kept = {d["id"]:d["results"]["fused"] for d in decisions if d["id"] in selected}
    refs,queries,positions = {},{},{}
    with store.connect() as db:
        for r in rows:
            k = r["id"]
            meta = json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(k,)).fetchone()[0])
            if meta["session"]!=r["session"]:
                raise ValueError("Changed session")
            positions[k] = center(meta)
    for r,raw in read_crops(store,[r for r in rows if boxes[r["id"]] or r["id"] in kept],check):
        k = r["id"]
        if boxes[k]:
            refs[k] = extract(raw,boxes[k])
        if k in kept:
            queries[k] = extract(raw,auto[k])["fused"]
    if digest({k:sha256(v["fused_color"].tobytes()).hexdigest() for k,v in refs.items()})!=vis["references"]:
        raise ValueError("Reference changes")
    results = []
    for r in rows:
        k = r["id"]
        if k not in kept:
            continue
        if len(results)%8==0:
            check()
        ranked = sorted(((float(queries[k]@refs[s["id"]]["fused"]),s) for s in rows
                         if s["id"] in refs and all(s[f]!=r[f] for f in ("session","related_group","day"))),
                        key=lambda x:-x[0])
        votes = support(ranked,kept[k],positions)
        if batch is not None:
            results.append(dict(id=k,actual=r["label"],original=kept[k],balanced=balance(ranked)))
        else:
            results.append(dict(id=k,actual=r["label"],shown=kept[k]["name"],base=True,**votes))
    verify()
    for rule in (("base","day","place","strict") if batch is None else ()):
        print(rule,Counter((r["actual"],r["shown"]) for r in results if r[rule]))
    report = dict(source=digest(vis),positions=digest(positions),distance=MIN_DISTANCE,results=results,
                  support=Counter(r["label"] for r in rows),elapsed_s=time.monotonic()-start,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  timestamp=datetime.now(UTC).isoformat())
    name = "ear-support.json"
    if batch is not None:
        name = f"ear-balance-{batch}.json"
        report.update(batch=batch,selection=digest([r["id"] for r in rows]),margin=CONFIG["margin"])
    save(folder/name,report|dict(checksum=digest(report)))
    print(report["elapsed_s"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    parser.add_argument("--balance",type=int,choices=(0,1))
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(args.folder,Store(ROOT/config["database"],config),check,args.balance)
