"""Offline rear-pen change proposals from other training days, independent of target boxes."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, UTC
from hashlib import sha256
from io import BytesIO
import json
import subprocess
import time
from zoneinfo import ZoneInfo

from dashboard import ROOT, Store
from detector_dataset import examples, snapshot
from fit_guard import diagnostic
from recognition import digest
from reviewed_dataset import save
from scene_audit import recover_boxes
from snapshot_archive import describe, cutoff, MAX_JPEG, outside_targets
from rear_probe import compare

ZONE = ZoneInfo("America/Denver")
ROI = (384,144,928,352)
STEP = 4


def plane(raw):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw),formats=["JPEG"]) as im:
        if im.size != (1280,720):
            raise ValueError("Unexpected resolution")
        return np.asarray(im.crop(ROI).convert("L").reduce(STEP),dtype=np.int16)


def candidates(query, references):
    import numpy as np
    from PIL import Image, ImageFilter
    if len(references)!=9 or any(x.shape!=query.shape for x in references):
        raise ValueError("Nine aligned references required")
    background = np.median(references,axis=0)
    mad = np.median(np.abs(references-background),axis=0)
    dark = background-query
    mask = (dark>=np.maximum(24,3*mad)) & (query<120)
    closed = Image.fromarray(mask.astype("uint8")).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    todo = set(zip(*np.asarray(closed).nonzero()))
    result = []
    while todo:
        cells = [todo.pop()]
        for y,x in cells:
            for v in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if v in todo:
                    cells.append(v)
                    todo.remove(v)
        if len(cells)<45:
            continue
        ys,xs = zip(*cells)
        a,b,c,d = map(int,(min(xs),min(ys),max(xs)+1,max(ys)+1))
        w,h = c-a,d-b
        if not (7<=w<=46 and 6<=h<=36 and .42<=w/h<=3 and len(cells)>=.28*w*h):
            continue
        box = [ROI[0]+STEP*(a-1),ROI[1]+STEP*(b-1),ROI[0]+STEP*(c+1),ROI[1]+STEP*(d+1)]
        result.append(dict(box=box,score=len(cells)/(w*h)))
    return sorted(result,key=lambda p:(-p["score"],p["box"]))[:5]


def local(stamp):
    t = datetime.fromisoformat(stamp).astimezone(ZONE)
    return t.date().isoformat(),t.hour*60+t.minute


def select(pool, day, minute):
    by_day = defaultdict(list)
    for key,(date,clock,_) in pool.items():
        if date!=day:
            by_day[date].append((abs(clock-minute),key))
    selected = sorted((sorted(rows)[:3],date) for date,rows in by_day.items() if len(rows)>=3)
    if len(selected)<3:
        raise ValueError("Need three other training dates")
    return [key for rows,date in selected[:3] for _,key in rows]


def run(store, day, check):
    start = time.monotonic()
    root = store.path.parent
    days = json.loads((root/"recording-days.json").read_text())
    if days.get(day)!="train":
        raise ValueError("Training day required")
    manifest = snapshot(store,days)
    samples = [s for s in manifest["samples"] if s["split"]=="train"]
    if len(samples)>32 or not samples:
        raise ValueError("Expected 1-32 training scenes")
    check()
    pool = {}
    oldest = cutoff(root)
    with store.connect() as db:
        roles = {(k,v) for k,v in db.execute("SELECT kind,identifier FROM dataset_roles WHERE split='train'")}
        for p in sorted((root/"recordings/instar").glob("instar-*.jpg")):
            info = describe(p,oldest)
            if not info or info["channel"]!=13:
                continue
            date,clock = local(info["received"])
            key = info["session"]
            if (date!=day and days.get(date)=="train" and ("day",date) in roles and ("session",key) in roles):
                pool[key] = date,clock,p
    cache = {}
    rows = []
    skipped = Counter()
    for s,(raw,_) in zip(samples,examples(store,manifest,"train"),strict=True):
        check()
        if s["day"]!=day:
            continue
        with store.connect() as db:
            k = s["session"]
            scene = json.loads(db.execute("SELECT record FROM scene_reviews WHERE session=? AND revision=?",
                                          (k,s["revision"])).fetchone()[0])
            row = db.execute("SELECT report FROM snapshot_runs WHERE checksum=?",(k,)).fetchone()
            if outside_targets(db,scene):
                skipped["omission"]+=1
                continue
            report = json.loads(row[0]) if row else {}
            if report.get("threshold")!=.4 or report.get("received")!=scene["received"] or report.get("channel")!=13:
                skipped["no_baseline"]+=1
                continue
            base = report.get("detections")
            if base is None:
                base = recover_boxes(db,scene,report)
            if base is None or len(base)!=report["proposals"]:
                skipped["missing_boxes"]+=1
                continue
        refs = select(pool,day,local(scene["received"])[1])
        for key in refs:
            if key not in cache:
                check()
                path = pool[key][2]
                if not describe(path,cutoff(root)):
                    raise ValueError("Receipt expired")
                with path.open("rb") as f:
                    data = f.read(MAX_JPEG+1)
                if len(data)>MAX_JPEG or sha256(data).hexdigest()!=key:
                    raise ValueError("Changed reference")
                cache[key] = plane(data)
        proposed = candidates(plane(raw),[cache[key] for key in refs])
        rows.append(dict(session=k,references=refs,baseline=digest(base),review=s["review"],
                         result=compare(scene["targets"],base,proposed,0)))
    check()
    if not rows or snapshot(store,days)["version"]!=manifest["version"]:
        raise ValueError("No stable paired scenes")
    counts = Counter()
    for row in rows:
        r = row["result"]
        counts.update({k:v for k,v in r.items() if type(v) is int})
        counts["added"]+=len(r["added"])
    return dict(timestamp=datetime.now(UTC).isoformat(),day=day,version=manifest["version"],rows=rows,
                counts=counts,skipped=skipped,references=len(cache),elapsed_s=time.monotonic()-start,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day")
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"],config)
    with diagnostic(True) as check:
        result = run(store,args.day,check)
        save(store.path.parent/("rear-change-"+digest(result)[:16]+".json"),result)
        print(len(result["rows"]),result["counts"],result["skipped"],result["references"],result["elapsed_s"])
