"""Replay competing arrivals using only reviewed training crop descriptors."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, UTC
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest
from recurring_views import unchanged
from replay_inputs import read_crops
from reviewed_dataset import save, snapshot
from tracking import Tracker, Detection, appearance


def encounters(rows):
    """Pair each incumbent with its nearest earlier same-day receipt and each peer."""
    sessions = defaultdict(list)
    for r in rows:
        if r["split"]!="train":
            raise ValueError("Training only")
        if r["label"] in NAMES:
            sessions[r["session"]].append(r)
    previous = {}
    for group in sorted(sessions.values(),key=lambda g:g[0]["captured_utc"]):
        counts = Counter(r["label"] for r in group)
        unique = [r for r in group if counts[r["label"]]==1]
        for target in unique:
            old = previous.get((target["day"],target["label"]))
            if not old:
                continue
            elapsed = (datetime.fromisoformat(target["captured_utc"])-
                       datetime.fromisoformat(old["captured_utc"])).total_seconds()
            if elapsed<=0:
                continue
            for peer in unique:
                if target["label"]!=peer["label"]:
                    yield old,target,peer,elapsed
        for r in unique:
            previous[r["day"],r["label"]] = r


def outcome(features,method,reverse):
    prior,target,peer = features
    tracker = Tracker(method)
    key = tracker.step(0,0,[Detection((50,0,150,100),prior)])[0].track
    boxes = [Detection((0,0,100,100),target),Detection((100,0,200,100),peer)]
    if reverse:
        boxes.reverse()
    matches = tracker.step(0,1,boxes)
    target_match,peer_match = matches[::-1] if reverse else matches
    if target_match.track==key:
        return "correct"
    return "wrong" if peer_match.track==key else "lost"


def run(folder,store,check):
    from PIL import Image
    start = time.monotonic()
    manifest = json.loads((folder/"manifest.json").read_text())
    rows,_ = partition(manifest,json.loads((folder/"similarity.json").read_text()))
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
    verify()
    cases = list(encounters(rows))
    keys = {r["id"] for a,b,c,_ in cases for r in (a,b,c)}
    vectors = {}
    for r,raw in read_crops(store,[r for r in rows if r["id"] in keys],check):
        with Image.open(BytesIO(raw),formats=["PNG"]) as image:
            vectors[r["id"]] = appearance(image,(0,0,*image.size))
    details = []
    for i,(a,b,c,seconds) in enumerate(cases):
        if i%10==0:
            check()
        ids = [r["id"] for r in (a,b,c)]
        features = [vectors[k] for k in ids]
        results = {method:[outcome(features,method,reverse) for reverse in (False,True)]
                   for method in ("motion","appearance")}
        details.append(dict(ids=ids,seconds=seconds,target=b["label"],peer=c["label"],**results))
    verify()
    report = dict(version=manifest["dataset_version"],selection=digest(rows),features=digest(vectors),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  elapsed_s=time.monotonic()-start,timestamp=datetime.now(UTC).isoformat(),details=details)
    save(folder/"arrival-appearance.json",report | dict(checksum=digest(report)))
    print(len(keys),len(cases),report["elapsed_s"])
    for method in ("motion","appearance"):
        print(method,Counter(v for row in details for v in row[method]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(args.folder,Store(ROOT/config["database"],config),check)
