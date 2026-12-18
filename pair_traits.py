"""Check operator observations against Dexter and Rowan in archived training views."""
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse
import json
from statistics import median
import subprocess

from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest, split_membership
from reviewed_dataset import save

PAIR = ("Dexter","Rowan")
FEATURES = ("tone","grey_share","lower_pale","area","aspect")


def measure(raw, meta):
    import numpy as np
    from PIL import Image
    x,y,u,v = meta["box"]
    a,b,c,d = meta["crop_box"]
    if not (a<=x<u<=c and b<=y<v<=d):
        raise ValueError("Invalid crop")
    with Image.open(BytesIO(raw), formats=["PNG"]) as im:
        sx, sy = im.width/(c-a), im.height/(d-b)
        bounds = tuple(round(n) for n in ((x-a)*sx,(y-b)*sy,(u-a)*sx,(v-b)*sy))
        rgb = np.asarray(im.crop(bounds).convert("RGB").resize((64,64), Image.Resampling.BOX),dtype=float)
    light = rgb.mean(axis=2)
    neutral = np.ptp(rgb,axis=2)<=40
    core = light[16:48,16:48]
    grey = (core>=60) & (core<145) & neutral[16:48,16:48]
    # Look for a pale lower patch with dark pixels directly above it.
    pale = (rgb.min(axis=2)>=150) & neutral
    lower = pale[42:62] & (light[34:54]<90) & (light[38:58]<90)
    return dict(tone=float(np.median(core)), grey_share=float(grey.mean()),
                lower_pale=int(lower.sum()),area=(u-x)*(v-y),aspect=(u-x)/(v-y))


def summarize(items):
    days = defaultdict(list)
    frames = defaultdict(dict)
    for row in items:
        if row["split"]!="train" or row["label"] not in PAIR:
            raise ValueError("Only training views of this pair")
        days[row["day"]].append(row)
        group = frames[(row["session"],row["captured_utc"])]
        if row["label"] in group:
            raise ValueError("Duplicate identity in a frame")
        group[row["label"]] = row
    def stats(groups):
        result = {}
        for f in FEATURES:
            values = [pair[PAIR[0]][f]-pair[PAIR[1]][f] for pair in groups]
            result[f] = dict(higher=sum(v>0 for v in values),equal=values.count(0),
                             lower=sum(v<0 for v in values),
                             median_delta=round(median(values),4) if values else None)
        return result
    paired = [g for g in frames.values() if len(g)==2]
    return dict(same_frame=stats(paired), pairs=len(paired),
                by_day={day:stats([p for p in paired if p["Dexter"]["day"]==day]) for day in days},
                medians={day:{name:dict(count=len(rows), **{f:round(median(r[f] for r in rows),4)
                          for f in FEATURES}) for name in PAIR
                          if (rows:=[r for r in group if r["label"]==name])} for day,group in days.items()})


def audit(store, folder, check):
    manifest,screen,geometry = [json.loads((folder/f).read_text()) for f in
                                ("manifest.json","similarity.json","visibility.json")]
    version = digest({k:v for k,v in manifest.items() if k!="dataset_version"})
    if (version!=manifest["dataset_version"] or version!=screen["dataset_version"] or
            version!=geometry["version"] or screen["final"] is not False or screen["counts"]["cross_split"]):
        raise ValueError("Inconsistent training export")
    rows = [s for s in split_membership(manifest)["train"] if s["id"] not in screen["repeated_training"]]
    if len(rows)>256:
        raise ValueError("Training export too large")
    with store.connect() as db:
        metas = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                 for s in rows]
    if digest(metas)!=geometry["provenance"]:
        raise ValueError("Changed geometry")
    items = []
    for s,meta in zip(rows,metas,strict=True):
        if s["label"] not in PAIR:
            continue
        if len(items)%8==0:
            check()
        raw = store.crops.image(s["id"])
        if not raw or sha256(raw).hexdigest()!=s["id"]:
            raise ValueError("Changed crop")
        items.append(s | measure(raw,meta))
    check()
    return dict(version=version,summary=summarize(items),items=items)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        result = audit(Store(ROOT/config["database"],config),args.folder,check)
        result.update(timestamp=datetime.now(UTC).isoformat(),
                      revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
        save(args.folder/"pair-traits.json",result)
        print(json.dumps(result["summary"]))
