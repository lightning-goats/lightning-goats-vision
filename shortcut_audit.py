"""Measure location, surroundings and time associations on reviewed training stills only."""

import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, dist, floor
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from dashboard import ROOT, Store
from crop_queue import training_reviews
from recognition import NAMES, digest, normalize, split_membership
from reviewed_dataset import FEATURE_VERSION, features, save

LIMIT = 256


def coat_features(vector):
    """Ignore left/right pose by sorting the RGB values within spatial bands."""
    if len(vector) != 384:
        raise ValueError("Expected an 8 by 8 RGB grid with complements")
    channels = [vector[i::6] for i in (0,2,4)]
    light = [sum(pixel)/3 for pixel in zip(*channels)]
    average = mean(light)
    def ordered(planes, size):
        return [value for plane in planes for start in range(0,64,size)
                for value in sorted(plane[start:start+size])]
    return {
        "sorted_rgb": ordered(channels,64),
        "strip_rgb": ordered(channels,16),
        "contrast": sorted(x-average for x in light),
        "chroma": ordered([[x-y for x,y in zip(plane,light)] for plane in channels],64),
    }


def appearance_pairs(rows, fields=("grid","color","center")):
    """Compare the frozen grid with mean crop color and position on identical pairs."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["camera"],row["session"]].append(row)
    bands = ("near","apart","different_days")
    votes = {band:defaultdict(list) for band in bands}
    for anchor in rows:
        for (camera,key),peers in groups.items():
            if camera!=anchor["camera"] or key==anchor["session"] or len(peers)<2:
                continue
            same = [p for p in peers if p["label"]==anchor["label"]]
            if len(same)!=1 or len({p["label"] for p in peers})!=len(peers):
                continue
            target, = same
            if any(p["stamp"]!=target["stamp"] for p in peers):
                raise ValueError("Inconsistent peer receipt")
            if anchor["day"]!=target["day"]:
                band = "different_days"
            else:
                band = "near" if abs(anchor["stamp"]-target["stamp"])<3600 else "apart"
            results = {}
            for field in fields:
                positive = dist(anchor[field],target[field])
                negatives = [dist(anchor[field],p[field]) for p in peers if p is not target]
                results[field] = mean(1 if positive<d else .5 if positive==d else 0 for d in negatives)
            votes[band][anchor["label"]].append(results)

    def summarize(items):
        return dict(comparisons=len(items),**{
            field:round(mean(r[field] for r in items),4) if items else None for field in fields})
    return {band:dict(overall=summarize([v for values in group.values() for v in values]),
                      per_goat={name:summarize(group[name]) for name in NAMES})
            for band,group in votes.items()}


def surroundings(raw, meta):
    """Mean RGB outside the padded goat crop. Exclude an extra border for resizing."""
    if not raw or not meta.get("context_box") or not meta.get("crop_box"):
        return None
    from PIL import Image, ImageStat
    left, top, right, bottom = meta["context_box"]
    x,y,r,b = meta["crop_box"]
    if not (left <= x < r <= right and top <= y < b <= bottom):
        raise ValueError("Inconsistent crop bounds")
    with Image.open(BytesIO(raw), formats=["PNG"]) as im:
        if im.mode != "RGB" or max(im.size) > 1280:
            raise ValueError("Invalid context")
        sx,sy = im.width/(right-left), im.height/(bottom-top)
        bounds = (max(0,floor((x-left)*sx)-2), max(0,floor((y-top)*sy)-2),
                  min(im.width,ceil((r-left)*sx)+2), min(im.height,ceil((b-top)*sy)+2))
        mask = Image.new("L",im.size,255)
        mask.paste(0,bounds)
        stats = ImageStat.Stat(im,mask)
        return stats.mean if stats.count[0] >= im.width*im.height/5 else None


def measure(rows):
    groups = defaultdict(lambda:defaultdict(list))
    for row in rows:
        groups[row["camera"]][row["session"]].append(row)
    votes = defaultdict(list)
    per_goat = {}
    for name in NAMES:
        subset = [r for r in rows if r["label"] == name]
        per_goat[name] = {"samples":len(subset), "sessions":len({r["session"] for r in subset}),
                          "days":len({r["day"] for r in subset}),
                          "thirds":dict(Counter(r["third"] for r in subset)),
                          "hours":dict(Counter(str(r["hour"]) for r in subset))}
    for anchor in rows:
        for key, peers in groups[anchor["camera"]].items():
            if key == anchor["session"]:
                continue
            same = [p for p in peers if p["label"] == anchor["label"]]
            if len(same) != 1:
                continue
            for field in ("center","surroundings"):
                origin, target = anchor[field], same[0][field]
                others = [p[field] for p in peers if p["label"] != anchor["label"] and p[field] is not None]
                if origin is None or target is None or not others:
                    continue
                positive = dist(origin,target)
                # One vote per reference crop and other receipt, regardless of crowd size.
                votes[field].append(mean(1 if positive < d else .5 if positive == d else 0
                                         for d in (dist(origin,o) for o in others)))
    return {"samples":len(rows),"sessions":len({r["session"] for r in rows}),
            "days":len({r["day"] for r in rows}),"per_goat":per_goat,
            "matched":{k:{"comparisons":len(votes[k]),
                          "closer_fraction":round(mean(votes[k]),4) if votes[k] else None}
                       for k in ("center","surroundings")}}


def audit(store, manifest, similarity):
    version = digest({k:v for k,v in manifest.items() if k != "dataset_version"})
    if (version != manifest["dataset_version"] or manifest["synthetic"]
            or manifest["embedding_revision"]!=FEATURE_VERSION
            or similarity["dataset_version"] != version or similarity["final"]):
        raise ValueError("Expected the matching reviewed export and non-final similarity report")
    train = split_membership(manifest)["train"]
    expected = digest(sorted((s["id"],s["revision"],s["label"],s["session"],s["captured_utc"],s["track"])
                             for s in train))
    samples = [s for s in train if s["label"] in NAMES and s["id"] not in similarity["repeated_training"]]
    zone = ZoneInfo(manifest["timezone"])
    observations = []
    receipts = []
    with store.connect() as db:
        db.execute("BEGIN")
        if training_reviews(db,NAMES,manifest["timezone"]) != expected:
            raise ValueError("Review changed. Refresh the export")
        for sample in sorted(samples,key=lambda s:(s["captured_utc"],s["id"]),reverse=True):
            if len(observations) >= LIMIT:
                break
            for field in ("id","session","day","related_group"):
                if not db.execute("""SELECT 1 FROM dataset_roles
                    WHERE kind=? AND identifier=? AND split='train'""",(field,sample[field])).fetchone():
                    raise ValueError("Unverified training split")
            row = db.execute("SELECT provenance,revision,label FROM crops WHERE id=?",(sample["id"],)).fetchone()
            if not row or row["revision"] != sample["revision"] or row["label"] != sample["label"]:
                raise ValueError("Review changed. Refresh the export")
            meta = json.loads(row["provenance"])
            stamp = datetime.fromisoformat(meta["captured_utc"]).astimezone(zone)
            if (stamp.date().isoformat() != sample["day"] or meta["session"] != sample["session"]
                    or meta["captured_utc"] != sample["captured_utc"]):
                raise ValueError("Receipt mismatch")
            if meta.get("origin") not in ("instar-snapshot","instar-manual") or meta.get("timestamp_basis") != "received":
                continue
            w,h = meta["frame_size"]
            x,y,r,b = meta["box"]
            if not (0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError("Invalid position")
            center = ((x+r)/(2*w),(y+b)/(2*h))
            context = db.execute("SELECT image FROM crop_context WHERE crop_id=?",(sample["id"],)).fetchone()
            raw = context[0] if context else None
            crop = db.execute("SELECT image FROM crops WHERE id=?",(sample["id"],)).fetchone()[0]
            if sha256(crop).hexdigest()!=sample["id"]:
                raise ValueError("Training crop changed")
            vector,_ = features(crop)
            # The descriptor interleaves each RGB value with its complement.
            color = [mean(vector[i::6]) for i in (0,2,4)]
            receipts.append((sample["id"],digest(meta),sha256(raw).hexdigest() if raw else None))
            observations.append(dict(label=sample["label"], day=sample["day"], hour=stamp.hour,
                camera=(meta["channel"],w,h),session=sample["session"],center=center,
                stamp=stamp.timestamp(),grid=normalize(vector),color=color, **coat_features(vector),
                third=("left","middle","right")[int(3*center[0])],surroundings=surroundings(raw,meta)))
    return {"dataset_version":version, "generated":datetime.now(UTC).isoformat(), "training_reviews":expected,
            "latest_review":max((s["reviewed_utc"] for s in train),default=None), "input_digest":digest(receipts), "timezone":manifest["timezone"],
            "eligible_named":len(samples),"limit":LIMIT,"appearance":appearance_pairs(observations),
            "coat_comparison":appearance_pairs(observations, ("sorted_rgb","strip_rgb","contrast","chroma")),
            **measure(observations)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--config",type=Path,default=ROOT/"config.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    store = Store(ROOT/config["database"],config)
    result = audit(store, json.loads((args.folder/"manifest.json").read_text()),
                   json.loads((args.folder/"similarity.json").read_text()))
    save(args.folder/"shortcuts.json",result)
    save(store.path.parent/"shortcut-summary.json",result)
    print(json.dumps(result))
