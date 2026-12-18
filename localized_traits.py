"""Evaluate manually located coat and foot cues on screened training crops only."""
import argparse
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import subprocess

from dashboard import ROOT, Store
from fit_guard import diagnostic
from pair_traits import PAIR
from recognition import digest, split_membership
from reviewed_dataset import save


def verify(manifest, screen, baseline, regions):
    version = digest({k:v for k,v in manifest.items() if k!="dataset_version"})
    if (manifest["dataset_version"]!=version or screen["dataset_version"]!=version
            or baseline["version"]!=version or regions["version"]!=version
            or screen["final"] is not False or screen["counts"]["cross_split"]
            or regions["source"]!=digest(baseline)):
        raise ValueError("Unmatched training inputs")
    rows = [s for s in split_membership(manifest)["train"]
            if s["label"] in PAIR and s["id"] not in screen["repeated_training"]]
    if not 1<=len(rows)<=256 or set(regions["items"])!={r["id"] for r in rows}:
        raise ValueError("Unexpected region membership")
    for row,item in zip(rows,baseline["items"],strict=True):
        if any(item[k]!=v for k,v in row.items()):
            raise ValueError("Changed reference label or membership")
    return rows


def patch(image, box):
    if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box):
        raise ValueError("Invalid patch")
    x,y,u,v = box
    if not (0<=x<u<=image.width and 0<=y<v<=image.height and min(u-x,v-y)>=16):
        raise ValueError("Invalid patch")
    return image.crop(box)


def describe(raw, boxes):
    import numpy as np
    from PIL import Image
    result = {}
    with Image.open(BytesIO(raw),formats=["PNG"]) as image:
        image = image.convert("RGB")
        if boxes["torso"] is not None:
            coat = patch(image,boxes["torso"])
            rgb = np.asarray(coat,dtype=float)
            lum = rgb.mean(axis=2)
            grey = (lum>=60) & (lum<145) & (np.ptp(rgb,axis=2)<=40)
            small = np.asarray(coat.resize((16,16),Image.Resampling.BOX),dtype=float).mean(axis=2)
            gradient = np.concatenate([np.diff(small,axis=k).ravel() for k in (0,1)])
            result.update(torso_tone=float(np.median(lum)),torso_grey=float(grey.mean()),
                          texture=float(np.median(abs(gradient))/max(1,np.median(small))))
        if boxes["foot"] is not None:
            rgb = np.asarray(patch(image,boxes["foot"]),dtype=float)
            pale = (rgb.min(axis=2)>=150) & (np.ptp(rgb,axis=2)<=40)
            dark = rgb.mean(axis=2)<90
            # Require dark leg support at two heights above each pale pixel.
            step = max(1,len(rgb)//12)
            result["foot_share"] = float((pale[2*step:] & dark[step:-step] & dark[:-2*step]).mean())
    return result


def summary(rows):
    if any(r["split"]!="train" or r["label"] not in PAIR for r in rows):
        raise ValueError("Unexpected query")
    def group(part):
        stats = {}
        for feature in ("tone","torso_tone","grey_share","torso_grey","texture","lower_pale","foot_share"):
            marker = "foot_share" if feature in ("lower_pale","foot_share") else "torso_tone"
            a,b = [[r for r in part if marker in r and r["label"]==name] for name in PAIR]
            matches = [(x,y) for x in a for y in b if x["session"]==y["session"]
                       and x["captured_utc"]==y["captured_utc"]]
            counts = Counter("Dexter" if x[feature]>y[feature] else
                             "Rowan" if x[feature]<y[feature] else "tie" for x,y in matches)
            stats[feature] = dict(paired=dict(counts), **{
                name:dict(n=len(items),median=round(median(r[feature] for r in items),5) if items else None)
                for name,items in zip(PAIR,(a,b))})
        return stats
    return {day:group([r for r in rows if r["day"]==day]) for day in sorted({r["day"] for r in rows})}


def run(store, folder, check):
    manifest,screen,baseline,regions = [json.loads((folder/f).read_text()) for f in
        ("manifest.json","similarity.json","pair-traits.json","paired-regions.json")]
    rows = verify(manifest,screen,baseline,regions)
    output = []
    with store.connect() as db:
        for i,(s,item) in enumerate(zip(rows,baseline["items"],strict=True)):
            if i%8==0:
                check()
            current = db.execute("SELECT label,revision,image FROM crops WHERE id=?",(s["id"],)).fetchone()
            if (not current or tuple(current[:2])!=(s["label"],s["revision"])
                    or sha256(current[2]).hexdigest()!=s["id"]):
                raise ValueError("Review or image changed")
            output.append(item | describe(current[2],regions["items"][s["id"]]))
    check()
    return dict(version=baseline["version"],annotations=digest(regions),summary=summary(output),items=output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        result = run(Store(ROOT/config["database"],config),args.folder,check)
        result.update(timestamp=datetime.now(UTC).isoformat(),
                      revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
        save(args.folder/"localized-traits.json",result)
        for day,data in result["summary"].items():
            print(day)
            for k,v in data.items():
                print(k,*[list(v[name].values()) for name in PAIR],v["paired"])
