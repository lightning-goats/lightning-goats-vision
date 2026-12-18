"""Challenge a Dexter versus Rowan texture clue with automatic and size controls."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

from dashboard import ROOT, Store
from fit_guard import diagnostic
from localized_traits import patch, verify
from recognition import digest
from reviewed_dataset import save


def contrast(image):
    import numpy as np
    lum = np.asarray(image,dtype=float).mean(axis=2)
    differences = np.concatenate([np.diff(lum,axis=k).ravel() for k in (0,1)])
    return float(np.median(abs(differences))/max(1,np.median(lum)))


def features(raw, meta, region):
    from PIL import Image
    x,y,u,v = meta["box"]
    a,b,c,d = meta["crop_box"]
    if not (a<=x<u<=c and b<=y<v<=d):
        raise ValueError("Invalid target")
    with Image.open(BytesIO(raw),formats=["PNG"]) as im:
        image = im.convert("RGB")
        sx,sy = image.width/(c-a),image.height/(d-b)
        cx,cy = ((x+u)/2-a)*sx, ((y+v)/2-b)*sy
        dx,dy = (u-x)*sx/6,(v-y)*sy/6
        center = image.crop(tuple(round(k) for k in (cx-dx,cy-dy,cx+dx,cy+dy)))
        if min(center.size)<2:
            raise ValueError("Tiny target")
        def scaled(p):
            return contrast(p.resize((16,16),Image.Resampling.BOX))
        result = dict(center=scaled(center), native_center=contrast(center),
                      smaller_box=-(u-x)*(v-y))
        if region is not None:
            torso = patch(image,region)
            result.update(manual=scaled(torso),native_manual=contrast(torso),
                          smaller_patch=-torso.width*torso.height)
        return result


def comparable(a,b):
    return max(a,b)<=1.5*min(a,b)


def rank(rows):
    """Report same-day ordering only. Repeated pairings are not independent trials."""
    if any(r["split"]!="train" or r["label"] not in ("Dexter","Rowan") for r in rows):
        raise ValueError("Expected training pair")
    result = {}
    for day in sorted({r["day"] for r in rows}):
        result[day] = {}
        for group in ("all","visible","similar"):
            members = [r for r in rows if r["day"]==day and (group=="all" or "manual" in r)]
            left = [r for r in members if r["label"]=="Dexter"]
            right = [r for r in members if r["label"]=="Rowan"]
            pairs = [(x,y) for x in left for y in right if group!="similar" or
                     (comparable(-x["smaller_box"],-y["smaller_box"]) and
                      comparable(-x["smaller_patch"],-y["smaller_patch"]))]
            keys = ["center","native_center","smaller_box"]
            if group!="all":
                keys += ["manual","native_manual","smaller_patch"]
            result[day][group] = dict(pairs=len(pairs),
                dexter=len({x["id"] for x,y in pairs}), rowan=len({y["id"] for x,y in pairs}),
                scores={k:dict(wins=sum(x[k]>y[k] for x,y in pairs),
                               ties=sum(x[k]==y[k] for x,y in pairs)) for k in keys})
    return result


def run(store,folder,check):
    manifest,screen,baseline,regions,previous = [json.loads((folder/f).read_text()) for f in
        ("manifest.json","similarity.json","pair-traits.json","paired-regions.json","localized-traits.json")]
    rows = verify(manifest,screen,baseline,regions)
    if previous["annotations"]!=digest(regions) or previous["version"]!=regions["version"]:
        raise ValueError("Changed annotations")
    result = []
    with store.connect() as db:
        for i,(r,ref) in enumerate(zip(rows,previous["items"],strict=True)):
            if i%8==0:
                check()
            current = db.execute("SELECT label,revision,image,provenance FROM crops WHERE id=?",
                                 (r["id"],)).fetchone()
            if (not current or tuple(current[:2])!=(r["label"],r["revision"])
                    or sha256(current[2]).hexdigest()!=r["id"] or r["id"]!=ref["id"]):
                raise ValueError("Review changed")
            values = features(current[2],json.loads(current[3]),regions["items"][r["id"]]["torso"])
            if values["smaller_box"]!=-ref["area"] or values.get("manual")!=ref.get("texture"):
                raise ValueError("Reference measurement changed")
            result.append(r | values)
    check()
    return dict(version=previous["version"],annotations=previous["annotations"],
                summary=rank(result),items=result)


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
        save(args.folder/"coat-scale.json",result)
        for day,groups in result["summary"].items():
            for group,stats in groups.items():
                print(day,group,stats["pairs"],stats["dexter"],stats["rowan"],
                      {k:(v["wins"],v["ties"]) for k,v in stats["scores"].items()})
