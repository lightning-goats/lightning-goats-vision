"""Screen an automatic dark-coat texture measurement on frozen training crops."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

from coat_scale import comparable
from dashboard import ROOT, Store
from fit_guard import diagnostic
from localized_traits import verify
from recognition import digest
from reviewed_dataset import save


def measure(raw, meta):
    import numpy as np
    from PIL import Image
    x,y,u,v = meta["box"]
    a,b,c,d = meta["crop_box"]
    if not (a<=x<u<=c and b<=y<v<=d):
        raise ValueError("Invalid target")
    with Image.open(BytesIO(raw),formats=["PNG"]) as im:
        sx,sy = im.width/(c-a),im.height/(d-b)
        dx,dy = .15*(u-x),.2*(v-y)
        area = (round((x-a+dx)*sx),round((y-b+dy)*sy),
                round((u-a-dx)*sx),round((v-b-dy)*sy))
        rgb = np.asarray(im.convert("RGB").crop(area),dtype=float)
    if min(rgb.shape[:2])<5:
        return None
    light = rgb.mean(axis=2)
    coat = (light>=18) & (light<145) & (np.ptp(rgb,axis=2)<=40)
    # Exclude samples touching bright backgrounds or deep shadow.
    interior = np.logical_and.reduce([coat[j:j+len(coat)-2,i:i+coat.shape[1]-2]
                                      for i in range(3) for j in range(3)])
    if interior.sum()<128 or interior.mean()<.35:
        return None
    center = light[1:-1,1:-1]
    diffs = []
    for axis in (0,1):
        overlap = (interior[:-1]&interior[1:]) if axis==0 else (interior[:,:-1]&interior[:,1:])
        diffs.append(abs(np.diff(center,axis=axis))[overlap])
    values = np.concatenate(diffs)
    if len(values)<128:
        return None
    return float(np.median(values)/np.median(center[interior]))


def compare(rows):
    if any(r["split"]!="train" or r["label"] not in ("Dexter","Rowan") for r in rows):
        raise ValueError("Expected training pair")
    result = {}
    for day in sorted({r["day"] for r in rows}):
        a,b = [[r for r in rows if r["label"]==name and r["day"]==day] for name in ("Dexter","Rowan")]
        groups = {}
        for group in ("all","similar_box","similar_both"):
            pairs = [(x,y) for x in a for y in b if group=="all" or
                     (comparable(-x["smaller_box"],-y["smaller_box"]) and (group=="similar_box" or
                      ("manual" in x and "manual" in y and comparable(-x["smaller_patch"],-y["smaller_patch"]))))]
            usable = [(x,y) for x,y in pairs if x["masked"] is not None and y["masked"] is not None]
            scores = {k:[sum(x[k]>y[k] for x,y in usable),sum(x[k]==y[k] for x,y in usable)]
                      for k in ("native_center","masked","smaller_box")}
            groups[group] = dict(total=len(pairs),usable=len(usable),scores=scores)
        result[day] = dict(groups=groups,support=[[sum(s["masked"] is not None for s in g),len(g)] for g in (a,b)])
    return result


def run(store,folder,check):
    manifest,screen,baseline,regions,previous = [json.loads((folder/f).read_text()) for f in
        ("manifest.json","similarity.json","pair-traits.json","paired-regions.json","coat-scale.json")]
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
                    or sha256(current[2]).hexdigest()!=r["id"] or any(ref[k]!=v for k,v in r.items())):
                raise ValueError("Review changed")
            result.append(ref | dict(masked=measure(current[2],json.loads(current[3]))))
    check()
    return dict(version=previous["version"],reference=digest(previous),summary=compare(result),items=result)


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
        save(args.folder/"coat-mask.json",result)
        for day,data in result["summary"].items():
            print(day,data)
