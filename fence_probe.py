"""Test whether repeating vertical edges explain misleading training coat texture."""
from datetime import UTC, datetime
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

from coat_mask import compare
from dashboard import ROOT, Store
from fit_guard import diagnostic
from localized_traits import verify
from recognition import digest
from reviewed_dataset import save


def periodicity(raw):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw),formats=["PNG"]) as im:
        light = np.asarray(im.convert("L"),dtype=float)
    h,w = light.shape
    if min(h,w)<32:
        return None
    strip = light[h//4:3*h//4,w//8:w-w//8]
    signal = np.diff(np.median(strip,axis=0))
    signal -= signal.mean()
    energy = signal @ signal
    if not energy:
        return 0.
    # At least three periods inside the strip. A single bright post should not suffice.
    return float(max([0.]+[(signal[:-k] @ signal[k:])/energy
                            for k in range(6,min(18,len(signal)//3)+1)]))


def evaluate(rows):
    measured = [r for r in rows if r["periodicity"] is not None]
    if len(measured)!=len(rows):
        raise ValueError("Insufficient sampling resolution")
    result = {}
    for feature,cutoff in (("periodicity",.35),("short_side",64)):
        def reject(r):
            return r[feature]>=cutoff if feature=="periodicity" else r[feature]<cutoff
        result[feature] = dict(
            rejected_obscured=sum(reject(r) and "manual" not in r for r in rows),
            rejected_visible=sum(reject(r) and "manual" in r for r in rows),
            ordering=compare([dict(r,masked=None) if reject(r) else r for r in rows]))
    return result


def run(store,folder,check):
    manifest,screen,baseline,regions,previous = [json.loads((folder/f).read_text()) for f in
        ("manifest.json","similarity.json","pair-traits.json","paired-regions.json","coat-mask.json")]
    rows = verify(manifest,screen,baseline,regions)
    if previous["version"]!=regions["version"]:
        raise ValueError("Wrong texture run")
    result = []
    with store.connect() as db:
        for i,(r,ref) in enumerate(zip(rows,previous["items"],strict=True)):
            if i%8==0:
                check()
            current = db.execute("SELECT label,revision,image,provenance FROM crops WHERE id=?",
                                 (r["id"],)).fetchone()
            if (not current or tuple(current[:2])!=(r["label"],r["revision"])
                    or sha256(current[2]).hexdigest()!=r["id"] or any(ref[k]!=v for k,v in r.items())
                    or ("manual" in ref)!=(regions["items"][r["id"]]["torso"] is not None)):
                raise ValueError("Review changed")
            x,y,u,v = json.loads(current[3])["box"]
            result.append(ref | dict(periodicity=periodicity(current[2]),short_side=min(u-x,v-y)))
    check()
    return dict(version=previous["version"],reference=digest(previous),summary=evaluate(result),items=result)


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
        save(args.folder/"fence-probe.json",result)
        for key,data in result["summary"].items():
            print(key,data["rejected_obscured"],data["rejected_visible"])
            for day,s in data["ordering"].items():
                print(day,s["support"],s["groups"]["all"])
