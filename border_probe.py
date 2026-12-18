"""Change query corners and equal-area center patches against a fixed training gallery."""
import argparse
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, floor
from pathlib import Path
import subprocess
import time

from backbone_probe import samples_for
from coat_probe import pixels, coat_features
from dashboard import ROOT, Store
from fit_guard import diagnostic
from marking_probe import decisions
from recognition import digest
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def patches(raw, meta):
    """Four patches of local scenery outside the crop plus a two-pixel guard."""
    from PIL import Image
    import numpy as np
    if not raw or not meta.get("context_box"):
        return None
    l,t,r,b = meta["context_box"]
    x,y,u,v = meta["crop_box"]
    if not (l<=x<u<=r and t<=y<v<=b):
        raise ValueError("Inconsistent context")
    with Image.open(BytesIO(raw), formats=["PNG"]) as im:
        if im.mode!="RGB" or max(im.size)>1280:
            raise ValueError("Unexpected context image")
        sx,sy = im.width/(r-l), im.height/(b-t)
        side = min(32,floor((x-l)*sx)-2,floor((y-t)*sy)-2,
                   im.width-ceil((u-l)*sx)-2,im.height-ceil((v-t)*sy)-2)
        if side<8:
            return None
        return [np.asarray(im.crop((a,c,a+side,c+side)).resize((8,8),Image.Resampling.BOX),dtype=float)
                for c in (0,im.height-side) for a in (0,im.width-side)]


def replace(rgb, tiles, *, center):
    if rgb.shape!=(48,48,3) or len(tiles)!=4:
        raise ValueError("Unexpected patch layout")
    out = rgb.copy()
    edges = (16,24) if center else (0,40)
    for (y,x),tile in zip(((a,b) for a in edges for b in edges),tiles,strict=True):
        if tile.shape!=(8,8,3):
            raise ValueError("Unexpected patch size")
        out[y:y+8,x:x+8] = tile
    return out


def changes(rows, usable, original, modified, days):
    def indexed(calls):
        return {s["id"]:s["shown"] for s in calls if s["days"]>=days}
    before,after = indexed(original),indexed(modified)
    counts = Counter()
    examples = []
    for row in rows:
        key,truth = row["id"],row["label"]
        if key not in usable:
            continue
        a,b = before.get(key),after.get(key)
        counts.update(samples=1,correct=int(a==truth),wrong=int(a is not None and a!=truth),
                      new_correct=int(b==truth),new_wrong=int(b is not None and b!=truth),
                      kept=int(a==truth and b==a),lost=int(a==truth and b!=truth),
                      avoided=int(a is not None and a!=truth and b!=a),
                      persistent_wrong=int(a is not None and a!=truth and b==a),
                      introduced=int(b is not None and b!=truth and b!=a),
                      switched=int(a is not None and b is not None and a!=b))
        if a!=b:
            examples.append(dict(id=key,actual=truth,before=a,after=b))
    return dict(counts=counts,changes=examples)


def run(store, folder, check, *, trim=False):
    started = time.monotonic()
    manifest,audit,prior,visibility,marking = [json.loads((folder/(f+".json")).read_text())
        for f in ("manifest","similarity","coat-probe","visibility","marking-probe")]
    rows = samples_for(manifest,audit)
    version = manifest["dataset_version"]
    if any(report["version"]!=version for report in (prior,visibility,marking)):
        raise ValueError("Changed training reports")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if snapshot(store,days,"America/Denver")!=manifest:
            raise ValueError("Reviews changed")
    verify()
    with store.connect() as db:
        metadata = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                    for s in rows]
    if digest(metadata)!=visibility["provenance"]:
        raise ValueError("Provenance changed")
    marks = flags(metadata)
    vectors, available, contexts = [], set(), []
    variants = {"trim":[]} if trim else {"corners":[],"center":[]}
    for i,(row,meta) in enumerate(zip(rows,metadata,strict=True)):
        if i%12==0:
            check()
        key = row["id"]
        raw = store.crops.image(key)
        if not raw or sha256(raw).hexdigest()!=key:
            raise ValueError("Crop changed")
        rgb,_ = pixels(raw)
        vectors.append(coat_features(rgb)["combined"])
        if trim:
            available.add(key)
            variants["trim"].append(coat_features(rgb,omit_corners=True)["combined"])
            continue
        context = store.crops.image(key,context=True)
        contexts.append(sha256(context).hexdigest() if context else None)
        tiles = patches(context,meta)
        if tiles is not None:
            available.add(key)
        for mode,queries in variants.items():
            queries.append(vectors[-1] if tiles is None else
                           coat_features(replace(rgb,tiles,center=mode=="center"))["combined"])
    if not available or sha256(b"".join(x.tobytes() for x in vectors)).hexdigest()!=prior["scores"]["combined"]["feature_sha256"]:
        raise ValueError("Missing context or changed gallery")
    def calls(queries):
        return decisions(rows,vectors,marks,[0]*len(rows),check,queries=queries)
    original = calls(vectors)
    def summary(c):
        return [(s["id"],s["actual"],s["shown"],s["days"]) for s in c]
    if summary(original)!=summary(marking["calls"]):
        raise ValueError("Baseline decisions changed")
    results = {}
    for mode,queries in variants.items():
        modified = (decisions(rows,queries,marks,[0]*len(rows),check) if trim else calls(queries))
        results[mode] = {str(d):changes(rows,available,original,modified,d) for d in (1,2)}
    verify()
    report = dict(version=version,selection=digest(rows),contexts=digest(contexts),
                  included=digest(sorted(available)),support=Counter(s["label"] for s in rows if s["id"] in available),
                  results=results,timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-started,3),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
    if trim:
        report["trimmed_features"] = sha256(b"".join(v.tobytes() for v in variants["trim"])).hexdigest()
        report["calls"] = modified
    save(folder/("trim-probe.json" if trim else "border-probe.json"),report)
    for mode,trial in results.items():
        for d,row in trial.items():
            print(mode,d,row["counts"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    parser.add_argument("--trim",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check,trim=args.trim)
