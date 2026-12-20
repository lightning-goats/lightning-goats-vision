"""Training-only comparison of coat ridge losses by animal and day."""
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time

from coat_ridge import CONFIG, folds
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest, NAMES
from recurring_views import unchanged
from replay_inputs import cached_matrix
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def summary(samples, guesses, method):
    result = {n:Counter() for n in (*NAMES,"other")}
    for row,guess in zip(samples,guesses,strict=True):
        actual = row["label"]
        name = guess[method][0] if guess[method] else None
        group = actual if actual in NAMES else "other"
        result[group]["support"] += 1
        if name:
            if actual==name:
                result[group]["correct"] += 1
            else:
                result[group]["wrong"] += 1
                result[name]["false"] += 1
    return result


def drop_color(matrix, band):
    """Omit one RGB strip and keep total color and texture weights unchanged."""
    import numpy as np
    if matrix.ndim!=2 or matrix.shape[1]!=630 or band not in ("upper","middle","lower"):
        raise ValueError("Expected a three-band combined descriptor")
    offset=48*("upper","middle","lower").index(band)
    result=matrix.copy()
    result[:,offset:offset+48]=0
    color=result[:,:144]
    retained=np.linalg.norm(color,axis=1)
    if not np.isfinite(matrix).all() or not (retained>0).all():
        raise ValueError("Invalid color features")
    color*=(np.linalg.norm(matrix[:,:144],axis=1)/retained)[:,None]
    return result


def run(folder, check, omitted=None, *, color_ablation=False):
    start = time.monotonic()
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"],config)
    def load(key):
        return json.loads((folder/(key+".json")).read_text())
    manifest = load("manifest")
    gallery,_ = partition(manifest,load("similarity"))
    probe = load("coat-probe")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if (not unchanged(manifest,snapshot(store,days,"America/Denver"))
                or probe["version"]!=manifest["dataset_version"]):
            raise ValueError("Changed reviews")
    verify()
    checksum = probe["scores"]["combined"]["feature_sha256"]
    with (folder/"proposal-gallery.f64").open("rb") as stream:
        matrix = cached_matrix(stream.read(320*630*8+1),len(gallery),checksum)
    with store.connect() as db:
        records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                   (s["id"],)).fetchone()[0]) for s in gallery]
    marks = flags(records)
    report = dict(config=CONFIG,version=manifest["dataset_version"],seed=None,
                  selection=digest(gallery),geometry=digest(records),feature_sha256=checksum,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  timestamp=datetime.now(UTC).isoformat(),omitted=omitted,results={})
    modes=("none","upper","middle","lower") if color_ablation else ("none","goat","goat-day")
    for mode in modes:
        vectors=drop_color(matrix,mode) if color_ablation and mode!="none" else matrix
        res = folds(gallery,vectors,marks,check,omitted,balance="none" if color_ablation else mode)
        report["results"][mode]=res
        for method in ("ridge","daily"):
            totals = summary(gallery,res["predictions"],method)
            print(mode,method,*(sum(r[k] for r in totals.values()) for k in ("correct","wrong")),
                  {n:[v["correct"],v["wrong"],v["false"]] for n,v in totals.items()},flush=True)
    verify()
    report["elapsed_s"]=round(time.monotonic()-start,3)
    key = digest(report)
    prefix="drop-color-" if color_ablation else "balanced-coat-"
    save(folder/(prefix+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--omit",choices=NAMES)
    parser.add_argument("--drop-color",action="store_true",help="Compare omitting each color band with uniform sample weights")
    args=parser.parse_args()
    with diagnostic(True) as check:
        run(args.folder,check,args.omit,color_ablation=args.drop_color)
