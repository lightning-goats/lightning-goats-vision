"""Measure local freeze holds under known crop translations and recompression."""
from datetime import datetime,UTC
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from fit_guard import diagnostic
from private_identity import luminance,same_picture
from recognition import digest,NAMES
from recurring_views import unchanged
from replay_inputs import read_crops
from reviewed_dataset import save,snapshot
from vision_control import OverlayGate


def measure(im):
    from PIL import Image
    w,h=im.size
    inset=max(4,w//10)
    if 2*inset>=w or h<2:
        raise ValueError("Insufficient translation margin")
    box=(inset,h//10,w-inset,h-h//10)
    base=luminance(im,box)
    def compare(other):
        return dict(held=same_picture(base,other),
                    sites=sum(abs(a-b)>=15 for a,b in zip(base,other,strict=True)))
    out={str(px):compare(luminance(im,(box[0]-px,box[1],box[2]-px,box[3]))) for px in (0,1,2,3,4)}
    for quality in (72,85,93):
        raw=BytesIO()
        im.save(raw,format="JPEG",quality=quality)
        with Image.open(raw) as decoded:
            out["jpeg"+str(quality)]=compare(luminance(decoded,box))
    return out


def summary(rows):
    if not rows or any(r["label"] not in NAMES for r in rows):
        raise ValueError("Expected named examples")
    def counts(group):
        return dict(total=len(group),held={k:sum(r["cases"][k]["held"] for r in group)
                                          for k in rows[0]["cases"]})
    return {n:counts([r for r in rows if r["label"]==n]) for n in NAMES}|{
        "all":counts(rows),"correct":counts([r for r in rows if r["correct"]])}


def run(store,path):
    from PIL import Image
    start=time.monotonic()
    source=checked(path)
    folder=path.parent
    manifest=json.loads((folder/"manifest.json").read_text())
    gallery,_=partition(manifest,json.loads((folder/"similarity.json").read_text()))
    session=OverlayGate()
    def verify(check):
        if not session.allows_output():
            raise SystemExit("Vision control changed between batches")
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if (not unchanged(manifest,snapshot(store,days,"America/Denver")) or source["omitted"] is not None
                or source["version"]!=manifest["dataset_version"] or source["selection"]!=digest(gallery)):
            raise ValueError("Changed training selection")
    predictions=source["results"]["none"]["predictions"]
    if len(predictions)!=len(gallery):
        raise ValueError("Incomplete predictions")
    rows=[]
    for offset in range(0,len(gallery),96):
        with diagnostic(True) as check:
            verify(check)
            subset=gallery[offset:offset+96]
            for (sample,raw),p in zip(read_crops(store,subset,check),predictions[offset:offset+96],strict=True):
                if sample["label"] not in NAMES:
                    continue
                with Image.open(BytesIO(raw),formats=["PNG"]) as image:
                    cases=measure(image.convert("RGB"))
                rows.append(dict(id=sample["id"],label=sample["label"],cases=cases,
                                 correct=bool(p["ridge"] and p["ridge"][0]==sample["label"])))
            verify(check)
            print("Screened",offset+len(subset),flush=True)
    report=dict(source=digest(source),rows=rows,summary=summary(rows),elapsed_s=time.monotonic()-start,
                timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(
                    ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    key=digest(report)
    save(folder/("motion-controls-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],report["summary"])


if __name__=="__main__":
    import sys
    config=json.loads((ROOT/"config.json").read_text())
    run(Store(ROOT/config["database"],config),Path(sys.argv[1]))
