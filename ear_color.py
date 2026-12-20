"""Measure local head color on training days with manual and automatic regions."""
import argparse
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from coat_probe import coat_features, describe
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from head_location import locate
from recognition import digest, NAMES
from recurring_views import unchanged
from replay_inputs import read_crops
from reviewed_dataset import save, snapshot

CONFIG = dict(bins=12,minimum=16,margin=.02,seed=None)


def chroma(rgb):
    """Pool opponent colors by brightness in normalized RGB, allowing left/right flips."""
    import numpy as np
    if rgb.shape!=(48,48,3) or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>255:
        raise ValueError("Invalid RGB head patch")
    r,g,b = np.moveaxis(rgb.astype(float),-1,0)
    total = r+g+b
    chroma = lambda x: np.clip(((x/(total+48.)+.25)*2*CONFIG["bins"]).astype(int),0,CONFIG["bins"]-1)
    brightness = np.digitize(total/3,[CONFIG["minimum"],64,128,192])
    index = (brightness*CONFIG["bins"]+chroma(r-b))*CONFIG["bins"]+chroma(g-b)
    hist = np.bincount(index.ravel(),minlength=5*CONFIG["bins"]**2)
    return np.sqrt(hist/index.size)


def extract(raw,box):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw),formats=["PNG"]) as im:
        x,y,u,v = box
        if not (0<=x<u<=im.width and 0<=y<v<=im.height):
            raise ValueError("Invalid head crop")
        rgb = np.asarray(im.crop(box).convert("RGB").resize((48,48),Image.Resampling.BOX),float)
    head = coat_features(rgb)["combined"]
    color = chroma(rgb)
    whole = describe(raw)["combined"]
    return dict(whole=whole,head=head,color=color,head_color=np.concatenate([head,color])/np.sqrt(2),
                fused=np.concatenate([whole,head])/np.sqrt(2),
                fused_color=np.concatenate([whole,head,color])/np.sqrt(3))


def compare(rows,refs,queries,check,*,same_pose=None):
    import numpy as np
    if any(r["split"]!="train" or r["label"] not in NAMES for r in rows):
        raise ValueError("Training animals only")
    decisions = []
    for i,r in enumerate(rows):
        if i%12==0:
            check()
        key = r["id"]
        if key not in queries:
            continue
        candidates = [s for s in rows if s["id"] in refs and
                      all(s[k]!=r[k] for k in ("day","session","related_group"))]
        if same_pose is not None:
            candidates = [s for s in candidates if same_pose[s["id"]][:2]==same_pose[key][:2]]
        if {s["label"] for s in candidates}!={s["label"] for s in rows}:
            continue
        results = {}
        for method,query in queries[key].items():
            ranked = sorted(((float(query@refs[s["id"]][method]),s) for s in candidates),
                            key=lambda t:-t[0])
            best,near = ranked[0]
            other = next(v for v,t in ranked if t["label"]!=near["label"])
            results[method] = dict(name=near["label"],reference=near["id"],margin=best-other)
        decisions.append(dict(id=key,actual=r["label"],results=results))
    summary = {}
    if decisions:
        for method in decisions[0]["results"]:
            counts = Counter()
            for d in decisions:
                choice = d["results"][method]
                correct = choice["name"]==d["actual"]
                counts[d["actual"]]+=int(correct)
                counts["correct"]+=int(correct)
                if choice["margin"]>CONFIG["margin"]:
                    counts["kept" if correct else "wrong"]+=1
            summary[method]=dict(counts)
    return dict(total=len(decisions),support=Counter(d["actual"] for d in decisions),
                summary=summary,decisions=decisions)


def combine_visibility(rows,boxes,clear,unclear):
    for marked,items in ((True,clear),(False,unclear)):
        expected = [(r["id"],r["label"]) for r in rows if bool(boxes[r["id"]])==marked]
        if [(d["id"],d["actual"]) for d in items]!=expected:
            raise ValueError("Incomplete visibility replay")
    return clear+unclear


def visibility_audit(decisions, boxes, scores):
    """Evaluate pre-existing margins without using manual visibility in decisions."""
    from head_location import CONFIG as locator
    counts = {}
    for d in decisions:
        key = d["id"]
        whole,fused = (d["results"][m] for m in ("whole","fused"))
        for method,choice,accept in (
                ("whole",whole,True),("fused",fused,True),
                ("located",fused,scores[key]>=locator["minimum"]),
                ("agreement",fused,whole["name"]==fused["name"])):
            for group in ("all","clear" if boxes[key] else "unclear",d["actual"]):
                c = counts.setdefault(group,{}).setdefault(method,Counter())
                c["support"]+=1
                if not accept or choice["margin"]<=CONFIG["margin"]:
                    c["abstained"]+=1
                elif choice["name"]==d["actual"]:
                    c["correct"]+=1
                else:
                    c["wrong"]+=1
    return counts


def run(folder,store,check,stage):
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        r = load(name)
        if r.pop("checksum")!=digest(r):
            raise ValueError("Changed "+name)
        return r
    manifest = load("manifest")
    gallery,_ = partition(manifest,load("similarity"))
    tags,annotations = checked("view-tags"),checked("ear-boxes")
    boxes = annotations["boxes"]
    rows = [r for r in gallery if r["id"] in boxes]
    if (len(rows)!=len(boxes) or len(rows)>160 or tags["selection"]!=digest(gallery)
            or annotations["selection"]!=digest(gallery) or not set(tags["views"])<=set(boxes)
            or {r["label"] for r in rows}!=set(NAMES)):
        raise ValueError("Changed training selection")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed reviews")
    verify()
    source = digest([tags,annotations,manifest["dataset_version"]])
    report = dict(source=source,stage=stage,config=CONFIG)
    if stage=="locate":
        # Keep a query day and all its related groups outside the locator fit.
        if any(a["day"]!=b["day"] and (a["session"]==b["session"] or a["related_group"]==b["related_group"])
               for a in rows for b in rows):
            raise ValueError("Related groups span days")
        report["location"] = locate(rows,boxes,store.crops.image,check,aligned=True)
        print(report["location"]["summary"])
    else:
        refs,queries = {},{}
        if stage in ("automatic","kernel","visibility"):
            loc = checked("ear-locate")
            if loc["source"]!=source:
                raise ValueError("Changed locator inputs")
            auto = {p["id"]:p["box"] for p in loc["location"]["predictions"] if p["method"]=="mined"}
            report["locator"] = digest(loc)
            if stage=="visibility":
                scores = {p["id"]:p["score"] for p in loc["location"]["predictions"] if p["method"]=="mined"}
                if set(auto)!=set(boxes):
                    raise ValueError("Missing automatic proposal")
            if stage=="kernel":
                candidate = checked("head-kernel")
                if candidate["source"]!=digest(loc):
                    raise ValueError("Changed kernel inputs")
                auto = {p["id"]:p["box"] for p in candidate["predictions"]}
                if set(auto)!=set(boxes):
                    raise ValueError("Incomplete kernel predictions")
                report["candidate"] = digest(candidate)
        for r,raw in read_crops(store,rows,check):
            k = r["id"]
            if boxes[k]:
                refs[k] = extract(raw,boxes[k])
            if bool(boxes[k]) != (stage=="visibility"):
                queries[k] = refs[k] if stage=="manual" else extract(raw,auto[k])
        pair = [r for r in rows if r["label"] in ("Cosmo","Rowan")]
        for name,test,pose in (("five",rows,None),("pair",pair,None),("pose",pair,tags["views"])):
            if stage=="visibility" and name!="five":
                continue
            result = compare(test,refs,queries,check,same_pose=pose)
            report[name] = result
            print(name,result["total"],dict(result["support"]),result["summary"])
        report["references"] = digest({k:sha256(v["fused_color"].tobytes()).hexdigest() for k,v in refs.items()})
    if stage in ("kernel","visibility"):
        old = checked("ear-automatic")
        if (old["references"]!=report["references"] or old["source"]!=report["source"]
                or old["config"]!=report["config"] or old["locator"]!=report["locator"]):
            raise ValueError("Inconsistent automatic comparison")
        report["baseline"] = digest(old)
        if stage=="kernel":
            for task in ("pair","pose","five"):
                for a,b in zip(old[task]["decisions"],report[task]["decisions"],strict=True):
                    if (a["id"]!=b["id"] or a["actual"]!=b["actual"]
                            or a["results"]["whole"]!=b["results"]["whole"]):
                        raise ValueError("Changed query or baseline")
        else:
            unclear = report.pop("five")
            report["unclear"] = unclear
            decisions = combine_visibility(rows,boxes,old["five"]["decisions"],unclear["decisions"])
            report["visibility"] = visibility_audit(decisions,boxes,scores)
            print(json.dumps(report["visibility"]))
    verify()
    report.update(elapsed_s=time.monotonic()-start,timestamp=datetime.now(UTC).isoformat(),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    save(folder/("ear-"+stage+".json"),report|dict(checksum=digest(report)))
    print(report["elapsed_s"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("stage",choices=("manual","locate","automatic","kernel","visibility"))
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(args.folder,Store(ROOT/config["database"],config),check,args.stage)
