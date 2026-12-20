"""Learn a single-crop veto from simultaneous Cosmo and Nova training pairs."""
from collections import defaultdict
from datetime import datetime,UTC
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from day_curve import training_inputs
from dashboard import ROOT,Store
from exposure_review import checked
from fit_guard import diagnostic
from recognition import digest
from replay_inputs import read_crops
from reviewed_dataset import save

CONFIG=dict(size=64,dark=110,radius=5,ridge=.1,threshold=0.)


def color(raw,*,box=None):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw),formats=["PNG"]) as im:
        if box is not None:
            if not (len(box)==4 and all(type(v)==int for v in box) and
                    0<=box[0]<box[2]<=im.width and 0<=box[1]<box[3]<=im.height):
                raise ValueError("Invalid head region")
            im=im.crop(box)
        rgb=np.asarray(im.convert("RGB").resize((64,64),Image.Resampling.BOX),float)
    # Record brightness and warm/cool color where nearby pixels look like dark coat.
    r,g,b=rgb.transpose(2,0,1)
    warm=np.clip(np.floor((r-b)/(r+g+b+30)*24)+5,0,11)
    light=np.floor((r+g+b)/96)
    dark=rgb.max(2)<CONFIG["dark"]
    k=CONFIG["radius"]
    a=np.pad(dark,((k+1,k),(k+1,k))).cumsum(0).cumsum(1)
    d=2*k+1
    nearby=a[d:,d:]+a[:-d,:-d]-a[d:,:-d]-a[:-d,d:]
    code=(warm+12*light+96*(nearby>=d*d/2)).astype(int)
    return np.sqrt(np.bincount(code.ravel(),minlength=192)/code.size)


def pairs(rows):
    groups=defaultdict(dict)
    for i,r in enumerate(rows):
        if r["split"]!="train":
            raise ValueError("Training only")
        if r["label"] in ("Cosmo","Nova"):
            group=groups[r["session"],r["captured_utc"]]
            if r["label"] in group:
                raise ValueError("Duplicate reviewed goat")
            group[r["label"]]=i
    return [(g["Cosmo"],g["Nova"]) for g in groups.values() if len(g)==2]


def fit(train,query):
    """Cosmo then Nova per pair. Fit differences. Center using training pair midpoints."""
    import numpy as np
    if len(train)<4 or len(train)%2 or not np.isfinite(train).all() or not np.isfinite(query).all():
        raise ValueError("Bad training pairs")
    def dist(x,y):
        return np.maximum(0,(x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T)
    d=dist(train,train)
    scale=float(np.median(d[np.triu_indices(len(train),1)]))
    if not scale>0:
        raise ValueError("Degenerate pairs")
    k=np.exp(-d/scale)
    contrast=k[:,1::2]-k[:,::2]
    gram=contrast[1::2]-contrast[::2]
    weights=np.linalg.solve(gram+CONFIG["ridge"]*np.eye(len(gram)),np.ones(len(gram)))
    center=float((contrast@weights).mean())
    q=np.exp(-dist(query,train)/scale)
    scores=(q[:,1::2]-q[:,::2])@weights-center
    key=digest([sha256(train.tobytes()).hexdigest(),scale,weights.tolist(),center,CONFIG])
    return key,scores


def crossday(rows,matrix,check,*,all_rows=None):
    import numpy as np
    matches=pairs(rows)
    models={}
    scores=np.zeros(len(rows))
    for day in sorted({r["day"] for r in rows}):
        check()
        test=[i for i,r in enumerate(rows) if r["day"]==day]
        excluded={(k,r[k]) for r in (all_rows or rows) if r["day"]==day for k in ("session","related_group")}
        train=[i for pair in matches if all(rows[j]["day"]!=day and
               all((k,rows[j][k]) not in excluded for k in ("session","related_group")) for j in pair)
               for i in pair]
        key,scores[test]=fit(matrix[train],matrix[test])
        models[day]=dict(checksum=key,pairs=len(train)//2)
    return models,scores


def metrics(rows,scores,calls,failures):
    matched=pairs(rows)
    retained=[i for i,v in enumerate(scores) if v>CONFIG["threshold"] and calls[i]=="Nova"]
    return dict(ordered=sum(int(scores[b]>scores[a]) for a,b in matched),pairs=len(matched),
                correct=sum(rows[i]["label"]=="Nova" for i in retained),
                wrong=sum(rows[i]["label"]!="Nova" for i in retained),
                transfers={m:sum(r["id"] in ids and float(scores[i])>0 for i,r in enumerate(rows))
                           for m,ids in failures.items()})


def run(source,absence,check):
    import numpy as np
    start=time.monotonic()
    base,gallery,original,_,_,verify=training_inputs(source,check)
    loss=checked(absence)
    if loss["source"]!=digest(base) or loss["models"]!=base["results"]["none"]["models"]:
        raise ValueError("Changed baseline")
    failures={m:{f["selected"] for f in loss["results"][m]["failures"] if f["shown"]=="Nova"}
              for m in ("ridge","agreement")}
    prior=base["results"]["none"]["predictions"]
    selected=[i for i,r in enumerate(gallery) if r["label"] in ("Cosmo","Nova") or
              (prior[i]["ridge"] or [None])[0]=="Nova" or any(r["id"] in v for v in failures.values())]
    rows=[gallery[i] for i in selected]
    calls=[(prior[i]["ridge"] or [None])[0] for i in selected]
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    chroma=np.stack([color(raw) for _,raw in read_crops(store,rows,check)])
    coat=original[selected]
    trials={}
    for method,x in (("coat",coat),("color",chroma),("both",np.hstack([coat,chroma])/np.sqrt(2))):
        models,scores=crossday(rows,x,check,all_rows=gallery)
        stats=metrics(rows,scores,calls,failures)
        print(method,stats,flush=True)
        trials[method]=dict(models=models,scores=scores.tolist(),stats=stats)
    verify()
    report=dict(config=CONFIG,source=digest(base),loss=digest(loss),ids=[r["id"] for r in rows],
                calls=calls,trials=trials,seed=None,version=base["version"],
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    save(source.parent/("paired-coat-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(Path(sys.argv[1]),Path(sys.argv[2]),check)
