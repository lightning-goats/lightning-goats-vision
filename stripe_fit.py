"""Cross-day training diagnostic with one simulated illumination per reference."""
from datetime import UTC,datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from balanced_coat import summary
from coat_probe import pixels,coat_features
from coat_ridge import CONFIG
from dashboard import ROOT,Store
from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from recognition import NAMES,digest
from replay_inputs import read_crops
from reviewed_dataset import save

RECIPE=dict(period=12,slope=.5,minimum=.55,maximum=1.,reference_weight=.5)


def illumination(key):
    """Deterministic phase and slope from crop content, independent of label."""
    import numpy as np
    y,x=np.indices((48,48))
    slope=RECIPE["slope"]*(1 if int(key[0],16)%2 else -1)
    phase=int(key[1:5],16)/65536
    wave=np.cos(2*np.pi*((x+slope*y)/RECIPE["period"]+phase))
    return (RECIPE["minimum"]+(RECIPE["maximum"]-RECIPE["minimum"])*(1+wave)/2)[:,:,None]


def fold(rows,original,extra,queries,marks):
    """Average kernel features per source, with the original median bandwidth."""
    import numpy as np
    if (original.shape!=extra.shape or len(rows)!=len(original) or len(queries)!=len(marks)
            or any(r["split"]!="train" for r in rows)):
        raise ValueError("Invalid training inputs")
    def distance(a,b):
        return np.maximum(0,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)
    classes=[n for n in NAMES if any(r["label"]==n for r in rows)]
    if len(classes)<2:
        raise ValueError("Insufficient classes")
    dist=distance(original,original)
    scale=float(np.median(dist[np.triu_indices(len(rows),1)]))
    if not scale>0:
        raise ValueError("Invalid bandwidth")
    def kernel(a,b):
        return np.exp(-distance(a,b)/scale)
    w=RECIPE["reference_weight"]
    paired=kernel(original,extra)
    gram=(w*w*np.exp(-dist/scale)+(1-w)**2*kernel(extra,extra)+w*(1-w)*(paired+paired.T))
    gram.flat[::len(rows)+1]+=CONFIG["ridge"]
    targets=np.array([[float(r["label"]==n) for n in classes] for r in rows])
    weights=np.linalg.solve(gram,targets)
    scores=(w*kernel(queries,original)+(1-w)*kernel(queries,extra))@weights
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    model=digest(dict(classes=classes,training=[r["id"] for r in rows],weights=weights.tolist(),
                      features=sha256(original.tobytes()+extra.tobytes()).hexdigest(),
                      scale=scale,config=CONFIG,recipe=RECIPE))
    result=[]
    for values,blocked in zip(scores,marks,strict=True):
        i,j=np.argsort(-values,kind="stable")[:2]
        lead=float(values[i]-values[j])
        accepted=(not blocked.intersection({"shape","covered"}) and
                  values[i]>=CONFIG["minimum"] and lead>CONFIG["margin"])
        result.append(dict(ridge=[classes[i],float(values[i]),lead] if accepted else None))
    return model,result


def replay(rows,matrix,extra,marks,check):
    if len(rows)>320 or any(r["split"]!="train" for r in rows):
        raise ValueError("Training only")
    models={}
    preds=[None]*len(rows)
    for day in sorted({r["day"] for r in rows}):
        check()
        test=[i for i,r in enumerate(rows) if r["day"]==day]
        related={(k,rows[i][k]) for i in test for k in ("session","related_group")}
        fit=[i for i,r in enumerate(rows) if r["day"]!=day and
             all((k,r[k]) not in related for k in ("session","related_group"))]
        models[day],calls=fold([rows[i] for i in fit],matrix[fit],extra[fit],matrix[test],
                               [marks[i] for i in test])
        for i,c in zip(test,calls,strict=True):
            preds[i]=c
    return dict(models=models,predictions=preds,summary=summary(rows,preds,"ridge"))


def run(path,tag_path,check):
    import numpy as np
    start=time.monotonic()
    base,rows,matrix,marks,_,verify=training_inputs(path,check)
    tags=checked(tag_path)
    if tags["source"]!="assistant" or not tags["views"]:
        raise ValueError("Expected provisional training tags")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    uniform,striped=[],[]
    for row,raw in read_crops(store,rows,check):
        rgb,_=pixels(raw)
        mask=illumination(row["id"])
        uniform.append(coat_features(rgb*mask.mean())["combined"])
        striped.append(coat_features(rgb*mask)["combined"])
    trials={}
    for method,x in (("original",matrix),("uniform",np.stack(uniform)),("striped",np.stack(striped))):
        t=replay(rows,matrix,x,marks,check)
        if method=="original":
            for p,q in zip(t["predictions"],base["results"]["none"]["predictions"],strict=True):
                a,b=p["ridge"],q["ridge"]
                if bool(a)!=bool(b) or a and (a[0]!=b[0] or abs(a[2]-b[2])>1e-8):
                    raise ValueError("Baseline mismatch")
        totals=t["summary"]
        print(method,*(sum(r[k] for r in totals.values()) for k in ("correct","wrong")),flush=True)
        trials[method]=t
    verify()
    cases=[]
    for i,row in enumerate(rows):
        tag=tags["views"].get(row["id"])
        calls={k:(v["predictions"][i]["ridge"] or [None])[0] for k,v in trials.items()}
        cases.append(dict(id=row["id"],actual=row["label"],tag=tag,calls=calls))
    record=dict(version=base["version"],source=digest(base),tags=digest(tags),config=CONFIG,
                recipe=RECIPE,seed=None,trials=trials,cases=cases,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(record)
    save(path.parent/("stripe-fit-"+key[:16]+".json"),record|dict(checksum=key))
    print(key[:16],record["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
