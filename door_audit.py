"""Check manually outlined bright margins on a reviewed training crop."""
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import time

from coat_probe import pixels,coat_features
from coat_ridge import predict
from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from fit_guard import diagnostic
from masked_panel import panel
from recognition import digest
from replay_inputs import cached_matrix,read_crops
from reviewed_dataset import save,snapshot
from sequence_identity import frozen_replay
from visibility_audit import flags


def variants(rgb,left,right):
    import numpy as np
    if rgb.shape!=(48,48,3):
        raise ValueError("Expected review descriptor grid")
    y,x=np.indices((48,48))
    def bound(points):
        if (points[0][0]!=0 or points[-1][0]!=47 or
                any(not 0<=v<=48 for _,v in points) or
                any(a[0]>=b[0] for a,b in zip(points,points[1:]))):
            raise ValueError("Invalid scanline bounds")
        return np.interp(y,*zip(*points))
    l,r=bound(left),bound(right)
    if (l>=r).any():
        raise ValueError("Crossed bounds")
    zones={"original":np.ones_like(x,dtype=bool),"left_removed":x>=l,"right_removed":x<r,
           "both_removed":(x>=l)&(x<r)}
    vectors={}
    for name,mask in zones.items():
        features=coat_features(rgb,mask=mask)
        vectors[name]=features["combined"]
        if name=="both_removed":
            base=coat_features(rgb)["combined"]
            vectors["color_only"]=np.concatenate((vectors[name][:144],base[144:]))
            vectors["texture_only"]=np.concatenate((base[:144],vectors[name][144:]))
    return vectors,{k:int((~v).sum()) for k,v in zones.items()}


def run(store,path,bounds,check):
    import numpy as np
    start=time.monotonic()
    prior=checked(path)
    folder=path.parent
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest=load("manifest")
    def verify():
        check()
        current=snapshot(store,json.loads((store.path.parent/"recording-days.json").read_text()),"America/Denver")
        if not frozen_replay(manifest,current):
            raise ValueError("Reference gallery changed")
        panel(prior,current)
    verify()
    gallery,_=partition(manifest,load("similarity"))
    i,= [j for j,q in enumerate(prior["queries"]) if q["id"]==bounds["id"]]
    query=prior["queries"][i]
    if query["split"]!="train" or any(r["day"]>=query["day"] for r in gallery):
        raise ValueError("Expected later training day")
    (_,raw),=read_crops(store,[query],check)
    rgb,_=pixels(raw)
    vectors,removed=variants(rgb,bounds["left"],bounds["right"])
    from bright_edges import transform,RULE
    vectors["automatic"],removed["automatic"]=transform(rgb,vectors["original"])
    with store.connect() as db:
        row=db.execute("SELECT provenance FROM crops WHERE id=?",(query["id"],)).fetchone()
    marks=flags([json.loads(row[0])])*len(vectors)
    train=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                        load("coat-probe")["scores"]["combined"]["feature_sha256"])
    model,pred=predict(gallery,train,np.stack(list(vectors.values())),marks)
    results=dict(zip(vectors,pred,strict=True))
    base=prior["results"]["base"]
    if model!=base["model"] or any((pred[0][k][0] if pred[0][k] else "Abstain")!=v[i]
                                   for k,v in base["calls"].items()):
        raise ValueError("Different baseline")
    verify()
    report=dict(source=digest(prior),automatic=RULE,bounds=bounds,model=model,results=results,removed=removed,
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=time.monotonic()-start,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    key=digest(report)
    save(folder/("door-audit-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],removed)
    for k,v in results.items():
        print(k,[(a,v[a][0],round(v[a][2],4)) for a in ("ridge","daily","agreement") if v[a]])


if __name__=="__main__":
    import sys
    config=json.loads((ROOT/"config.json").read_text())
    with diagnostic(True) as check:
        run(Store(ROOT/config["database"],config),Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()),check)
