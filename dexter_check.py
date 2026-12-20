"""Test a fixed brighter-pass veto on Dexter claims, without changing any model."""
from collections import defaultdict
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import time

from coat_ridge import CONFIG, predict
from coat_validation import partition
from dashboard import ROOT,Store
from exposure_replay import GAINS, evaluate, features
from exposure_review import checked
from fit_guard import diagnostic
from proposal_identity import receipts, measure, filter_claims
from recognition import digest
from recurring_views import unchanged
from replay_inputs import cached_matrix,read_crops
from reviewed_dataset import save,snapshot
from visibility_audit import flags


def veto(original,bright):
    return [None if a=="Dexter" and b!=a else a for a,b in zip(original,bright,strict=True)]


def compare(rows,original,bright):
    choices=veto(original,bright)
    return dict(original=measure(rows,original),filtered=measure(rows,choices),
                dexter=[dict(id=r["id"],actual=r["label"],bright=b,kept=c is not None)
                        for r,a,b,c in zip(rows,original,bright,choices,strict=True) if a=="Dexter"])


def omitted(store,gallery,matrix,base,check):
    with store.connect() as db:
        meta=[json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
              for s in gallery]
    if digest(meta)!=base["geometry"] or base["omitted"]!="Rowan":
        raise ValueError("Expected the archived omitted Rowan geometry")
    prior=base["results"]["none"]
    # Only an original Dexter prediction can change. Reproduce all such folds.
    indices=[i for i,p in enumerate(prior["predictions"]) if p["ridge"] and p["ridge"][0]=="Dexter"]
    variants=[features(raw,matrix[i]) for i,(_,raw) in zip(indices,
              read_crops(store,[gallery[i] for i in indices],check),strict=True)]
    outputs=evaluate(gallery,matrix,flags(meta),prior,indices,variants,check,omitted="Rowan")
    updates=dict(zip(indices,outputs,strict=True))
    rows=[s|dict(canonical=s["id"]) for s in gallery]
    result={}
    for method in ("ridge","daily"):
        original=[p[method][0] if p[method] else None for p in prior["predictions"]]
        bright=[updates[i][method][2] if i in updates else p for i,p in enumerate(original)]
        result[method]=compare(rows,original,bright)
    return dict(models=prior["models"],scores=result)


def validation(store,gallery,matrix,queries,check):
    import numpy as np
    from coat_probe import pixels,coat_features
    rows,_=receipts(store,queries)
    vectors=[]
    for _,raw in read_crops(store,rows,check):
        rgb,_=pixels(raw)
        vectors.append([coat_features(np.clip(np.rint(rgb*g),0,255))["combined"] for g in GAINS[1:]])
    result={}
    model=None
    for scope in ("retained","guarded"):
        check()
        indices=[i for i,r in enumerate(rows) if scope=="guarded" or r["id"]==r["canonical"]]
        selected=[rows[i] for i in indices]
        geometry=flags([r["provenance"] for r in selected])
        key,preds=predict(gallery,matrix,np.stack([v for i in indices for v in vectors[i]]),
                          [m for m in geometry for _ in range(2)])
        if model is not None and key!=model:
            raise ValueError("Fit changed")
        model=key
        groups=defaultdict(list)
        for i,r in enumerate(selected):
            groups[r["session"]].append(i)
        for method in ("ridge","daily"):
            def decisions(parity):
                names=[p[method][0] if p[method] else None for p in preds[parity::2]]
                if scope=="guarded":
                    for group in groups.values():
                        kept=filter_claims([selected[i]["provenance"]["box"] for i in group],
                                           [names[i] for i in group])
                        for i,n in zip(group,kept,strict=True):
                            names[i]=n
                return names
            result[scope+"-"+method]=compare(selected,decisions(0),decisions(1))
    return dict(models={"validation":model},scores=result,queries=digest(rows))


def run(path,check):
    start=time.monotonic()
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    folder=path.parent
    manifest,screen=[json.loads((folder/n).read_text()) for n in ("manifest.json","similarity.json")]
    gallery,queries=partition(manifest,screen)
    base=checked(path)
    if (base["selection"]!=digest(gallery) or base["config"]!=CONFIG or
            base["version"]!=manifest["dataset_version"] or base["omitted"] not in ("Rowan",None)):
        raise ValueError("Mismatched coat report")
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed training or validation data")
    verify()
    matrix=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),base["feature_sha256"])
    result=(omitted(store,gallery,matrix,base,check) if base["omitted"]
            else validation(store,gallery,matrix,queries,check))
    verify()
    result.update(source=digest(base),version=base["version"],gain=GAINS[2],seed=None,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(result)
    save(folder/("dexter-check-"+key[:16]+".json"),result|dict(checksum=key))
    print(key[:16],result["elapsed_s"])
    for name,data in result["scores"].items():
        print(name,[(r["correct"],r["wrong"],r["goats"]["Dexter"]["correct"],r["goats"]["Dexter"]["named"])
                   for r in [data["original"],data["filtered"]]])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(Path(sys.argv[1]),check)
