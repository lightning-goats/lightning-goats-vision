"""Sensitivity of fixed training-day coat decisions to query-only brightness changes."""
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time

from coat_probe import coat_features, pixels
from coat_ridge import predict, CONFIG
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest
from recurring_views import unchanged
from replay_inputs import cached_matrix, read_crops
from reviewed_dataset import snapshot,save
from visibility_audit import flags

GAINS = (.85,1.,1.15)


def features(raw,reference):
    import numpy as np
    rgb,_=pixels(raw)
    values=[coat_features(np.clip(np.rint(rgb*g),0,255))["combined"] for g in GAINS]
    if not np.array_equal(reference,values[1]):
        raise ValueError("Training descriptor mismatch")
    return values


def evaluate(gallery,matrix,marks,baseline,indices,variants,check,*,omitted=None):
    import numpy as np
    if (any(s["split"]!="train" for s in gallery) or len(variants)!=len(indices)
            or len(set(indices))!=len(indices) or any(len(v)!=len(GAINS) for v in variants)):
        raise ValueError("Expected matched training queries")
    output={}
    for day in sorted({s["day"] for s in gallery}):
        check()
        test=[s for s in gallery if s["day"]==day]
        related={(k,s[k]) for s in test for k in ("session","related_group")}
        fit=[i for i,s in enumerate(gallery) if s["day"]!=day and s["label"]!=omitted and all(
            (k,s[k]) not in related for k in ("session","related_group"))]
        group=[j for j,i in enumerate(indices) if gallery[i]["day"]==day]
        if not group:
            continue
        queries=np.stack([v for j in group for v in variants[j]])
        key,guesses=predict([gallery[i] for i in fit],matrix[fit],queries,
                            [marks[indices[j]] for j in group for _ in GAINS])
        if key!=baseline["models"][day]:
            raise ValueError("Different training fold")
        for q,j in enumerate(group):
            i=indices[j]
            predictions=guesses[3*q:3*q+3]
            for m in ("ridge","daily"):
                def name(row):
                    return row[m][0] if row[m] else None
                if name(predictions[1])!=name(baseline["predictions"][i]):
                    raise ValueError("Different baseline prediction")
                output.setdefault(i,dict(id=gallery[i]["id"]))[m]=[name(p) for p in predictions]
    return [output[i] for i in indices]


def run(path,batch,check):
    start=time.monotonic()
    folder=path.parent
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    manifest,screen=[json.loads((folder/name).read_text()) for name in ("manifest.json","similarity.json")]
    gallery,_=partition(manifest,screen)
    base=json.loads(path.read_text())
    if (base.pop("checksum")!=digest(base) or base["omitted"] is not None
            or base["selection"]!=digest(gallery) or base["config"]!=CONFIG
            or base["version"]!=manifest["dataset_version"]):
        raise ValueError("Need screened all-goat training report")
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed training reviews")
    verify()
    with store.connect() as db:
        records=[json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                 for s in gallery]
    if digest(records)!=base["geometry"]:
        raise ValueError("Changed geometry")
    matrix=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),base["feature_sha256"])
    indices=list(range(batch,len(gallery),3))
    variants=[features(raw,matrix[i]) for i,(_,raw) in zip(indices,read_crops(store,gallery[batch::3],check),strict=True)]
    rows=evaluate(gallery,matrix,flags(records),base["results"]["none"],indices,variants,check)
    verify()
    report=dict(rows=rows,batch=batch,source=digest(base),gains=GAINS,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    save(folder/f"exposure-{batch}.json",report|dict(checksum=digest(report)))
    print(batch,len(rows),report["elapsed_s"],digest(report)[:12])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("batch",type=int,choices=range(3))
    args=parser.parse_args()
    with diagnostic(True) as check:
        run(args.report,args.batch,check)
