"""Cross-day recognition when names are absent or a reviewed crop is withheld."""
from collections import Counter,defaultdict
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import time

from arrival_identity import METHODS
from coat_ridge import CONFIG,folds
from dashboard import ROOT,Store
from day_curve import training_inputs
from fit_guard import diagnostic
from proposal_identity import filter_claims
from recognition import digest,NAMES
from reviewed_dataset import save
from scene_audit import reviewed_links
from snapshot_archive import training_scene
from visibility_audit import flags


def complete(db,rows):
    """Require operator geometry, one distinct reviewed name per box and screened membership."""
    ids={r["id"]:r for r in rows if r["split"]=="train"}
    result={}
    for session,raw in db.execute("""SELECT r.session,r.record FROM scene_reviews r
            JOIN dataset_roles d ON d.kind='session' AND d.identifier=r.session AND d.split='train'
            WHERE revision=(SELECT MAX(revision) FROM scene_reviews WHERE session=r.session)"""):
        record=json.loads(raw)
        if (record.get("kind")!="operator scene review" or record["state"]!="complete"
                or not training_scene(db,dict(session=session,received=record["received"]),record)):
            continue
        links=reviewed_links(db,record,13)
        if not links or len(links)!=len(record["targets"]) or len({n for n,_,_ in links.values()})!=len(links):
            continue
        if any(k not in ids or ids[k]["label"]!=n or ids[k]["session"]!=session
               or ids[k]["captured_utc"]!=record["received"] for n,k,_ in links.values()):
            continue
        result[session]=dict(keys=sorted(k for _,k,_ in links.values()),source=digest(record),
                             assisted=record.get("assisted",False))
    return result


def show(group,method,strict=False):
    geometry=flags([r["meta"] for r in group])
    raw=[r["calls"][method] for r in group]
    visible=[n if not m & {"shape","covered"} else None for n,m in zip(raw,geometry,strict=True)]
    result=filter_claims([r["meta"]["box"] for r in group],visible)
    if strict:
        counts=Counter(raw)
        result=[n if n and counts[n]==1 else None for n in result]
    return result


def evaluate(groups,scenes,method,strict=False):
    stats=Counter()
    absent=defaultdict(Counter)
    natural=[]
    failures=[]
    for group in groups:
        if not group or any(r["split"]!="train" for r in group):
            raise ValueError("Training groups required")
        if len({(r["session"],r["captured_utc"]) for r in group})!=1:
            raise ValueError("Mixed receipts")
        names=[r["label"] for r in group if r["label"] in NAMES]
        if len(set(names))!=len(names):
            raise ValueError("Repeated reviewed identity")
        before=show(group,method,strict)
        stats.update(groups=1,targets=len(names),correct=sum(n==r["label"] for r,n in zip(group,before) if n),
                     wrong=sum(n!=r["label"] for r,n in zip(group,before) if n))
        scene=scenes.get(group[0]["session"])
        if scene and sorted(r["id"] for r in group)==scene["keys"]:
            missing=[n for n in NAMES if n not in names]
            natural.append(dict(missing=missing,assisted=scene["assisted"],
                                items=[dict(id=r["id"],actual=r["label"],shown=n) for r,n in zip(group,before)]))
            for n in missing:
                absent[n].update(absent=1,claimed=int(n in before))
        if len(group)<2:
            continue
        for j,r in enumerate(group):
            n=r["label"]
            if n not in NAMES:
                continue
            rest=group[:j]+group[j+1:]
            after=show(rest,method,strict)
            absent[n].update(removed=1,transferred=int(n in after))
            if n in after:
                i=after.index(n)
                previous=(before[:j]+before[j+1:])[i]
                failures.append(dict(excluded=r["id"],shown=n,selected=rest[i]["id"],
                                     actual=rest[i]["label"],before=previous,methods=[method]))
                stats["already_wrong" if previous==n else "new_wrong"]+=1
    return dict(stats=stats,by_name=dict(absent),natural=natural,failures=failures)


def inputs(path,check):
    base,rows,matrix,marks,records,verify=training_inputs(path,check)
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    with store.connect() as db:
        db.execute("BEGIN")
        scenes=complete(db,rows)
    raw=folds(rows,matrix,[set() for _ in rows],check)
    prior=base["results"]["none"]
    if raw["models"]!=prior["models"]:
        raise ValueError("Changed fold models")
    groups=defaultdict(list)
    for row,p,q,m,meta in zip(rows,raw["predictions"],prior["predictions"],marks,records,strict=True):
        if any(digest(None if m & {"shape","covered"} else p[k])!=digest(q[k]) for k in METHODS):
            raise ValueError("Changed archived decisions")
        if meta.get("channel")!=13 or meta.get("origin") not in ("instar-manual","instar-snapshot"):
            continue
        calls={k:p[k][0] if p[k] else None for k in METHODS}
        groups[row["session"],row["captured_utc"]].append(row|dict(meta=meta,calls=calls))
    return base,rows,store,scenes,groups,raw,verify


def run(path,check):
    start=time.monotonic()
    base,rows,store,scenes,groups,raw,verify=inputs(path,check)
    results={}
    for method in METHODS:
        for strict in (False,True):
            check()
            key=method+("_strict" if strict else "")
            result=evaluate(groups.values(),scenes,method,strict)
            results[key]=result
            print(key,dict(result["stats"]),len(result["natural"]),len(result["failures"]),flush=True)
    verify()
    with store.connect() as db:
        db.execute("BEGIN")
        if complete(db,rows)!=scenes:
            raise ValueError("Changed scene links")
    report=dict(source=digest(base),scenes=digest(scenes),version=base["version"],config=CONFIG,
                seed=None,models=raw["models"],results=results,
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    key=digest(report)
    save(path.parent/("absent-scene-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(Path(sys.argv[1]),check)
