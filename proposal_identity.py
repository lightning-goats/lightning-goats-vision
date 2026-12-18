"""Replay every saved detector proposal on one frozen validation date, before tracking."""
import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from coat_probe import describe
from coat_validation import decide, partition
from crop_queue import assignments, recording_role
from crop_similarity import SimilarityAudit
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest
from regions import padded_box
from reviewed_dataset import features, save, snapshot
from tracking import Tracker, Detection
from visibility_audit import flags

DAY = "2026-12-17"


def receipts(store,queries):
    """Fail closed on missing decisions. Never assign an unreviewed proposal a negative label."""
    from detection import MEGADETECTOR
    wanted = {s["id"]:s for s in queries}
    if not wanted or any(s["split"]!="validation" or s["day"]!=DAY for s in queries):
        raise ValueError("Expected the frozen validation day")
    with store.connect() as db:
        db.execute("BEGIN")
        roles = assignments(db)
        if roles.get(("day",DAY))!="validation":
            raise ValueError("Day no longer reserved for validation")
        reports = {}
        for key,raw in db.execute("""SELECT checksum,report FROM snapshot_runs JOIN dataset_roles
                ON identifier=checksum WHERE kind='session' AND split='validation' ORDER BY checksum"""):
            report = json.loads(raw)
            day = datetime.fromisoformat(report["received"]).astimezone(ZoneInfo("America/Denver")).date()
            if day.isoformat()!=DAY:
                continue
            if (report["detector"]!=MEGADETECTOR or report["channel"]!=13 or report["backend"]!="cuda"
                    or report["threshold"]!=.4 or len(report["detections"])!=report["proposals"]):
                raise ValueError("Inconsistent archived detection")
            reports[key] = report
        by_box = {}
        for item in store.crops.export_samples(db):
            meta = item["provenance"]
            key = meta["session"]
            if key not in reports or meta.get("origin")!="instar-snapshot" or meta.get("proposal"):
                continue
            if (recording_role(item,roles)!=("validation",DAY) or
                    meta["captured_utc"]!=reports[key]["received"] or meta["channel"]!=13
                    or meta["backend"]!="cuda" or meta["detector"]!=MEGADETECTOR
                    or meta["frame_size"]!=[1280,720] or
                    list(padded_box(meta["box"],meta["frame_size"],.08))!=meta["crop_box"]):
                raise ValueError("Mismatched source crop")
            canonical = item.get("duplicate_of",item["id"])
            target = wanted.get(canonical)
            if (not target or target["session"]!=key or target["label"]!=item["label"]
                    or (item["id"]==canonical and target["revision"]!=item["revision"])):
                raise ValueError("Missing or inconsistent reviewed target")
            index = key,tuple(meta["box"])
            if index in by_box:
                raise ValueError("Ambiguous proposal")
            by_box[index] = dict(id=item["id"],canonical=canonical,session=key,label=item["label"],
                                 revision=item["revision"],split="validation",provenance=meta)
    rows = []
    for key,report in reports.items():
        for entry in report["detections"]:
            row = by_box.pop((key,tuple(entry["box"])),None)
            if not row or row["provenance"]["score"]!=round(entry["score"],5):
                raise ValueError("Missing exact proposal review")
            rows.append(row)
    if by_box or {s["id"] for s in rows if s["id"]==s["canonical"]}!=set(wanted):
        raise ValueError("Incomplete validation replay")
    return rows,reports


def filter_claims(boxes, choices):
    """Apply first-frame tracking holds and suppress all conflicting claims symmetrically."""
    matches = Tracker().step("still",1,[Detection(tuple(b)) for b in boxes])
    clear = [None if m.obstructed else n for m,n in zip(matches,choices,strict=True)]
    counts = Counter(clear)
    return [n if n and counts[n]==1 else None for n in clear]


def measure(rows, choices):
    targets,claims,hits = {}, Counter(),Counter()
    errors = []
    simultaneous = Counter()
    for r,name in zip(rows,choices,strict=True):
        key = r["canonical"]
        actual = r["label"]
        if targets.setdefault(key,actual)!=actual:
            raise ValueError("Conflicting canonical identity")
        if name:
            simultaneous[r["session"],name]+=1
            claims[name]+=1
            if actual==name and not hits[key]:
                hits[key]+=1
            else:
                errors.append(dict(crop_id=r["id"],actual=actual,shown=name))
    return dict(targets=sum(n in NAMES for n in targets.values()),correct=sum(hits.values()),
                wrong=len(errors),failures=errors,duplicate_claims=sum(n-1 for n in simultaneous.values()),
                goats={n:dict(correct=sum(hits[k] for k,label in targets.items() if label==n),
                              named=claims[n],support=list(targets.values()).count(n)) for n in NAMES})


def run(store,folder,check):
    import numpy as np
    started = time.monotonic()
    manifest,audit,probe = [json.loads((folder/name).read_text()) for name in
                            ("manifest.json","similarity.json","coat-probe.json")]
    gallery,queries = partition(manifest,audit)
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if snapshot(store,days,"America/Denver")!=manifest or manifest["dataset_version"]!=probe["version"]:
            raise ValueError("Changed reviews")
        return receipts(store,queries)
    rows,reports = verify()
    if len(rows)+len(gallery)>256:
        raise ValueError("Replay exceeds budget")
    vectors = []
    screen = SimilarityAudit()
    for i,s in enumerate(gallery+rows):
        if i%12==0:
            check()
        raw = store.crops.image(s["id"])
        if not raw or sha256(raw).hexdigest()!=s["id"]:
            raise ValueError("Stored crop changed")
        screen.add(s,features(raw)[1],check)
        vectors.append(describe(raw)["combined"])
    if screen.counts["cross_split"]:
        raise ValueError("Possible cross-split duplicate")
    train = np.stack(vectors[:len(gallery)])
    if sha256(train.tobytes()).hexdigest()!=probe["scores"]["combined"]["feature_sha256"]:
        raise ValueError("Training features changed")
    scores = np.stack(vectors[len(gallery):]) @ train.T
    if not np.isfinite(scores).all():
        raise ValueError("Invalid features")
    def claims(indices):
        geometry = flags([rows[i]["provenance"] for i in indices])
        choices = [decide(gallery,scores[i],mark) for i,mark in zip(indices,geometry,strict=True)]
        return [c["name"] if c and c["days"]>=2 else None for c in choices]
    original = [i for i,row in enumerate(rows) if row["canonical"]==row["id"]]
    previous = claims(original)
    raw = claims(range(len(rows)))
    grouped = defaultdict(list)
    for i,r in enumerate(rows):
        grouped[r["session"]].append(i)
    held = [None]*len(rows)
    for indices in grouped.values():
        filtered = filter_claims([rows[i]["provenance"]["box"] for i in indices],[raw[i] for i in indices])
        for i,decision in zip(indices,filtered,strict=True):
            held[i]=decision
    if verify()!=(rows,reports):
        raise ValueError("Changed proposals")
    return dict(timestamp=datetime.now(UTC).isoformat(),version=manifest["dataset_version"],
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                elapsed_s=round(time.monotonic()-started,3),selection=digest([gallery,rows,reports]),
                evaluation_set=digest(sorted((s["id"],s["label"]) for s in queries)),
                receipts=len(reports),no_proposals=len(reports)-len(grouped),boxes=len(rows),
                retained=measure([rows[i] for i in original],previous),all_boxes=measure(rows,raw),
                guarded=measure(rows,held),changed=[dict(crop_id=r["id"],before=a,after=b)
                    for r,a,b in zip(rows,raw,held,strict=True) if a!=b])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        report = run(Store(ROOT/config["database"],config),args.folder,check)
        check()
        save(args.folder/"proposal-identity.json",report)
        for key in ("retained","all_boxes","guarded"):
            print(key,{k:report[key][k] for k in ("targets","correct","wrong","duplicate_claims")})
