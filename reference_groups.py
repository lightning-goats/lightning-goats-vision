"""Estimate repeated-view support on screened training days without treating stills as tracks."""
import argparse
from collections import Counter
from datetime import datetime, UTC
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from backbone_probe import samples_for
from coat_probe import describe
from dashboard import ROOT, Store
from fit_guard import diagnostic
from marking_probe import decisions
from recognition import digest, NAMES
from regions import iou
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def group_views(rows, records):
    """Split on changed camera, day, gap, displacement or drift from the first box."""
    groups, previous = {}, {}
    for row,meta in sorted(zip(rows,records,strict=True),key=lambda x:(x[0]["captured_utc"],x[0]["id"])):
        if (row["split"]!="train" or row["session"]!=meta["session"] or
                row["captured_utc"]!=meta["captured_utc"]):
            raise ValueError("Mismatched training reference")
        if row["label"] not in NAMES:
            continue
        stamp = datetime.fromisoformat(row["captured_utc"])
        if stamp.utcoffset() is None:
            raise ValueError("Missing UTC offset")
        k = (row["label"],row["day"],meta.get("channel"),tuple(meta["frame_size"]))
        box = meta["box"]
        prior = previous.get(k)
        if (prior and meta.get("channel") is not None and 0 <= (stamp-prior[0]).total_seconds() <= 1800
                and min(iou(box,prior[1]),iou(box,prior[2])) >= .75):
            first, group = prior[2:]
        else:
            first, group = box, row["id"]
        groups[row["id"]] = group
        previous[k] = stamp,box,first,group
    return groups


def measure(rows, groups, calls, refs):
    index = {s["id"]:s for s in rows}
    evidence = []
    for call in calls:
        query = index[call["id"]]
        peers = [index[key] for key in refs[query["id"]]]
        if (call["actual"]!=query["label"] or
                any(p["day"]==query["day"] or p["label"]!=call["shown"] for p in peers)
                or len({p["session"] for p in peers})!=call["receipts"] or
                len({p["day"] for p in peers})!=call["days"]):
            raise ValueError("Invalid cross-day evidence")
        stamps = [datetime.fromisoformat(p["captured_utc"]) for p in peers]
        evidence.append(dict(call,groups=len({groups[p["id"]] for p in peers}),
                             span_s=(max(stamps)-min(stamps)).total_seconds(),references=refs[query["id"]]))
    def totals(selected):
        return {name:dict(correct=sum(s["actual"]==s["shown"]==name for s in selected),
                          wrong=sum(s["actual"]!=s["shown"]==name for s in selected)) for name in NAMES}
    policies = {"original":evidence,"two_days":[c for c in evidence if c["days"]>=2]}
    for n in (2,3):
        policies[f"groups_{n}"] = [c for c in evidence if c["groups"]>=n]
    return dict(group_counts={name:len({groups[s["id"]] for s in rows if s["label"]==name}) for name in NAMES},
                totals={key:totals(v) for key,v in policies.items()},calls=evidence)


def publish(store, folder):
    manifest,audit,report = [json.loads((folder/(f+".json")).read_text())
        for f in ("manifest","similarity","reference-groups")]
    rows = samples_for(manifest,audit)
    if report["version"]!=manifest["dataset_version"] or report["selection"]!=digest(rows):
        raise ValueError("Mismatched reference membership")
    index = {s["id"]:s for s in rows}
    calls = report["calls"]
    refs = {c["id"]:c["references"] for c in calls}
    replay = measure(rows,report["groups"],calls,refs)
    if replay["calls"]!=calls or replay["totals"]!=report["totals"]:
        raise ValueError("Reference evidence changed")
    def item(key):
        row = index[key]
        return dict(id=key,label=row["label"],captured=row["captured_utc"])
    cases = []
    for c in calls:
        if c["shown"]==c["actual"]:
            continue
        group_ids = {}
        examples = []
        for key in c["references"][:8]:
            group = report["groups"][key]
            examples.append(dict(item(key),group=group_ids.setdefault(group,len(group_ids)+1)))
        cases.append(dict(query=item(c["id"]),shown=c["shown"],groups=c["groups"],
                          receipts=c["receipts"],examples=examples))
        if len(cases)==5:
            break
    key = "support-"+digest(report)[:20]
    record = dict(id=key,title="Repeated reference views · "+report["version"][:8],
                  timestamp=report["timestamp"],revision=report["revision"],status="Private training review",
                  recipe="Run reference_groups.py on the screened export. Review up to five errors and eight examples each.",
                  input=f"{len(rows)} training crops. Same-day references excluded from each query.",
                  result=f"{len(calls)} claims, {sum(c['actual']!=c['shown'] for c in calls)} incorrect.",
                  decision="Grouped crops can show a repeated pose. They cannot confirm a continuous encounter.",
                  next="Compare the query to its supporting views in similarity order.",reference_cases=cases)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record,allow_nan=False)))
    return key


def run(store,folder,check):
    manifest,audit,coat,visibility,marking = [json.loads((folder/(f+".json")).read_text())
        for f in ("manifest","similarity","coat-probe","visibility","marking-probe")]
    rows = samples_for(manifest,audit)
    version = manifest["dataset_version"]
    if any(r["version"]!=version for r in (coat,visibility,marking)):
        raise ValueError("Changed training reports")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if snapshot(store,days,"America/Denver")!=manifest:
            raise ValueError("Reviews changed")
    verify()
    with store.connect() as db:
        records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                   for s in rows]
    if digest(records)!=visibility["provenance"]:
        raise ValueError("Provenance changed")
    groups = group_views(rows,records)
    vectors,refs = [],{}
    for i,row in enumerate(rows):
        if i%16==0:
            check()
        raw = store.crops.image(row["id"])
        if not raw or sha256(raw).hexdigest()!=row["id"]:
            raise ValueError("Training crop changed")
        vectors.append(describe(raw)["combined"])
    if sha256(b"".join(x.tobytes() for x in vectors)).hexdigest()!=coat["scores"]["combined"]["feature_sha256"]:
        raise ValueError("Gallery changed")
    calls = decisions(rows,vectors,flags(records),[0]*len(rows),check,references=refs)
    if calls!=[dict(c,detail=0) for c in marking["calls"]]:
        raise ValueError("Training decisions changed")
    report = measure(rows,groups,marking["calls"],refs)
    verify()
    report.update(version=version,selection=digest(rows),groups=groups,
                  support=Counter(s["label"] for s in rows),timestamp=datetime.now(UTC).isoformat(),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    save(folder/"reference-groups.json",report)
    print(publish(store,folder))
    print(report["group_counts"])
    for key,counts in report["totals"].items():
        print(key,sum(r["correct"] for r in counts.values()),sum(r["wrong"] for r in counts.values()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check)
