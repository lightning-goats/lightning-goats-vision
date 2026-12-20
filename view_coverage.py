"""Publish private validation view groups without changing identity scoring."""
import argparse
from collections import defaultdict
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess

from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from proposal_identity import measure, receipts
from recognition import NAMES, digest
from recurring_views import CONFIG, unchanged
from reviewed_dataset import snapshot


def coverage(rows, decisions, pairs):
    """One vote per connected set of similar reviewed targets of the same identity."""
    groups = defaultdict(list)
    for i,(r,shown) in enumerate(zip(rows,decisions,strict=True)):
        if r["split"] != "validation" or (shown is not None and shown not in NAMES):
            raise ValueError("Expected validation decisions")
        groups[r["canonical"]].append(i)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated proposal")
    parent = {key:key for key in groups}
    def root(key):
        while key != parent[key]:
            key = parent[key]
        return key
    for a,b in pairs:
        if not 0 <= a < b < len(rows):
            raise ValueError("Invalid pair")
        if rows[a]["label"] == rows[b]["label"]:
            parent[root(rows[a]["canonical"])] = root(rows[b]["canonical"])
    components = defaultdict(list)
    for key,indices in groups.items():
        targets = [i for i in indices if rows[i]["id"] == key]
        if len(targets)!=1 or len({rows[i]["label"] for i in indices})!=1:
            raise ValueError("Inconsistent target")
        r = rows[targets[0]]
        if r["label"] not in NAMES:
            continue
        calls = [decisions[i] for i in indices if decisions[i]]
        components[root(key)].append(dict(id=key,label=r["label"],calls=calls,
                                         captured=r["provenance"]["captured_utc"]))
    cases = []
    for items in components.values():
        items.sort(key=lambda x:x["captured"])
        name = items[0]["label"]
        cases.append(dict(name=name,items=items,hits=sum(name in x["calls"] for x in items)))
    cases.sort(key=lambda c:(-len(c["items"]), c["name"], c["items"][0]["captured"]))
    return dict(groups=len(cases),any_hit=sum(c["hits"]>0 for c in cases),
                all_hit=sum(c["hits"]==len(c["items"]) for c in cases),cases=cases)


def publish(store,folder,check):
    check()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest = load("manifest")
    gallery, queries = partition(manifest,load("similarity"))
    prior = load("proposal-identity")
    scan, score = [load("recurring-validation-"+k) for k in ("scan","score")]
    for stage,report in (("scan",scan),("score",score)):
        if report.pop("checksum") != digest(report) or report["stage"] != stage:
            raise ValueError("Changed report")
    meta = scan["metadata"]
    if (meta != score["metadata"] or meta["config"] != CONFIG or score["scan"] != digest(scan)
            or meta["version"] != manifest["dataset_version"] or meta["prior"] != digest(prior)):
        raise ValueError("Unmatched replay reports")
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    if not unchanged(manifest,snapshot(store,days,"America/Denver")):
        raise ValueError("Changed reviews")
    rows,reports = receipts(store,queries)
    decisions = score["baseline"]["decisions"]
    if digest([gallery,rows,reports]) != prior["selection"] or measure(rows,decisions)!=prior["guarded"]:
        raise ValueError("Different validation decisions")
    view = coverage(rows,decisions,scan["related"])
    repeats = {c["name"] for c in view["cases"] if len(c["items"])>1}
    result = prior["guarded"]
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip()
    key = "view-coverage-"+digest([revision,score,view])[:18]
    record = dict(id=key,revision=revision,timestamp=datetime.now(UTC).isoformat(),
        title="Which validation views repeat?",status="Private validation audit",
        input=f'{len(rows)} proposals, {len(reports)} receipts. Dataset {meta["version"][:8]}.',
        recipe="Run view_coverage.py on both recurring validation reports. Connect matching views of the same reviewed goat.",
        result=f'{result["correct"]}/{result["targets"]} named correctly, {result["wrong"]} wrong claims. '
               f'{view["any_hit"]}/{view["groups"]} groups had a correct name at least once. '
               f'{view["all_hit"]} had a correct name on every target.',
        decision="Count repeated views separately from distinct groups. Similarity cannot establish a continuous track.",
        next="Collect different poses and locations before estimating generalization.",
        view_cases=[c for c in view["cases"] if c["name"] in repeats])
    check()
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,record["result"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        publish(Store(ROOT/config["database"],config),args.folder,check)
