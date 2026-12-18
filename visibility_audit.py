"""Replay query suppression using only training crop geometry. No camera or rendering."""

import argparse
from collections import defaultdict
from datetime import datetime, UTC
import json
from pathlib import Path
import subprocess

from coat_probe import probe
from dashboard import ROOT, Store
from fit_guard import FitGuard
from host_pressure import obs_running
from recognition import NAMES, digest, split_membership
from reviewed_dataset import save, snapshot
from tracking import covers, overlapping
from vision_control import OverlayGate


def flags(records):
    groups = defaultdict(list)
    for i, r in enumerate(records):
        w, h = r["frame_size"]
        x, y, right, bottom = r["box"]
        a, b, c, d = r["crop_box"]
        if not (0 <= a <= x < right <= c <= w and 0 <= b <= y < bottom <= d <= h):
            raise ValueError("Bad crop geometry")
        key = (r["session"], r["captured_utc"], w, h, r.get("channel"))
        groups[key].append(i)
    result = [set() for _ in records]
    for indices in groups.values():
        boxes = [records[i]["box"] for i in indices]
        neighbors = overlapping(boxes)
        for j, i in enumerate(indices):
            r = records[i]
            w, h = r["frame_size"]
            x, y, right, bottom = r["box"]
            a, b, c, d = r["crop_box"]
            if max(c-a, d-b) > 3*min(c-a, d-b):
                result[i].add("shape")
            if min(x, y, w-right, h-bottom) <= 1:
                result[i].add("edge")
            if j in neighbors:
                result[i].add("tracker")
            if any(j != k and covers(other, boxes[j], .10) for k,other in enumerate(boxes)):
                result[i].add("covered")
            if "partial" in r.get("conditions", []):
                result[i].add("tag_partial")
    return result


RULES = {
    "shape": {"shape"}, "edge": {"edge"}, "tracker": {"tracker"},
    "covered": {"covered"}, "shape_tracker": {"shape","tracker"},
    "shape_covered": {"shape","covered"}, "all_geometry": {"shape","edge","covered"},
    "annotation_only": {"tag_partial"},
}


def summarize(labels, shown, marks):
    results = {}
    for name, rule in RULES.items():
        blocked = [i for i,m in enumerate(marks) if m & rule]
        lost = [i for i in blocked if shown[i] == labels[i]]
        avoided = [i for i in blocked if shown[i] not in (labels[i],"Abstain")]
        results[name] = dict(blocked=len(blocked), lost=len(lost), avoided=len(avoided),
                             lost_by_name={n:sum(labels[i]==n for i in lost) for n in NAMES},
                             avoided_by_name={n:sum(shown[i]==n for i in avoided) for n in NAMES})
    return results


def replay(store, manifest, audit, report, check):
    if manifest["dataset_version"] != report["version"]:
        raise ValueError("Export changed")
    rows = [s for s in split_membership(manifest)["train"] if s["id"] not in audit["repeated_training"]]
    records = []
    with store.connect() as db:
        for s in rows:
            row = db.execute("SELECT provenance FROM crops WHERE id=?", (s["id"],)).fetchone()
            meta = json.loads(row[0])
            if any(meta[k]!=s[k] for k in ("session","captured_utc","track")):
                raise ValueError("Receipt changed")
            records.append(meta)
    marks = flags(records)
    claims = {}
    current = probe(store,manifest,audit,check,claims=claims)
    for key in ("feature_sha256","reviews","trials","agreement"):
        if current["scores"]["combined"][key]!=report["scores"]["combined"][key]:
            raise ValueError("Retrieval changed")
    labels = [s["label"] for s in rows]
    return dict(version=report["version"], provenance=digest(records), samples=len(rows),
                annotated=sum("conditions" in r for r in records),
                methods={k:summarize(labels,v,marks) for k,v in claims.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    gate = OverlayGate()
    guard = FitGuard() if args.guarded else None

    def check():
        if not gate.allows_output():
            raise SystemExit("Vision disabled")
        reason = guard.reason() if guard else ("OBS open" if obs_running() else None)
        if reason:
            raise SystemExit(reason)

    check()
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"],config)
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    manifest, audit, report = [json.loads((args.folder/name).read_text()) for name in
                               ("manifest.json","similarity.json","coat-probe.json")]
    def verify():
        check()
        if snapshot(store,days,"America/Denver") != manifest:
            raise ValueError("Reviews changed")
    verify()
    result = replay(store,manifest,audit,report,check)
    verify()
    result.update(timestamp=datetime.now(UTC).isoformat(),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    save(args.folder/"visibility.json",result)
    for method,rows in result["methods"].items():
        print(method, {k:(r["blocked"],r["lost"],r["avoided"]) for k,r in rows.items()})


if __name__=="__main__":
    main()
