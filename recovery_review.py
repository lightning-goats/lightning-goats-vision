"""Publish a paired, frame-level recovery comparison without images or names."""
from clip_timing import aligned
import json
from pathlib import Path

from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from worker_recovery import CUT,RESUME,evaluate


def comparison(reports):
    first=reports[0]
    groups=[]
    stamps=None
    for report in reports:
        if any(report[k]!=first[k] for k in ("model","source","rule")):
            raise ValueError("Changed model, recording or decision rule")
        for key,rows in report["frames"].items():
            ms=[r["ms"] for r in rows]
            if stamps is None:
                stamps=ms
            if (ms!=stamps or not RESUME+3<=len(ms)<=30 or any(
                    type(t) is not int or not aligned(i,t) for i,t in enumerate(ms))):
                raise ValueError("Mismatched replay times")
            # Recompute recovery so never-cleared cases are not reported as a zero delay.
            summary=evaluate(rows)
            mode=key.split("-")[-1]
            guard="Two grids" if report["strict"] else "Basic"
            if key.startswith("fresh-"):
                guard+=" + distinct crops"
            if key.startswith("luma-"):
                guard+=" + local luminance"
            if key.startswith("fixed-"):
                guard+=" + prior position"
            states=[]
            for i,r in enumerate(rows):
                fault=mode!="control" and CUT<=i<RESUME
                if r["names"]:
                    state="stale" if fault else "named"
                elif r["reason"]:
                    state="reset"
                elif r.get("repeated"):
                    state="repeated"
                else:
                    state="clear"
                states.append(state)
            groups.append(dict(mode=mode,guard=guard,states=states,
                stale=states.count("stale"),returned=summary["return_ms"] if mode!="control" else None))
    return dict(times=stamps,groups=groups,cut=CUT,resume=RESUME)


def publish(paths):
    reports=list(map(checked,paths))
    data=comparison(reports)
    key="worker-recovery-"+digest(data)[:18]
    report=dict(id=key,title="How long does a frozen goat keep its name?",
        revision=", ".join(dict.fromkeys(r["revision"][:8] for r in reports)),
        timestamp=max(r["timestamp"] for r in reports),status="Private simulation",
        recipe="Hold the picture or selected region for three samples. Recompute tracking, crop features and names at the original timestamps.",
        input="One training encounter, saved boxes and the "+reports[0]["rule"]+" rule. One step is 200 ms.",
        result="Select a fault to compare output from each guard. A stale name is any label retained during the simulated freeze.",
        decision="Keep the live reader anonymous. Timing excludes the browser, detector and OBS.",
        next="Repeat on independent encounters with motion and occlusion.",worker_recovery=data)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(report)))
    print(key)


if __name__=="__main__":
    import sys
    publish(list(map(Path,sys.argv[1:])))
