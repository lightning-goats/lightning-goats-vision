"""Publish paired training photos and veto scores on the local dashboard."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from paired_coat import pairs,metrics,CONFIG
from recognition import digest


def compare(rows,prior,loss,report):
    methods=("coat","color","both")
    if (any(r["split"]!="train" for r in rows) or report["config"]!=CONFIG
            or len(prior)!=len(rows) or set(report["trials"])!=set(methods)):
        raise ValueError("Unexpected training comparison")
    failures={m:{f["selected"] for f in loss["results"][m]["failures"] if f["shown"]=="Nova"}
              for m in ("ridge","agreement")}
    calls=[(p["ridge"] or [None])[0] for p in prior]
    keys=[i for i,r in enumerate(rows) if r["label"] in ("Nova","Cosmo") or calls[i]=="Nova"
          or any(r["id"] in ids for ids in failures.values())]
    selected=[rows[i] for i in keys]
    if ([r["id"] for r in selected]!=report["ids"] or
            [calls[i] for i in keys]!=report["calls"]):
        raise ValueError("Changed selection")
    labels=[]
    for method in methods:
        t=report["trials"][method]
        if (len(t["scores"])!=len(keys) or
                metrics(selected,t["scores"],report["calls"],failures)!=t["stats"]):
            raise ValueError("Changed score totals")
        labels.append(dict(method=method,**t["stats"]))
    def example(i):
        r=selected[i]
        return dict(id=r["id"],actual=r["label"],call=report["calls"][i],
                    scores=[report["trials"][m]["scores"][i] for m in methods])
    cases=[]
    for a,b in pairs(selected):
        cosmo,nova=example(a),example(b)
        failed=[k for k,ids in failures.items() if cosmo["id"] in ids]
        cases.append(dict(day=selected[a]["day"],photos=[cosmo,nova],failed=failed))
    cases.sort(key=lambda x:(-len(x["failed"]),x["day"]))
    vetoed=[example(i) for i,name in enumerate(report["calls"])
            if name=="Nova" and report["trials"]["color"]["scores"][i]<=0]
    return dict(labels=labels,cases=cases,vetoed=vetoed)


def publish(path,source,absence):
    report,base,loss=checked(path),checked(source),checked(absence)
    rows,_=partition(*[json.loads((path.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if (base["selection"]!=digest(rows) or report["source"]!=digest(base)
            or report["loss"]!=digest(loss) or loss["source"]!=digest(base)):
        raise ValueError("Different archived fits")
    data=compare(rows,base["results"]["none"]["predictions"],loss,report)
    key="paired-"+digest(report)[:18]
    record=dict(id=key,title="Do paired examples distinguish Cosmo and Nova?",status="Training replay",
                timestamp=report["timestamp"],revision=report["revision"],
                recipe="Learn differences between goats photographed together on other dates. Score each test crop independently.",
                input="The baseline proposed Nova correctly 46 times and incorrectly 10 times before tracking. Separate loss tests removed Nova’s detection.",
                result="Positive scores allow a proposed Nova name. Zero or negative scores withhold it. Scores are not probabilities.",
                decision="Keep the check experimental. Ranking the pair correctly can still leave both scores positive.",
                next="Inspect the overlapping pair and the correct names lost to the color check.",paired_coat=data)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,len(data["cases"]),len(data["vetoed"]))


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
