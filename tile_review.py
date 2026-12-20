"""Publish archived tile suppression examples only if current training evidence matches."""
import json
from pathlib import Path

from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from tile_risk import audit


def publish(store,path):
    report=checked(path)
    revision=report.pop("revision")
    stamp=report.pop("timestamp")
    draft=store.path.parent/"scene-drafts.json"
    drafts=json.loads(draft.read_text()) if draft.exists() else []
    with store.connect() as db:
        db.execute("BEGIN")
        data=audit(db,{r["source"]:r for r in drafts})
        if digest(data)!=digest(report):
            raise ValueError("Changed training evidence")
        key="tile-risk-"+digest(data)[:18]
        removed=[dict(id=c["links"][0]["id"],name=c["links"][0]["name"] or "Pending",score=c["score"])
                 for c in data["changes"] if len(c["links"])==1]
        closest=[dict(id=c["id"],name=c["name"],peak=c["peak"]) for c in data["closest"]]
        geometry=data["operator_geometry"]
        record=dict(id=key,title="Could whole-tile suppression hide a goat?",status="Training replay",
                    revision=revision,timestamp=stamp,
                    recipe="Remove proposals within two pixels of all four subview edges before combining views. Keep the full-frame pass.",
                    input=f'{data["named"]} named training crops and {geometry["targets"]} operator scene targets. The two sets can overlap.',
                    result=f'{len(data["changes"])} boxes removed, {len(removed)} uniquely linked. '
                           f'{data["at_risk"]} named crops and {geometry["at_risk"]} scene targets could match any removed geometry at 50% overlap.',
                    decision="Keep suppression offline. Close-up examples are needed to test the boundary.",
                    next="Inspect removed predictions and the closest reviewed goat boxes. Detector scores do not measure identity confidence.",
                    tile_panels=dict(removed=removed,closest=closest))
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,len(removed),len(closest))


if __name__=="__main__":
    import sys
    config=json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),Path(sys.argv[1]))
