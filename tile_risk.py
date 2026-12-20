"""Offline whole-tile suppression and exact geometric risk on training evidence."""
from collections import Counter,defaultdict
from contextlib import closing
from datetime import datetime,UTC
from itertools import product
import json
from pathlib import Path
import sqlite3
import subprocess
from zoneinfo import ZoneInfo

from crop_queue import assignments,recording_role
from detector_audit import match
from recognition import NAMES,digest
from regions import views,iou
from reviewed_dataset import save
from scene_audit import clear_predictions
from view_evidence import training_reports,verified_views,export
from whole_tile import filtered,fills

SIZE=(1280,720)
TILES=views(*SIZE,tiled=True)[1:]
# All possible integer boxes satisfying fills for the secondary layout.
BOXES=tuple((x+a,y+b,r-c,s-d) for x,y,r,s in TILES for a,b,c,d in product(range(3),repeat=4))


def risk(box):
    if (len(box)!=4 or any(type(v)!=int for v in box)
            or not 0<=box[0]<box[2]<=1280 or not 0<=box[1]<box[3]<=720):
        raise ValueError("Invalid training box")
    return max(iou(box,b) for b in BOXES)


def impact(targets,before,after):
    totals=Counter(frames=1,targets=len(targets))
    for prefix,fn in (("",lambda p:p),("clear_",clear_predictions)):
        a,b=[set(match(targets,fn(p))) for p in (before,after)]
        for field,n in (("before",len(a)),("after",len(b)),("gained",len(b-a)),("lost",len(a-b))):
            totals[prefix+field]=n
    return totals


def operator_geometry(db):
    records=[]
    peaks=[]
    for key,raw in db.execute("""SELECT session,record FROM scene_reviews r
            JOIN dataset_roles d ON d.kind='session' AND d.identifier=r.session AND d.split='train'
            WHERE revision=(SELECT MAX(revision) FROM scene_reviews WHERE session=r.session)
            ORDER BY session"""):
        record=json.loads(raw)
        if (record["source"]!=key or record.get("frame_size")!=list(SIZE) or
                record.get("kind")!="operator scene review" or
                record["state"]!=("complete" if record["targets"] else "empty")):
            continue
        day=datetime.fromisoformat(record["received"]).astimezone(ZoneInfo("America/Denver")).date().isoformat()
        if not db.execute("SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",
                          (day,)).fetchone():
            continue
        records.append(record)
        peaks.extend(risk(t) for t in record["targets"])
    return dict(source=digest(records),frames=len(records),targets=len(peaks),
                peak=max(peaks,default=0),at_risk=sum(v>=.5 for v in peaks),
                assisted=sum(bool(r.get("assisted")) for r in records))


def audit(db,drafts):
    roles=assignments(db)
    clips=[]
    for key,raw,name,rev in db.execute("""SELECT id,provenance,label,revision FROM crops
            JOIN dataset_roles ON kind='session' AND split='train'
            AND identifier=json_extract(provenance,'$.session') ORDER BY id"""):
        meta=json.loads(raw)
        if (meta.get("origin") not in ("instar-snapshot","instar-manual") or
                meta.get("frame_size")!=list(SIZE) or meta.get("channel")!=13 or
                recording_role(dict(id=key,provenance=meta),roles)[0]!="train"):
            continue
        clips.append(dict(id=key,session=meta["session"],received=meta["captured_utc"],
                          box=meta["box"],name=name,revision=rev,origin=meta["origin"]))
    named=[c|dict(peak=risk(c["box"])) for c in clips if c["name"] in NAMES]
    sources=[digest(clips)]
    changes=[]
    stats=defaultdict(Counter)
    scores=defaultdict(Counter)
    peaks=defaultdict(list)
    for key,report in training_reports(db):
        day=datetime.fromisoformat(report["received"]).astimezone(ZoneInfo("America/Denver")).date().isoformat()
        counts=stats[day]
        result=verified_views(report,SIZE)
        if result is None or report.get("proposals")!=len(result[1]):
            counts["rejected"]+=1
            continue
        groups,kept=result
        new=filtered(groups)
        counts.update(frames=1,boxes=len(kept),after=len(new),
                      whole=sum(fills(p.box,t) for g,t in zip(groups[1:],TILES,strict=True) for p in g))
        removed=[p for p in kept if p.box not in {q.box for q in new}]
        added=[p for p in new if p.box not in {q.box for q in kept}]
        counts.update(removed=len(removed),added=len(added),
                      replaced=sum(p.box==q.box and p!=q for p in kept for q in new))
        for p in removed:
            linked=[c for c in clips if c["session"]==key and c["received"]==report["received"]
                    and tuple(c["box"])==p.box and c["origin"]=="instar-snapshot"]
            changes.append(dict(day=day,box=p.box,score=p.score,links=linked))
        sources.append(digest([key,report]))
        row=db.execute("SELECT record FROM scene_reviews WHERE session=? ORDER BY revision DESC LIMIT 1",
                       (key,)).fetchone()
        for scope,record in (("operator",json.loads(row[0]) if row else None),("draft",drafts.get(key))):
            if (not record or record["source"]!=key or record["received"]!=report["received"]
                    or record.get("frame_size")!=list(SIZE) or
                    record["state"]!=("complete" if record["targets"] else "empty")):
                continue
            sources.append(digest([scope,record]))
            targets=record["targets"]
            peaks[scope].extend(risk(t) for t in targets)
            scores[scope].update(impact(targets,export(kept),export(new)))
            scores[scope].update(changed=int(kept!=new),assisted=int(record.get("assisted",False)))
    for scope,vals in peaks.items():
        scores[scope].update(peak=max(vals,default=0),at_risk=sum(v>=.5 for v in vals))
    return dict(operator_geometry=operator_geometry(db),source=digest(sources),stats=stats,changes=changes,scenes=scores,
                named=len(named),at_risk=sum(c["peak"]>=.5 for c in named),
                closest=sorted(named,key=lambda x:-x["peak"])[:8])


def main():
    root=Path(__file__).resolve().parent
    path=root/json.loads((root/"config.json").read_text())["database"]
    draft=path.parent/"scene-drafts.json"
    drafts=json.loads(draft.read_text()) if draft.exists() else []
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        result=audit(db,{r["source"]:r for r in drafts})
    result.update(timestamp=datetime.now(UTC).isoformat(),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip())
    key=digest(result)
    save(path.parent/("tile-risk-"+key[:16]+".json"),result|dict(checksum=key))
    print(key[:16],result["operator_geometry"],dict(result["scenes"]))
    print(result["named"],result["at_risk"],[c["peak"] for c in result["closest"]])
    print([(c["day"],[x["name"] for x in c["links"]]) for c in result["changes"]])


if __name__=="__main__":
    main()
