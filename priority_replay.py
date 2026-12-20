"""Compare queue order using masked historical training days in memory."""
import argparse
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
import subprocess

from coat_validation import partition
from crop_queue import CropQueue
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest, NAMES
from recurring_views import unchanged, CONFIG
from reviewed_dataset import save, snapshot


def order(rows, meta, day, mode, *, refresh=False, check=None):
    if any(s["split"]!="train" for s in rows):
        raise ValueError("Training rows only")
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    try:
        db.executescript("""
          CREATE TABLE crops(id TEXT, provenance TEXT, label TEXT, revision INT, updated TEXT);
          CREATE TABLE dataset_roles(kind TEXT, identifier TEXT, split TEXT);
        """)
        inputs = [s for s in rows if s["day"]<=day]
        db.executemany("INSERT INTO dataset_roles VALUES (?,?,'train')",
                       sorted({(k,s[k]) for s in inputs for k in ("day","session")}))
        db.executemany("INSERT INTO crops VALUES (?,?,?,0,NULL)",
                       [(s["id"],meta[s["id"]],None if s["day"]==day else "Reviewed") for s in inputs])
        db.commit()
        def page():
            return CropQueue.priority_page(db,["label IS NULL"],[],0,variety=mode)
        if not refresh:
            return page()
        chosen = []
        while len(chosen)<40:
            if check and len(chosen)%8==0:
                check()
            current = page()
            if not current:
                break
            chosen.append(current[0])
            db.execute("UPDATE crops SET label='Reviewed' WHERE id=?", (current[0]["id"],))
            db.commit()
        return chosen
    finally:
        db.close()


def measure(page, rows, pairs, day, count):
    ids = {s["id"]:i for i,s in enumerate(rows)}
    selected = [ids[item["id"]] for item in page[:count]]
    if any(rows[i]["day"]!=day for i in selected):
        raise ValueError("Unexpected query date")
    earlier = {i for i,s in enumerate(rows) if s["day"]<day}
    novel = []
    for i in selected:
        if not any((a==i and b in earlier) or (b==i and a in earlier) for a,b,_ in pairs):
            novel.append(i)
        earlier.add(i)
    named = Counter(rows[i]["label"] for i in novel if rows[i]["label"] in NAMES)
    return dict(total=len(selected), novel=len(novel), named=sum(named.values()), goats=dict(named),
                hours=len({r["priority"]["hour"] for r in page[:count]}),
                receipts=len({rows[i]["session"] for i in selected}), selected=selected)


def run(store,folder,check,refresh_day=None):
    def load(k):
        return json.loads((folder/(k+".json")).read_text())
    manifest = load("manifest")
    rows,_ = partition(manifest,load("similarity"))
    scan = load("recurring-scan")
    if (scan.pop("checksum")!=digest(scan) or scan["metadata"]["selection"]!=digest(rows)
            or scan["metadata"]["version"]!=manifest["dataset_version"]
            or scan["metadata"]["config"]!=CONFIG):
        raise ValueError("Changed scan")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed membership")
    verify()
    with store.connect() as db:
        meta = {r["id"]:db.execute("SELECT provenance FROM crops WHERE id=?",(r["id"],)).fetchone()[0]
                for r in rows}
    refresh = refresh_day is not None
    methods = ("original","overlap","balanced") if refresh else ("original","rotate","rare","overlap")
    reports = {}
    for day in sorted({s["day"] for s in rows}):
        if refresh and day != refresh_day:
            continue
        for mode in methods:
            check()
            page = order(rows,meta,day,mode,refresh=refresh,check=check)
            if not page:
                continue
            section = reports.setdefault(day,{})
            section[mode] = {str(k):measure(page,rows,scan["pairs"],day,k) for k in (10,20,40)}
            print(day,mode,[(r["named"],r["novel"],r["hours"],r["receipts"]) for r in section[mode].values()])
    verify()
    if not reports:
        raise ValueError("No eligible historical days")
    for mode in methods:
        for n in ("10","20","40"):
            pages = [section[mode][n] for section in reports.values()]
            print(mode,n,{k:sum(p[k] for p in pages)
                          for k in ("total","named","novel","hours","receipts")})
    name = f"priority-refresh-{refresh_day}.json" if refresh else "priority-overlap.json"
    save(folder/name,dict(refresh=refresh,reports=reports,selection=digest(rows),scan=digest(scan),
         version=manifest["dataset_version"],metadata=digest(meta),timestamp=datetime.now(UTC).isoformat(),
         revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    parser.add_argument("--refresh-day", metavar="YYYY-MM-DD")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check,args.refresh_day)
