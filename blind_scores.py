"""Aggregate later training reviews without exposing pending decisions."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from crop_queue import assignments, recording_role, review_fields, review_groups
from crop_similarity import SimilarityAudit, signature
from recognition import digest, NAMES, UNKNOWN


def summarize(rows):
    result = {}
    for method in ("ridge","daily","agreement","visual"):
        correct = wrong = withheld = 0
        for label,calls in rows:
            prediction = calls[method]
            if prediction in (None,"Abstain"):
                withheld += 1
            elif prediction not in NAMES:
                raise ValueError("Invalid prediction")
            elif prediction == label:
                correct += 1
            else:
                wrong += 1
        result[method] = dict(correct=correct,wrong=wrong,withheld=withheld)
    return dict(scored=len(rows),identifiable=sum(y in NAMES for y,_ in rows),methods=result)


def evaluate(db,report,check):
    from PIL import Image
    # Avoid holding a shared SQLite lock across thermal pauses or image decoding.
    version = db.execute("PRAGMA data_version").fetchone()[0]
    def unchanged():
        if db.execute("PRAGMA data_version").fetchone()[0]!=version:
            raise ValueError("Concurrent edit. Retry with fresh reviews.")
    queries = report["queries"]
    if not 1<=len(queries)<=32 or len({q["id"] for q in queries})!=len(queries):
        raise ValueError("Invalid cohort")
    when = datetime.fromisoformat(report["timestamp"])
    roles = assignments(db)
    crops = {r["id"]:review_fields(r) for r in db.execute("SELECT id,provenance,label,revision,updated FROM crops")}
    conflicts,duplicates = review_groups(crops.values(),NAMES,db,[])
    excluded = set(duplicates).union(k for group in conflicts for k in group["ids"])
    states = Counter()
    audit = SimilarityAudit()
    scored,distinct = [],[]
    # Choose the earliest view before consulting review status or predictions.
    pairs = zip(queries,report["calls"],strict=True)
    for q,calls in sorted(pairs,key=lambda pair:(datetime.fromisoformat(pair[0]["provenance"]["captured_utc"]),pair[0]["id"])):
        check()
        key = q["id"]
        item = crops.get(key)
        if (not item or item["provenance"]!=q["provenance"] or q["split"]!="train"
                or q["day"]!=report["day"] or recording_role(item,roles)!=("train",q["day"])):
            raise ValueError("Missing or reassigned cohort")
        vote = db.execute("""SELECT * FROM masked_votes WHERE crop_id=? AND expired=0
            AND NOT EXISTS (SELECT 1 FROM visual_suggestions WHERE crop_id=?)""",(key,key)).fetchone()
        if (not vote or vote["day"]!=q["day"] or vote["batch"]!=q["batch"]
                or vote["updated"]!=q["stamp"] or datetime.fromisoformat(q["stamp"])>=when):
            raise ValueError("Changed vote history")
        db.execute("SAVEPOINT blind_read")
        try:
            unchanged()
            raw = db.execute("SELECT image FROM crops WHERE id=?",(key,)).fetchone()[0]
        finally:
            db.execute("RELEASE blind_read")
        unchanged()
        if sha256(raw).hexdigest()!=key:
            raise ValueError("Changed crop")
        before = sum(audit.counts.values())
        with Image.open(BytesIO(raw),formats=["PNG"]) as image:
            audit.add(q,signature(image))
        repeat = sum(audit.counts.values())>before
        event = db.execute("SELECT label,updated FROM crop_events WHERE crop_id=? AND revision=1",(key,)).fetchone()
        if key in excluded:
            states["conflict_or_duplicate"] += 1
        elif not item["revision"] and item["label"] is None and not event:
            states["pending"] += 1
        elif (item["revision"]!=1 or not event or tuple(event)!=(item["label"],item["updated"])
              or datetime.fromisoformat(event["updated"])<=when):
            states["changed_or_ineligible"] += 1
        elif item["label"] not in NAMES+UNKNOWN:
            states["deferred"] += 1
        else:
            row = (item["label"],calls|dict(visual=vote["name"]))
            scored.append(row)
            if not repeat:
                distinct.append(row)
    unchanged()
    if sum(audit.counts.values())!=report["repeats"]:
        raise ValueError("Similarity audit changed")
    return dict(cohort=len(queries),excluded=dict(states),all_reviews=summarize(scored),
                first_views=summarize(distinct),similar_pairs=report["repeats"])


if __name__=="__main__":
    import argparse
    from dashboard import Store,ROOT
    from fit_guard import diagnostic
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    data = json.loads(args.path.read_text())
    if args.path.name!="blind-"+digest(data)[:16]+".json":
        raise ValueError("Changed prediction report")
    config = json.loads((ROOT/"config.json").read_text())
    with diagnostic(args.guarded) as check, Store(ROOT/config["database"],config).connect() as db:
        db.execute("PRAGMA query_only=ON")
        result = evaluate(db,data,check)
        check()
        print(json.dumps(result))
