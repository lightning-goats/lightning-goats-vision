"""Dell-only prospective suggestions. No hints, image copies or edits to reviews."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json

from crop_queue import assignments, recording_role, review_fields
from recognition import digest


CHOICES = ("Cosmo", "Nova", "Newton", None)


def batch(db, day):
    roles = assignments(db)
    if roles.get(("day",day)) != "train":
        raise ValueError("Frozen training day required")
    rows = db.execute("""
        SELECT id, provenance FROM crops
        WHERE revision=0 AND label IS NULL
        AND NOT EXISTS (SELECT 1 FROM crop_events WHERE crop_id=crops.id)
        AND NOT EXISTS (SELECT 1 FROM visual_suggestions WHERE crop_id=crops.id)
        AND NOT EXISTS (SELECT 1 FROM masked_votes WHERE crop_id=crops.id)
        ORDER BY rowid
    """)
    ids = []
    for row in rows:
        if recording_role(review_fields(row),roles) == ("train",day):
            ids.append(row["id"])
            if len(ids) == 12:
                break
    return dict(day=day,ids=ids,version=digest([day,ids]))


def submit(store, day, version, votes):
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        current = batch(db, day)
        ids = current["ids"]
        if not ids or current["version"] != version:
            raise ValueError("Empty or changed batch. Reload before submitting.")
        if (not isinstance(votes,list) or len(votes)!=len(ids)
                or any(name not in CHOICES for name in votes)):
            raise ValueError("One of Cosmo, Nova, Newton or null per crop required")
        stamp = datetime.now(UTC).isoformat()
        for key,name in zip(ids,votes,strict=True):
            raw = db.execute("SELECT image FROM crops WHERE id=?",(key,)).fetchone()[0]
            if sha256(raw).hexdigest() != key:
                raise ValueError("Image changed")
            db.execute("INSERT INTO masked_votes(crop_id,batch,day,name,updated) VALUES(?,?,?,?,?)",
                       (key,version,day,name,stamp))
        return dict(batch=version,count=len(ids),updated=stamp)


def tally(db, items, roles, excluded):
    # Only aggregate results leave the Dell. Never expose an outstanding choice.
    crops = {r["id"]:r for r in items}
    result = dict(agreed=0,disagreed=0,withheld=0,pending=0,excluded=0,expired=0)
    for key,day,name,expired in db.execute("SELECT crop_id,day,name,expired FROM masked_votes"):
        item = crops.get(key)
        if expired or not item:
            field = "expired"
        elif key in excluded or recording_role(item,roles) != ("train",day):
            field = "excluded"
        elif item["label"] in (None,"Defer"):
            field = "pending"
        elif name is None:
            field = "withheld"
        else:
            field = "agreed" if item["label"] == name else "disagreed"
        result[field] += 1
    return result


if __name__ == "__main__":
    from dashboard import ROOT, Store
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day")
    parser.add_argument("--submit",metavar="VERSION",help="Read an ordered JSON list from stdin")
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"],config)
    if args.submit:
        output = submit(store,args.day,args.submit,json.loads(input()))
    else:
        with store.connect() as db:
            db.execute("BEGIN")
            output = batch(db,args.day)
    print(json.dumps(output))
