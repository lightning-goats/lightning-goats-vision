"""Bounded, disposable training signatures for manual draft screening."""
from hashlib import sha256
from io import BytesIO
import json
import shutil
import struct

from crop_queue import DEFAULT_RESERVE, assignments, recording_role
from crop_similarity import Signature, SimilarityAudit, signature

LIMIT = 4096
FORMAT = struct.Struct(">Qd768s")


def reserve(store):
    if shutil.disk_usage(store.path.parent).free < store.config.get("reserve_bytes", DEFAULT_RESERVE) + 16*1024**2:
        raise ValueError("Insufficient disk reserve for screening")


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS draft_signatures(
        id TEXT PRIMARY KEY, session TEXT, day TEXT, related_group TEXT, data BLOB)""")
    for name,event,where in (
        ("expire","DELETE ON crops","id=OLD.id"),
        ("change","UPDATE OF image, provenance, id ON crops","id=OLD.id"),
        ("reassign","UPDATE ON dataset_roles","1"),
        ("unassign","DELETE ON dataset_roles","1"),
        ("reserve","INSERT ON dataset_roles WHEN NEW.split!='train'",
         """CASE NEW.kind WHEN 'session' THEN session WHEN 'day' THEN day
            WHEN 'related_group' THEN related_group WHEN 'id' THEN id END=NEW.identifier""")):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS draft_signature_{name} AFTER {event}
                    BEGIN DELETE FROM draft_signatures WHERE {where}; END""")


def checksum(key, data):
    return sha256(b"dhash64-rgb16-v1"+key.encode()+data).digest()


def screen(store, check):
    from PIL import Image
    from recognition import digest
    check()
    reserve(store)
    audit = SimilarityAudit()
    with store.connect() as db:
        initialize(db)
        roles = assignments(db)
        rows = db.execute("""SELECT id,provenance FROM crops JOIN dataset_roles
            ON kind='session' AND identifier=json_extract(provenance,'$.session')
            WHERE split='train' AND json_extract(provenance,'$.source')='approved-recording'""").fetchall()
    for start in range(0,len(rows),16):
        check()
        pending = []
        with store.connect() as db:
            db.execute("BEGIN")
            if roles != assignments(db):
                raise ValueError("Dataset roles changed")
            for key, provenance in rows[start:start+16]:
                meta = json.loads(provenance)
                role,day = recording_role(dict(id=key,provenance=meta),roles)
                if role != "train":
                    continue
                cached = db.execute("""SELECT data FROM crops LEFT JOIN draft_signatures USING(id)
                    WHERE id=? AND provenance=?""",(key,provenance)).fetchone()
                if cached is None:
                    raise ValueError("Training crop changed")
                data = cached[0]
                if isinstance(data,bytes) and len(data)==FORMAT.size+32 and checksum(key,data[32:])==data[:32]:
                    pattern,aspect,pixels = FORMAT.unpack(data[32:])
                    sig = Signature(pattern,pixels,aspect)
                else:
                    raw = db.execute("SELECT image FROM crops WHERE id=?",(key,)).fetchone()[0]
                    if sha256(raw).hexdigest()!=key:
                        raise ValueError("Training crop digest mismatch")
                    with Image.open(BytesIO(raw),formats=["PNG"]) as im:
                        sig = signature(im)
                    payload = FORMAT.pack(sig.pattern,sig.aspect,sig.pixels)
                    group = meta.get("related_group",digest([meta["session"],meta["track"]]))
                    pending.append((key,meta["session"],day,group,checksum(key,payload)+payload,provenance))
                audit.seed(dict(id=key,session=meta["session"],split="train"),sig)
        if pending:
            check()
            reserve(store)
            with store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                if roles != assignments(db):
                    raise ValueError("Dataset roles changed")
                room = max(0,LIMIT-db.execute("SELECT count(*) FROM draft_signatures").fetchone()[0])
                for key,session,day,group,data,meta in pending[:room]:
                    if not db.execute("""INSERT OR REPLACE INTO draft_signatures
                        SELECT id,?,?,?,? FROM crops WHERE id=? AND provenance=?""",
                        (session,day,group,data,key,meta)).rowcount:
                        raise ValueError("Training crop changed")
    check()
    return audit,roles
