"""Bound private training clips independently of snapshots and operator recordings."""
from datetime import UTC,datetime
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from reviewed_dataset import ensure_roles,freeze_receipt

ZONE = ZoneInfo("America/Denver")
LIMIT = 12*1024**2
QUOTA = 64*1024**2
AGE = 7*86400
PATTERN = re.compile(r"training-(\d{8}T\d{12}Z)-([a-f0-9]{64})\.mkv")


PACK = re.compile(r"review-(\d{8}T\d{12}Z)-([a-f0-9]{64})\.frames")


def calendar(root,instant):
    if instant.tzinfo is None:
        raise ValueError("Missing receipt timezone")
    days=json.loads((root/"recording-days.json").read_text())
    day=instant.astimezone(ZONE).date().isoformat()
    if days.get(day)!="train":
        raise ValueError("Training day required")
    return days,day


def inventory(folder,now):
    if folder.parent.is_symlink() or folder.is_symlink():
        raise ValueError("Unsafe clip directory")
    used=expired=0
    if folder.exists():
        for path in folder.iterdir():
            if path.is_symlink() or not path.is_file():
                continue
            info=path.stat()
            match=PATTERN.fullmatch(path.name) or PACK.fullmatch(path.name)
            if match and 0<info.st_size<=LIMIT and now-info.st_mtime>=AGE:
                with path.open("rb") as stream:
                    valid=file_digest(stream,"sha256").hexdigest()==match[2]
                current=path.lstat()
                if valid and os.path.samestat(current,info) and current.st_ctime_ns==info.st_ctime_ns:
                    path.unlink()
                    expired+=1
                    continue
            used+=info.st_size
    return dict(clip_bytes=used,expired_clips=expired)


def available(root,reserve,now,*,with_review=False):
    folder=root/"recordings"/"sequences"
    if (root/"recordings").is_symlink() or folder.is_symlink():
        raise ValueError("Unsafe clip path")
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    # Capture needs headroom for both the source and its separate review pack.
    budget=2*LIMIT if with_review else LIMIT
    if (type(reserve) is not int or reserve<0 or inventory(folder,now)["clip_bytes"]+budget>QUOTA
            or shutil.disk_usage(folder).free<reserve+budget):
        raise ValueError("Clip quota or OBS reserve reached")
    return folder


def commit(store,data,started,finished,reserve,check):
    root=store.path.parent
    days,day=calendar(root,started)
    if (calendar(root,finished)[1]!=day or not 0<=(finished-started).total_seconds()<=30
            or not 0<len(data)<=LIMIT):
        raise ValueError("Invalid training clip")
    folder=available(root,reserve,finished.timestamp(),with_review=True)
    session=sha256(data).hexdigest()
    stamp=started.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path=folder/f"training-{stamp}-{session}.mkv"
    check()
    with NamedTemporaryFile(dir=folder,delete=False) as out:
        tmp=Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            check()
            if calendar(root,started)!=(days,day) or shutil.disk_usage(folder).free<reserve+LIMIT:
                raise ValueError("Changed recording policy or reserve")
            with store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                ensure_roles(db)
                freeze_receipt(db,days,ZONE,session,started.isoformat())
            os.link(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)
    return path
