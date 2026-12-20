"""Read-only Dell recording checks. Never open a camera or reserve a future date."""
from contextlib import closing
from datetime import date,datetime,timedelta,UTC
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess

from broadcast_window import public_stats
from camera_profiles import endpoint
from clip_store import LIMIT,QUOTA,ZONE
from crop_queue import DEFAULT_RESERVE
from fit_guard import healthy,timer_gap
from host_pressure import cpu_state
from instar import SETTINGS,PASSWORD
from pascal_probe import telemetry,check_headroom
from vision_control import collection_allowed


def dates(days,frozen,now):
    if now.tzinfo is None:
        raise ValueError("Timezone required")
    today=now.astimezone(ZONE).date().isoformat()
    def eligible(day):
        return days.get(day)=="train" and frozen.get(day,"train")=="train"
    candidates=sorted(d for d in days if date.fromisoformat(d).isoformat()==d and d>today and eligible(d))
    return dict(day=today,assigned=days.get(today),frozen=frozen.get(today),
                capture_date=eligible(today) and (now+timedelta(seconds=30)).astimezone(ZONE).date().isoformat()==today,
                next_training=candidates[0] if candidates else None)


def capacity(root,reserve):
    folder=root/"recordings"/"sequences"
    if folder.is_symlink() or folder.parent.is_symlink() or type(reserve) is not int or reserve<0:
        raise ValueError("Invalid storage")
    used=sum(f.stat().st_size for f in folder.iterdir() if not f.is_symlink() and f.is_file()) if folder.exists() else 0
    free=shutil.disk_usage(folder if folder.exists() else root).free
    return dict(used_bytes=used,pool_limit=QUOTA,free_bytes=free,obs_reserve=reserve,
                complete_pairs=max(0,min(free-reserve,QUOTA-used)//(2*LIMIT)))


def credentials(settings,password):
    # Check only local configuration and permissions. Do not read or report the password.
    try:
        conf=json.loads(settings.read_text())
        endpoint(conf,13)
        info=password.lstat()
        return bool(conf.get("user") and stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid()
                    and not info.st_mode&0o077 and 0<info.st_size<=1024)
    except (OSError,ValueError,KeyError,TypeError):
        return False


def inspect(root,now):
    config=json.loads((root/"config.json").read_text())
    db=root/config["database"]
    local=db.parent
    days=json.loads((local/"recording-days.json").read_text())
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as con:
        frozen=dict(con.execute("SELECT identifier,split FROM dataset_roles WHERE kind='day'"))
    cal=dates(days,frozen,now)
    space=capacity(local,config.get("reserve_bytes",DEFAULT_RESERVE))
    cpu=cpu_state()
    gpu={}
    try:
        gpu=telemetry()
        check_headroom(gpu)
        cuda=True
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):
        cuda=False
    try:
        states=subprocess.check_output(["systemctl","--user","show","--value","-p","ActiveState",
            "lightning-goats-snapshots.service","lightning-goats-review-import.service"],timeout=2,text=True)
        idle=states.split()==["inactive","inactive"]
    except (OSError,subprocess.SubprocessError):
        idle=False
    checks=dict(training_date=cal["capture_date"],clip_storage=space["complete_pairs"]>0,
                collection=collection_allowed(),reader=find_spec("av") is not None,
                local_camera_settings=credentials(SETTINGS,PASSWORD),workers_idle=idle,timer_gap=timer_gap(),
                broadcast=healthy(public_stats(local/"obs-counters.json")),
                cpu_sample=bool(cpu and cpu["throttle_total"] is not None and cpu["cpu_c"]<cpu["critical_c"]-5))
    return dict(calendar=cal,storage=space,checks=checks,capture_holds=[k for k,v in checks.items() if not v],
                gpu_headroom=cuda,gpu_c=gpu.get("gpu_c"),checked=now.isoformat())


if __name__=="__main__":
    print(json.dumps(inspect(Path(__file__).resolve().parent,datetime.now(UTC)),indent=2))
