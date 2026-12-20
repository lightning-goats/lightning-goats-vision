"""Read one configured INSTAR snapshot. The user timer supplies the cadence."""

import argparse
from base64 import b64encode
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from io import BytesIO
from ipaddress import IPv4Address, IPv4Network
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import ssl
import tempfile
import time

from PIL import Image
from dashboard import Store
from crop_queue import DEFAULT_RESERVE
from host_pressure import defer_reason
from snapshot_archive import MAX_JPEG, MAX_PREVIEW, SNAPSHOT
from scene_retention import inventory
from vision_control import collection_allowed
from shadow_runtime import pause_optional


ROOT = Path(__file__).resolve().parent
SETTINGS = ROOT / "local" / "instar.json"
PASSWORD = Path.home() / ".config" / "lightning-goats-vision" / "instar-password"
FOLDER = ROOT / "local" / "recordings" / "instar"
STATUS = ROOT / "local" / "instar-status.json"
PRIVATE_LANS = tuple(IPv4Network(cidr) for cidr in ("192.168.0.0/16", "172.16.0.0/12", "10.0.0.0/8"))


class Unavailable(Exception):
    pass


def save(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def connection(config):
    host = IPv4Address(config["host"])
    port = config["port"]
    if not any(host in lan for lan in PRIVATE_LANS) or type(port) is not int or not 1 <= port <= 65535:
        raise Unavailable("Choose a private IPv4 camera address and web port")
    if config["protocol"] == "http":
        return HTTPConnection(str(host), port, timeout=5)
    if config["protocol"] == "https":
        name = config.get("certificate_hostname", str(host))
        # Preserve certificate verification while connecting directly to the selected LAN address.
        client = HTTPSConnection(name, port, timeout=5)
        with socket.create_connection((str(host), port), timeout=5) as sock:
            client.sock = ssl.create_default_context().wrap_socket(sock, server_hostname=name)
        return client
    raise Unavailable("Expected protocol http or https")


def fetch(config, password):
    channel = config["channel"]
    if type(channel) is not int or channel not in (11, 12, 13):
        raise Unavailable("Choose INSTAR channel 11, 12 or 13")
    token = b64encode(config["user"].encode() + b":" + password).decode("ascii")
    client = connection(config)
    try:
        client.request("GET", f"/snap.cgi?chn={channel}", headers={
            "Accept": "image/jpeg", "Authorization": "Basic " + token, "Connection": "close"})
        response = client.getresponse()
        if response.status in (401, 403):
            raise Unavailable("Authentication refused")
        if response.status != 200:
            raise Unavailable(f"Camera returned HTTP {response.status}")
        if response.headers.get_content_type() != "image/jpeg":
            raise Unavailable("Camera returned an unexpected media type")
        data = response.read(MAX_JPEG + 1)
    finally:
        client.close()
    if len(data) > MAX_JPEG or not data.endswith(b"\xff\xd9"):
        raise Unavailable("Oversized or incomplete JPEG")
    try:
        with Image.open(BytesIO(data), formats=["JPEG"]) as image:
            if image.width * image.height > 12_000_000:
                raise Unavailable("Camera image exceeds pixel limit")
            image.load()
            return data, image.size
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise Unavailable("Unreadable camera image") from error


def remaining_space(folder, config, report=None, *, keep=(), expire=()):
    quota = config.get("snapshot_quota_bytes", 512 * 1024**2)
    reserve = config.get("reserve_bytes", 10 * 1024**3)
    max_age = config.get("snapshot_days", 7)
    if any(type(limit) is not int or limit <= 0 for limit in (quota, reserve, max_age)):
        raise Unavailable("Invalid collection limits")
    cutoff = time.time() - max_age * 86400
    preview = folder / "latest-preview.jpg"
    if preview.is_file() and not preview.is_symlink() and preview.stat().st_mtime < cutoff:
        preview.unlink()
    total = count = expired = reclaimed = 0
    for path in folder.glob("instar-*.jpg"):
        if not SNAPSHOT.fullmatch(path.name) or path.is_symlink() or not path.is_file():
            continue
        info = path.stat()
        if (path.name not in keep and (info.st_mtime < cutoff or path.name in expire)
                and info.st_size <= MAX_JPEG
                and sha256(path.read_bytes()).hexdigest() == path.stem[-64:]):
            path.unlink()
            expired += 1
            reclaimed += info.st_size
        else:
            count += 1
            total += info.st_size
    if report is not None:
        report.update(snapshot_count=count, used_bytes=total, quota_bytes=quota, days=max_age,
                      expired_snapshots=expired, reclaimed_bytes=reclaimed)
    return min(quota - total, shutil.disk_usage(folder).free - reserve)


def capture(config, password, folder, *, keep=()):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if remaining_space(folder, config, keep=keep) < MAX_JPEG + MAX_PREVIEW:
        raise Unavailable("Snapshot quota or disk reserve reached")
    before = time.monotonic()
    data, (width, height) = fetch(config, password)
    received = datetime.now(UTC)
    elapsed_ms = round(1000 * (time.monotonic() - before))
    checksum = sha256(data).hexdigest()
    existing = next(folder.glob(f"instar-*-{checksum}.jpg"), None)
    if existing is None:
        if remaining_space(folder, config, keep=keep) < len(data) + MAX_PREVIEW:
            raise Unavailable("Snapshot quota or disk reserve reached")
        stamp = received.strftime("%Y%m%dT%H%M%S%fZ")
        save(folder / f"instar-{stamp}-{config['channel']}-{checksum}.jpg", data)
    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
        image.thumbnail((960, 540), Image.Resampling.BILINEAR)
        preview = BytesIO()
        image.convert("RGB").save(preview, "JPEG", quality=78)
        thumbnail = preview.getvalue()
        if len(thumbnail) > MAX_PREVIEW:
            raise Unavailable("Preview exceeds storage limit")
        save(folder / "latest-preview.jpg", thumbnail)
    return {"channel": config["channel"], "width": width, "height": height,
            "received_utc": received.isoformat(), "elapsed_ms": elapsed_ms, "bytes": len(data),
            "preview": sha256(thumbnail).hexdigest(), "duplicate": existing is not None}


def cleanup(folder, config, database, *, keep=None):
    from clip_store import inventory as clip_inventory
    report = {"expired_crops": 0}
    if folder.name=="instar" and (folder.parent/"sequences").exists():
        report.update(clip_inventory(folder.parent/"sequences",time.time()))
    if folder.exists():
        expire = set()
        protected, detail = inventory(folder, database, config.get("snapshot_days", 7), expire=expire)
        if keep is not None:
            keep.update(protected)
        report.update(detail)
        remaining_space(folder, config, report, keep=protected, expire=expire)
    if database.exists():
        report["expired_crops"] = Store(database).crops.expire_camera_crops(
            config.get("unreviewed_days", 7))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduled", action="store_true", help="Respect the prior authentication failure latch")
    parser.add_argument("--prune", action="store_true", help="Clean old images without contacting the camera")
    args = parser.parse_args()
    status = {"updated": datetime.now(UTC).isoformat(), "state": "unavailable"}
    try:
        config = json.loads(SETTINGS.read_text())
        settings = ROOT / "config.json"
        if not settings.exists():
            settings = ROOT / "config.example.json"
        review = json.loads(settings.read_text())
        config["reserve_bytes"] = review.get("reserve_bytes", DEFAULT_RESERVE)
        keep = set()
        maintenance = cleanup(FOLDER, config, ROOT / review["database"], keep=keep)
        if args.prune:
            print(json.dumps(maintenance))
            return
        status.update(maintenance)
        if not collection_allowed():
            print(json.dumps(maintenance | {"state": "disabled"}))
            return
        if args.scheduled and not PASSWORD.exists():
            status.update(state="deferred", reason="Camera password pending")
            save(STATUS, json.dumps(status).encode())
            print(json.dumps(status))
            return
        if args.scheduled and STATUS.exists():
            previous = json.loads(STATUS.read_text())
            if previous.get("state") == "authentication paused" and PASSWORD.stat().st_mtime_ns <= STATUS.stat().st_mtime_ns:
                return
            if previous.get("state") == "received":
                age = (datetime.now(UTC) - datetime.fromisoformat(previous["received_utc"])).total_seconds()
                if 0 <= age < 600:
                    print("Deferred early timer event after recent receipt")
                    return
        if not PASSWORD.exists():
            raise Unavailable("Camera password pending")
        if PASSWORD.is_symlink() or PASSWORD.stat().st_mode & 0o077 or PASSWORD.stat().st_uid != os.getuid():
            raise Unavailable("Camera password file needs private ownership and permissions")
        password = PASSWORD.read_bytes()
        if not password or len(password) > 1024:
            raise Unavailable("Invalid password file")
        if args.scheduled:
            cause = defer_reason(max_wait=45)
            if cause:
                status.update(state="deferred", reason=cause)
                save(STATUS, json.dumps(status).encode())
                print(json.dumps(status))
                return
        if not collection_allowed():
            print(json.dumps(maintenance | {"state": "disabled"}))
            return
        if pause_optional():
            print("Snapshot deferred by private reader")
            return
        status.update(capture(config, password, FOLDER, keep=keep))
        managed = [path.stat().st_size for path in FOLDER.glob("instar-*.jpg")
                   if SNAPSHOT.fullmatch(path.name) and not path.is_symlink()]
        status.update(snapshot_count=len(managed), used_bytes=sum(managed),
                      quota_bytes=config.get("snapshot_quota_bytes", 512 * 1024**2),
                      days=config.get("snapshot_days", 7))
        status["state"] = "received"
    except Unavailable as error:
        status["reason"] = str(error)
        if str(error) == "Authentication refused":
            status["state"] = "authentication paused"
    except (HTTPException, OSError, KeyError, TypeError, ValueError, AttributeError, sqlite3.Error) as error:
        status["reason"] = f"Snapshot failed ({type(error).__name__})"
    if not args.prune:
        save(STATUS, json.dumps(status).encode())
    print(json.dumps(status))
    if status["state"] != "received":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
