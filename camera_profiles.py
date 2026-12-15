"""Read the configured INSTAR video profile description. Never request playback."""

import argparse
from datetime import datetime, UTC
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import time

from vision_control import collection_allowed

PROFILES = (11, 12, 13)
ROOT = Path(__file__).resolve().parent


def endpoint(config, channel):
    from instar import PRIVATE_LANS
    host = IPv4Address(config["host"])
    port = config.get("rtsp_port", 554)
    if not any(host in network for network in PRIVATE_LANS):
        raise ValueError("Expected configured private camera")
    if type(port) is not int or not 1 <= port <= 65535 or channel not in PROFILES:
        raise ValueError("Invalid configured camera profile")
    return f"rtsp://{host}:{port}/livestream/{channel}"


def account(config, path):
    if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_uid != os.getuid():
        raise ValueError("Camera account unavailable")
    with path.open("rb") as src:
        password = src.read(1025)
    if not 0 < len(password) <= 1024 or not config.get("user"):
        raise ValueError("Camera account unavailable")
    return config["user"].encode(), password


def video_fields(sdp):
    result = {"codec": None, "width": None, "height": None, "fps": None}
    video = False
    for line in sdp.splitlines():
        if line.startswith("m="):
            if video:
                break
            video = line.startswith("m=video ")
        if not video:
            continue
        mapping = re.fullmatch(r"a=rtpmap:\d+ (H264|H265|HEVC|JPEG)/\d+", line.strip(), re.I)
        size = re.fullmatch(r"a=framesize:\d+ (\d{1,5})[-x](\d{1,5})", line.strip())
        rate = re.fullmatch(r"a=framerate:(\d{1,3}(?:\.\d{1,6})?)", line.strip())
        if mapping:
            result["codec"] = mapping[1].upper()
        if size:
            result.update(width=int(size[1]), height=int(size[2]))
        if rate:
            result["fps"] = float(rate[1])
    if not video:
        raise ValueError("Missing video description")
    return result


def describe(channel):
    import pycurl
    from instar import SETTINGS, PASSWORD
    if not collection_allowed():
        raise RuntimeError("Vision disabled")
    config = json.loads(SETTINGS.read_text())
    url = endpoint(config, channel)
    user, password = account(config, PASSWORD)
    body = bytearray()

    def write(chunk):
        if len(body) + len(chunk) > 65536:
            return 0
        body.extend(chunk)
        return len(chunk)

    client = pycurl.Curl()
    try:
        for option, value in (
                (pycurl.PROXY, ""), (pycurl.FOLLOWLOCATION, 0), (pycurl.URL, url),
                (pycurl.OPT_RTSP_STREAM_URI, url), (pycurl.OPT_RTSP_REQUEST, pycurl.RTSPREQ_DESCRIBE),
                (pycurl.HTTPAUTH, pycurl.HTTPAUTH_DIGEST | pycurl.HTTPAUTH_BASIC),
                (pycurl.USERNAME, user), (pycurl.PASSWORD, password), (pycurl.CONNECTTIMEOUT, 3),
                (pycurl.TIMEOUT, 5), (pycurl.WRITEFUNCTION, write)):
            client.setopt(option, value)
        start = time.monotonic()
        if not collection_allowed():
            raise RuntimeError("Vision disabled")
        client.perform()
        status = client.getinfo(pycurl.RESPONSE_CODE)
        if status != 200:
            raise RuntimeError(f"Description unavailable, status {status}")
        return {"channel": channel, "timestamp": datetime.now(UTC).isoformat(),
                "elapsed_ms": round(1000*(time.monotonic()-start)), "operation": "DESCRIBE",
                **video_fields(body.decode("ascii", errors="replace"))}
    except pycurl.error as error:
        raise RuntimeError(f"Description unavailable, transport code {error.args[0]}") from None
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", type=int, choices=PROFILES)
    args = parser.parse_args()
    try:
        print(json.dumps(describe(args.channel)))
    except RuntimeError as error:
        raise SystemExit(str(error))
    except (ValueError, OSError, KeyError, TypeError):
        raise SystemExit("Camera description or local settings unavailable")
