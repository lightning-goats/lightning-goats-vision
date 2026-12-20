"""Sample read-only counters from the Dell's already-running local OBS WebSocket."""

from base64 import b64encode
from collections import deque
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

from broadcast_window import latest
from host_pressure import obs_running
from vision_control import collection_allowed

CONFIG = (Path.home() / "snap/obs-studio/common/.config/obs-studio/plugin_config/obs-websocket/config.json")
PROGRAM_EVENTS = 2 | 4 | 16  # OBS WebSocket v5 Config, Scenes, Transitions
READS = ("GetStats", "GetStreamStatus", "GetCurrentProgramScene", "GetVideoSettings")
STATUS = Path(__file__).resolve().parent / "local/obs-counters.json"


def encoded(value):
    return b64encode(sha256(value.encode()).digest()).decode()


def identify(ws, password, *, scene_events=False):
    hello = json.loads(ws.recv(timeout=3))
    if hello["op"] != 0 or hello["d"]["rpcVersion"] != 1:
        raise ValueError("Unexpected OBS protocol")
    auth = hello["d"]["authentication"]
    response = encoded(encoded(password + auth["salt"]) + auth["challenge"])
    ws.send(json.dumps({"op": 1, "d": {"rpcVersion": 1, "authentication": response,
                                      "eventSubscriptions": PROGRAM_EVENTS if scene_events else 0}}))
    answer = json.loads(ws.recv(timeout=3))
    if answer["op"] != 2 or answer["d"]["negotiatedRpcVersion"] != 1:
        raise ValueError("OBS identification failed")


@contextmanager
def connection(*, scene_events=False):
    from websockets.sync.client import connect
    config = json.loads(CONFIG.read_text())
    if (config.get("server_enabled") is not True or config.get("auth_required") is not True
            or config.get("server_port") != 4455 or not config.get("server_password")):
        raise RuntimeError("Expected existing authenticated local OBS statistics endpoint")
    with connect("ws://127.0.0.1:4455", proxy=None, open_timeout=3, close_timeout=1,
                 compression=None, max_size=65536) as ws:
        identify(ws, config["server_password"], scene_events=scene_events)
        del config
        yield ws


def read(ws, name):
    if name not in READS:
        raise ValueError("Only fixed statistics and scene checks are supported")
    identifier = str(time.monotonic_ns())
    ws.send(json.dumps({"op": 6, "d": {"requestType": name, "requestId": identifier}}))
    response = json.loads(ws.recv(timeout=3))
    data = response["d"]
    if (response["op"] != 7 or data["requestId"] != identifier or data["requestType"] != name
            or data["requestStatus"]["result"] is not True):
        raise RuntimeError("Unexpected OBS response")
    return data["responseData"]


def sample(ws):
    stats = read(ws, "GetStats")
    stream = read(ws, "GetStreamStatus")
    scene = read(ws, "GetCurrentProgramScene")["sceneUuid"]
    video = read(ws, "GetVideoSettings")
    return {"utc": datetime.now(UTC).isoformat(), "settings_id": encoded(json.dumps([scene,video],sort_keys=True)),
            "active": stream["outputActive"], "reconnecting": stream["outputReconnecting"],
            "duration_ms": stream["outputDuration"], "fps": stats["activeFps"],
            "render_ms": stats["averageFrameRenderTime"],
            "rendering_missed": stats["renderSkippedFrames"], "rendering_total": stats["renderTotalFrames"],
            "encoding_skipped": stats["outputSkippedFrames"], "encoding_total": stats["outputTotalFrames"],
            "network_dropped": stream["outputSkippedFrames"], "network_total": stream["outputTotalFrames"]}


def publish(data, path=STATUS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(data, out, allow_nan=False)
            out.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def watch():
    from websockets.exceptions import WebSocketException
    delay = 30
    while True:
        wait = 10
        if not collection_allowed():
            state = "disabled"
        elif not obs_running():
            state = "offline"
        else:
            rows = deque(maxlen=13)
            try:
                with connection() as ws:
                    while collection_allowed() and obs_running():
                        rows.append(sample(ws))
                        publish(latest(rows))
                        delay = 30
                        time.sleep(5)
                continue
            except (WebSocketException, RuntimeError, OSError, ValueError, KeyError, TypeError):
                # Keep protocol errors, responses and configuration out of the journal.
                state = "unavailable"
                wait = delay
                delay = min(delay * 2, 600)
        publish({"state": state, "updated": datetime.now(UTC).isoformat()})
        time.sleep(wait)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    if parser.parse_args().watch:
        watch()
    else:
        with connection() as socket:
            print(json.dumps(sample(socket)))
