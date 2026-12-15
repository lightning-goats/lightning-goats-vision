"""Dell-only geometry survey of enabled layers on the current OBS program scene."""

import argparse
import json
import math
from pathlib import Path
import time

from obs_stats import connection, read

FIELDS = ("sourceWidth", "sourceHeight", "width", "height", "positionX", "positionY",
          "boundsWidth", "boundsHeight", "scaleX", "scaleY", "rotation", "alignment",
          "boundsAlignment", "cropLeft", "cropTop", "cropRight", "cropBottom")
KINDS = ("ffmpeg_source", "vlc_source", "browser_source", "image_source", "color_source_v3")
BOUNDS = ("OBS_BOUNDS_NONE", "OBS_BOUNDS_STRETCH", "OBS_BOUNDS_SCALE_INNER",
          "OBS_BOUNDS_SCALE_OUTER", "OBS_BOUNDS_SCALE_TO_WIDTH", "OBS_BOUNDS_SCALE_TO_HEIGHT",
          "OBS_BOUNDS_MAX_ONLY")


def layer(item):
    if item.get("sceneItemEnabled") is not True:
        return None
    transform = item["sceneItemTransform"]
    data = {k: transform[k] for k in FIELDS if type(transform.get(k)) in (int, float)
            and math.isfinite(transform[k])}
    if not data.get("sourceWidth") or not data.get("sourceHeight"):
        return None
    kind = item.get("inputKind")
    data["kind"] = kind if kind in KINDS else "other"
    bounds = transform.get("boundsType")
    data["bounds"] = bounds if bounds in BOUNDS else "other"
    return data


def survey(ws):
    scene = read(ws, "GetCurrentProgramScene")["sceneUuid"]
    settings = read(ws, "GetVideoSettings")
    identifier = str(time.monotonic_ns())
    ws.send(json.dumps({"op": 6, "d": {"requestType": "GetSceneItemList", "requestId": identifier,
                                      "requestData": {"sceneUuid": scene}}}))
    response = json.loads(ws.recv(timeout=3))
    data = response["d"]
    if (response["op"] != 7 or data["requestId"] != identifier or data["requestType"] != "GetSceneItemList"
            or data["requestStatus"]["result"] is not True
            or read(ws, "GetCurrentProgramScene")["sceneUuid"] != scene):
        raise ValueError("No stable program scene available")
    layers = [layer(item) for item in data["responseData"]["sceneItems"]]
    return {"canvas": [settings["baseWidth"], settings["baseHeight"]],
            "output": [settings["outputWidth"], settings["outputHeight"]],
            "layers": [item for item in layers if item is not None]}


def geometry(report):
    """Only derive a preview transform for an unambiguous full-canvas media layer."""
    media = [item for item in report["layers"] if item["kind"] in ("ffmpeg_source", "vlc_source")]
    if len(media) != 1:
        raise ValueError("Expected one enabled video layer")
    item = media[0]
    if (report["canvas"] != report["output"] or report["output"] != [1920, 1080]
            or item["bounds"] != "OBS_BOUNDS_NONE" or item["alignment"] != 5
            or [item["width"], item["height"]] != report["canvas"]
            or item["scaleX"] <= 0 or item["scaleY"] <= 0
            or any(item[k] != 0 for k in ("positionX", "positionY", "rotation", "cropLeft", "cropTop",
                                         "cropRight", "cropBottom"))):
        raise ValueError("Manual transform measurement required")
    reserved = json.loads(Path(__file__).with_name("overlay_geometry.example.json").read_text())["reserved"]
    return {"crop": [0, 0, 1, 1], "scene": [0, 0, 1, 1], "mirror": False, "reserved": reserved}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-geometry", action="store_true", help="Use provisional reserved regions")
    args = parser.parse_args()
    with connection() as socket:
        measured = survey(socket)
    print(json.dumps(geometry(measured) if args.preview_geometry else measured, indent=2))
