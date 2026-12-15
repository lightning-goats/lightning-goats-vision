"""Build a private file-only placement proof from a reviewed recording frame."""

import argparse
from base64 import b64encode
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path

from dashboard import NAMES, ROOT, Store
from detect_recording import read_frame


def reviewed_tracks(samples, session, offset, size):
    tracks = []
    for sample in samples:
        meta = sample["provenance"]
        if (not sample["training_eligible"] or sample["label"] not in NAMES or
                meta["session"] != session or meta.get("offset_s") != offset):
            continue
        if tuple(meta["frame_size"]) != size:
            raise ValueError("Recording dimensions differ from the saved proposal")
        left, top, right, bottom = meta["box"]
        width, height = size
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Invalid saved proposal")
        tracks.append({"id": sample["id"], "name": sample["label"],
                       "box": [left / width, top / height, (right - left) / width, (bottom - top) / height]})
    if not tracks:
        raise ValueError("No named reviews for this frame and recording digest")
    if len({track["name"] for track in tracks}) != len(tracks):
        raise ValueError("Resolve conflicting names on this frame before previewing")
    return tracks


def build(frame, tracks, geometry):
    jpeg = BytesIO()
    frame.save(jpeg, format="JPEG", quality=93)
    picture = b64encode(jpeg.getvalue()).decode()
    renderer = (ROOT / "overlay_static" / "overlay.js").read_text()
    config = json.dumps(geometry, allow_nan=False).replace("<", "\\u003c")
    proposals = json.dumps(tracks, allow_nan=False).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Private placement proof · reviewed still</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  html, body {{ margin:0; background:#121212; }}
  main {{ position:relative; width:min(100vw, {frame.width}px); aspect-ratio:{frame.width}/{frame.height}; }}
  img, canvas {{ position:absolute; inset:0; width:100%; height:100%; }}
</style></head>
<body><main><img alt="Archived broadcast frame" src="data:image/jpeg;base64,{picture}">
<canvas aria-label="Reviewed label placement"></canvas></main>
<script>
{renderer}
if (location.protocol === "file:") {{
  geometry = {config};
  const reviewed = {proposals};
  const start = Date.now();
  let sequence = 0;
  function update() {{
    const now = Date.now();
    accept({{version:1, epoch:"reviewed-still", epoch_ms:start, seq:sequence++,
             frame_ms:now, expires_ms:now+650, simulated:true, reserved:[], tracks:reviewed}});
  }}
  update();
  setInterval(update, 200);
  requestAnimationFrame(draw);
}}
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config.example.json")
    parser.add_argument("--geometry", type=Path, default=ROOT / "overlay_geometry.example.json")
    parser.add_argument("--offset", type=float, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    store = Store(ROOT / config["database"], config)
    with args.recording.open("rb") as handle:
        session = file_digest(handle, "sha256").hexdigest()
    frame = read_frame(args.recording, args.offset)
    try:
        tracks = reviewed_tracks(store.crops.export()["samples"], session, args.offset, frame.size)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    geometry = json.loads(args.geometry.read_text())
    folder = ROOT / "local" / "composites"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / f"{session[:12]}-{args.offset:.3f}.html"
    path.write_text(build(frame, tracks, geometry))
    print(path)


if __name__ == "__main__":
    main()
