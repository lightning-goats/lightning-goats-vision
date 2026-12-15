"""Isolated, loopback-only HTTP transport for complete overlay snapshots."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
import uuid

from vision_control import OverlayGate


ROOT = Path(__file__).resolve().parent
MAX_SNAPSHOT = 16 * 1024
ASSETS = {"/overlay.js": ("overlay.js", "text/javascript"),
          "/transport.js": ("transport.js", "text/javascript"),
          "/overlay.css": ("overlay.css", "text/css")}


def synthetic_snapshot(epoch, epoch_ms, seq, elapsed, *, scores=False):
    from dashboard import replay

    frame = replay(int(elapsed * 5))
    packet = {"version": 1, "epoch": epoch, "epoch_ms": epoch_ms, "seq": seq,
            "frame_ms": epoch_ms + int(elapsed * 1000),
            "expires_ms": epoch_ms + int(elapsed * 1000) + 650,
            "reserved": [[0.7 * abs(elapsed % 6 - 3) / 3, 0.35, 0.3, 0.20]],
            "simulated": True, "tracks": [
                {"id": str(track["id"]), "name": track["name"],
                 "box": [track["x"] - 0.045, track["y"] - 0.06, 0.09, 0.12]}
                for track in frame["tracks"] if track["name"]]}
    if scores:
        for track in packet["tracks"]:
            track["goat_id"] = track["name"].lower()
        revision = int(elapsed // 5)
        generated = epoch_ms + revision * 5000
        packet["scores"] = {
            "version": 1, "revision": revision, "generated_ms": generated,
            "expires_ms": generated + 5000, "start_ms": epoch_ms,
            "sats": {"nova": 1250 + revision, "cosmo": 0, "newton": None,
                     "rowan": 9876, "dexter": 345},
        }
    return packet


def read_snapshot(path):
    if path is None:
        return b""
    try:
        with path.open("rb") as source:
            data = source.read(MAX_SNAPSHOT + 1)
        if len(data) <= MAX_SNAPSHOT:
            packet = json.loads(data)
            if isinstance(packet, dict) and packet.get("simulated") is False:
                return data
    except (OSError, ValueError, RecursionError):
        pass
    return b""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8793)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="Enable only the private synthetic preview")
    modes.add_argument("--snapshot-file", type=Path, help="Read an atomically replaced real snapshot")
    parser.add_argument("--demo-scores", action="store_true", help="Add synthetic totals to --demo")
    parser.add_argument("--geometry", type=Path, help="Local crop, scene transform and reserved rectangles")
    args = parser.parse_args()
    if args.demo_scores and not args.demo:
        parser.error("--demo-scores requires --demo")
    gate = OverlayGate()
    epoch = uuid.uuid4().hex
    epoch_ms = time.time_ns() // 1_000_000
    started = time.monotonic()
    geometry = args.geometry.read_bytes() if args.geometry else (ROOT / "overlay_geometry.example.json").read_bytes()
    if len(geometry) > MAX_SNAPSHOT:
        parser.error("Geometry exceeds the size limit")
    json.loads(geometry)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{args.port}":
                self.send_error(403)
                return
            path = self.path
            mime = "application/json"
            if path == "/" or (path == "/preview" and args.demo):
                body = (ROOT / "overlay_static" / "index.html").read_bytes()
                mime = "text/html"
            elif path in ASSETS:
                name, mime = ASSETS[path]
                body = (ROOT / "overlay_static" / name).read_bytes()
            elif path == "/geometry":
                body = geometry
            elif path == "/snapshot":
                body = read_snapshot(args.snapshot_file) if gate.allows_output() else b""
            elif path == "/preview-snapshot" and args.demo:
                elapsed = time.monotonic() - started
                body = (json.dumps(synthetic_snapshot(epoch, epoch_ms, int(elapsed * 10), elapsed, scores=args.demo_scores)).encode()
                        if gate.allows_output() else b"")
            else:
                self.send_error(404)
                return
            self.send_response(200 if body else 204)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        args.port = server.server_port
        print(f"Overlay http://127.0.0.1:{args.port}/" + ("preview" if args.demo else ""), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
