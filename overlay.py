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


def real_packet(packet):
    """Allow only bounded name and geometry metadata on the broadcast route."""
    from recognition import NAMES
    fields = {"version","epoch","epoch_ms","seq","frame_ms","expires_ms","simulated","reserved","tracks"}
    def token(value):
        return isinstance(value,str) and 0<len(value)<=64
    def rectangle(value):
        return (isinstance(value,list) and len(value)==4
                and all(type(n) in (int,float) and 0<=n<=1 for n in value)
                and value[2]>0 and value[3]>0 and value[0]+value[2]<=1.000001
                and value[1]+value[3]<=1.000001)
    if not isinstance(packet,dict) or packet.get("simulated") is not False or set(packet)-fields:
        return False
    tracks = packet.get("tracks")
    zones = packet.get("reserved",[])
    if (not isinstance(tracks,list) or len(tracks)>5 or not isinstance(zones,list) or len(zones)>16
            or not all(map(rectangle,zones))):
        return False
    if tracks and fields-{"reserved"}-packet.keys():
        return False
    if "epoch" in packet and not token(packet["epoch"]):
        return False
    for key in ("version","epoch_ms","seq","frame_ms","expires_ms"):
        if key in packet and (type(packet[key]) is not int or not 0<=packet[key]<2**53):
            return False
    ids,names=set(),set()
    for t in tracks:
        if (not isinstance(t,dict) or set(t)-{"id","name","box","goat_id"}
                or not token(t.get("id")) or t.get("name") not in NAMES or not rectangle(t.get("box"))
                or t["id"] in ids or t["name"] in names
                or ("goat_id" in t and t["goat_id"]!=t["name"].lower())):
            return False
        ids.add(t["id"])
        names.add(t["name"])
    return True


def read_snapshot(path, *, allow_names=None):
    if path is None:
        return b""
    try:
        with path.open("rb") as source:
            data = source.read(MAX_SNAPSHOT + 1)
        if len(data) <= MAX_SNAPSHOT:
            packet = json.loads(data)
            if real_packet(packet):
                if packet["tracks"] and allow_names is not None and not allow_names(packet["frame_ms"]):
                    return b""
                clean = json.dumps(packet,allow_nan=False).encode()
                return clean if len(clean)<=MAX_SNAPSHOT else b""
    except (OSError, ValueError, RecursionError):
        pass
    return b""


def main(*, mailbox=None, wake=True):
    parser = argparse.ArgumentParser()
    parser.add_argument("--websocket", action="store_true", help="Use optional same-origin WebSocket updates")
    parser.add_argument("--port", type=int, default=8793)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="Enable only the private synthetic preview")
    modes.add_argument("--training-replay",type=Path,help="Private simulated playback of a registered training sequence")
    modes.add_argument("--snapshot-file", type=Path, help="Read an atomically replaced real snapshot")
    parser.add_argument("--demo-scores", action="store_true", help="Add synthetic totals to --demo")
    parser.add_argument("--geometry", type=Path, help="Local crop, scene transform and reserved rectangles")
    parser.add_argument("--program-pin", type=Path, help="Private SHA-256 of the approved program UUID bytes")
    args = parser.parse_args()
    if mailbox is not None:
        if args.training_replay or args.snapshot_file or args.demo_scores:
            parser.error("Only one overlay producer can be active")
        if mailbox.simulated != args.demo or (not args.demo and not args.program_pin):
            parser.error("Simulations require --demo and real feeds require --program-pin")
    program = None
    if args.program_pin:
        if not args.snapshot_file and (mailbox is None or args.demo):
            parser.error("--program-pin requires a real producer")
        from program_guard import ProgramGuard
        program = ProgramGuard(args.program_pin.read_text().strip())
    if args.demo_scores and not args.demo:
        parser.error("--demo-scores requires --demo")
    rows = None
    if args.training_replay:
        import sequence_preview
        rows = sequence_preview.load(args.training_replay,ROOT)
        args.demo = True
    gate = OverlayGate()
    epoch = uuid.uuid4().hex
    epoch_ms = time.time_ns() // 1_000_000
    started = time.monotonic()
    geometry = args.geometry.read_bytes() if args.geometry else (ROOT / "overlay_geometry.example.json").read_bytes()
    if len(geometry) > MAX_SNAPSHOT:
        parser.error("Geometry exceeds the size limit")
    json.loads(geometry)

    if program:
        program.start()

    def allowed(frame_ms):
        return program is not None and program.allows(frame_ms)

    def resource(path):
        mime = "application/json"
        if path == "/" or (path == "/preview" and args.demo):
            body = (ROOT / "overlay_static" / "index.html").read_bytes()
            mime = "text/html"
        elif path in ASSETS:
            name, mime = ASSETS[path]
            body = (ROOT / "overlay_static" / name).read_bytes()
        elif path == "/geometry":
            body = geometry
        elif mailbox is not None and path == ("/preview-snapshot" if args.demo else "/snapshot"):
            body = mailbox.read() if gate.allows_output() else b""
            if body and not args.demo:
                packet = json.loads(body)
                if not real_packet(packet) or (packet["tracks"] and not allowed(packet["frame_ms"])):
                    body = b""
        elif path == "/snapshot":
            body = read_snapshot(args.snapshot_file, allow_names=allowed) if gate.allows_output() else b""
        elif path == "/preview-snapshot" and args.demo:
            elapsed = time.monotonic() - started
            body = b""
            if gate.allows_output():
                value = (sequence_preview.packet(rows,epoch,epoch_ms,int(elapsed*1000)) if rows else
                         synthetic_snapshot(epoch,epoch_ms,int(elapsed*10),elapsed,scores=args.demo_scores))
                body = json.dumps(value).encode()
        else:
            return 404, {}, b""
        return (200 if body else 204), {
            "Content-Type":mime, "Content-Length":str(len(body)), "Cache-Control":"no-store",
            "X-Content-Type-Options":"nosniff",
            "Content-Security-Policy":"default-src 'self'; object-src 'none'; connect-src 'self' ws://127.0.0.1:"+str(args.port)
        }, body

    if args.websocket:
        from overlay_socket import run
        def delay(body):
            return sequence_preview.next_delay(rows,epoch_ms,(time.monotonic()-started)*1000,body)
        options = {"updates":mailbox} if mailbox is not None and wake else {}
        return run(args,resource,delay if rows else None, program.closed if program else None, **options)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{args.port}":
                self.send_error(403)
                return
            status,headers,body = resource(self.path)
            self.send_response(status)
            for k,v in headers.items():
                self.send_header(k,v)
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
