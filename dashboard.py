"""Local operator dashboard and isolated synthetic replay."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from functools import cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Network
import json
from pathlib import Path
import sqlite3
from threading import Thread
import time
from urllib.parse import parse_qs, urlsplit

from crop_queue import CropQueue, DEFAULT_QUOTA, DEFAULT_RESERVE, MAX_IMAGE, training_reviews
from identity import IdentityGate, Observation
from host_pressure import broadcast_state, cpu_state
from broadcast_window import public_stats
from budget_report import evidence, latest_report
import shadow_runtime
import scene_audit
import snapshot_archive
import vision_control

ROOT = Path(__file__).resolve().parent
NAMES = ("Cosmo", "Nova", "Newton", "Rowan", "Dexter")
LABELS = NAMES + ("Unknown", "Not a goat", "Defer")
FIXTURE = {"id": "synthetic-track-1-frame-0", "source": "synthetic",
           "session": "deterministic-replay-v1", "track": 1, "frame": 0}
STATIC = {"/watch": ("watch.html","text/html"), "/watch.js": ("watch.js","text/javascript"),
          "/clips": ("clips.html", "text/html"), "/clips.js": ("clips.js","text/javascript"),
          "/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/laptop": ("laptop.html", "text/html"), "/laptop.js": ("laptop.js", "text/javascript"),
          "/comparison.js": ("comparison.js", "text/javascript"),
          "/stills.js": ("stills.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


def utc_now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def shortcut_summary(store):
    """Project only aggregate training counts from the most recent offline audit."""
    path = store.path.parent/"shortcut-summary.json"
    try:
        if path.is_symlink() or path.stat().st_size > 32768:
            return None
        report = json.loads(path.read_text())
        def count(n):
            if type(n) is not int or not 0 <= n <= 256:
                raise ValueError("Invalid support")
            return n
        rows = []
        for name in NAMES:
            record = report["per_goat"][name]
            thirds = [count(record["thirds"].get(key,0)) for key in ("left","middle","right")]
            hours = [hour for hour in range(24) if count(record["hours"].get(str(hour),0))]
            rows.append({"name":name,"thirds":thirds,"hours":hours})
        with store.connect() as db:
            db.execute("BEGIN")
            current = training_reviews(db,NAMES,report.get("timezone","America/Denver"))
            newer = current is None or current != report.get("training_reviews")
        def comparison(row):
            n = row["comparisons"]
            if type(n) is not int or not 0<=n<=256*255:
                raise ValueError("Invalid comparison count")
            scores = [row[k] for k in ("grid","color","center")]
            if any((type(s) not in (int,float) or not 0<=s<=1) if n else s is not None for s in scores):
                raise ValueError("Invalid similarity fraction")
            return dict(comparisons=n,scores=scores)
        appearance = []
        if "appearance" in report:
            for band in ("near","apart","different_days"):
                entry = report["appearance"][band]
                total = comparison(entry["overall"])
                animals = [dict(name=name,**comparison(entry["per_goat"][name])) for name in NAMES]
                if total["comparisons"]!=sum(a["comparisons"] for a in animals):
                    raise ValueError("Inconsistent support")
                appearance.append(dict(band=band,overall=total,animals=animals))
        return {"version":report["dataset_version"][:8], "samples":count(report["samples"]),
                "days":count(report["days"]),"sessions":count(report["sessions"]),
                "newer_reviews":bool(newer),"rows":rows,"appearance":appearance}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, sqlite3.Error):
        return None


def training_summary(folder):
    counts = dict.fromkeys(("queued", "running", "paused", "cancelled", "failed", "completed"), 0)
    try:
        for path in folder.glob("*.json"):
            if path.is_symlink() or path.stat().st_size > 256*1024:
                return None
            state = json.loads(path.read_text())["state"]
            counts[state] += 1
        return counts
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None


def detector_comparison(folder):
    """Expose only counts for the latest completed private detector comparison."""
    try:
        newest = None
        for path in folder.glob("*.json"):
            if path.is_symlink() or path.stat().st_size > 256*1024:
                continue
            job = json.loads(path.read_text())
            if job.get("kind")!="goat-head" or job.get("state")!="completed":
                continue
            if newest is None or job["updated"]>newest["updated"]:
                newest = job
        if newest is None:
            return None
        def count(row,key):
            value = row[key]
            if type(value) is not int or value<0:
                raise ValueError("Invalid detector count")
            return value
        result = {"updated":datetime.fromisoformat(newest["updated"]).isoformat()}
        for layout in ("full","tiled"):
            data = newest["validation"][layout]
            pair = {k:count(data,k) for k in ("gained","lost","both","neither")}
            for side in ("baseline","candidate"):
                pair[side] = {k:count(data[side],k) for k in (
                    "frames","targets","hits","unmatched","small","small_hits","larger","larger_hits",
                    "group_hits","group_targets","empty","empty_flagged","possible_merges")}
                row = pair[side]
                checks = ("clear_hits","blocked_boxes","over_capacity")
                if any(k in data[side] for k in checks):
                    row.update({k:count(data[side],k) for k in checks})
                    if (row["clear_hits"]>row["hits"] or row["over_capacity"]>row["frames"]
                            or row["blocked_boxes"]>row["hits"]+row["unmatched"]-row["clear_hits"]
                            or row["blocked_boxes"]<row["hits"]-row["clear_hits"]):
                        raise ValueError("Inconsistent tracker counts")
                extra = ("overlap_hits","overlap_targets","disjoint_predictions")
                if any(k in data[side] for k in extra):
                    row.update({k:count(data[side],k) for k in extra})
                    if (row["overlap_hits"]>row["overlap_targets"] or row["overlap_hits"]>row["hits"]
                            or row["overlap_targets"]-row["overlap_hits"]>row["targets"]-row["hits"]
                            or row["disjoint_predictions"]>row["unmatched"]):
                        raise ValueError("Inconsistent overlap totals")
                if (row["hits"]!=pair["both"]+pair["lost" if side=="baseline" else "gained"]
                        or row["targets"]!=sum(pair[k] for k in ("gained","lost","both","neither"))
                        or row["targets"]!=row["small"]+row["larger"]
                        or row["hits"]!=row["small_hits"]+row["larger_hits"]):
                    raise ValueError("Inconsistent paired totals")
            if pair["baseline"].get("overlap_targets")!=pair["candidate"].get("overlap_targets"):
                raise ValueError("Different overlap cohorts")
            if ("clear_hits" in pair["baseline"]) != ("clear_hits" in pair["candidate"]):
                raise ValueError("Different tracker checks")
            result[layout] = pair
        return result
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return None


def inference_status(path):
    try:
        record = json.loads(path.read_text())
        when = datetime.fromisoformat(record["updated"])
        if record["backend"] != "cuda" or record["state"] not in (
                "waiting for OBS to close", "waiting for thermal headroom", "waiting for GPU headroom",
                "disabled", "paused", "queue empty", "processed", "import failed"):
            raise ValueError("Invalid importer state")
        return {"backend": "cuda", "state": record["state"], "updated": record["updated"],
                "stale": not 0 <= (datetime.now(UTC) - when).total_seconds() <= 1200,
                **{key: record[key] for key in ("inference_ms", "forward_ms", "proposals", "inserted",
                                                "cuda_convolutions", "sampled_vram_mib")
                   if type(record.get(key)) is int}}
    except (OSError, ValueError, TypeError, KeyError):
        return {"backend": "cuda", "state": "unavailable"}


def camera_status(path):
    if not path.exists():
        return {"state": "unavailable"}
    try:
        record = json.loads(path.read_text())
        inventory = {key: record[key] for key in ("snapshot_count", "used_bytes", "quota_bytes",
                                                   "days", "expired_crops", "expired_snapshots",
                                                   "reviewed_count", "reviewed_bytes", "reviewed_soon",
                                                   "reviewed_days", "extended_count", "extended_bytes",
                                                   "extended_cap", "reviewed_overflow", "earliest_expiry")
                     if key in record and type(record[key]) is int}
        if record["state"] == "deferred":
            return inventory | {"state": "deferred", "reason": record["reason"], "updated": record["updated"]}
        if record["state"] != "received":
            return inventory | {"state": record["state"], "updated": record["updated"]}
        public_fields = ("channel", "width", "height", "received_utc", "elapsed_ms", "preview")
        received = datetime.fromisoformat(record["received_utc"])
        age = (datetime.now(UTC) - received).total_seconds()
        return inventory | {"state": "received" if 0 <= age <= 1200 else "stale",
                **{field: record[field] for field in public_fields if field in record}}
    except (OSError, TypeError, ValueError, KeyError):
        return {"state": "unavailable"}


def fixture_frame(tick):
    phase = tick % 100
    if 85 <= phase < 95:
        return {"status": "disconnected", "tick": tick, "tracks": []}
    if 65 <= phase < 75:
        return {"status": "missing data", "tick": tick, "tracks": []}
    progress = 1 - abs(phase / 50 - 1)
    tracks = []
    for index, name in enumerate(NAMES):
        x = 0.13 + progress * 0.74 if index == 0 else (
            0.87 - progress * 0.74 if index == 1 else 0.20 + (index - 2) * 0.28)
        crossing = index < 2 and abs(x - 0.5) < 0.12
        tracks.append({"id": index + 1, "x": x, "y": 0.38 if index < 2 else 0.72,
                       "name": None if crossing else name,
                       "reason": "synthetic crossing" if crossing else None})
    return {"status": "replay", "tick": tick, "tracks": tracks}


@cache
def gated_cycle():
    gate = IdentityGate(NAMES)
    frames = []
    for phase in range(100):
        frame = fixture_frame(phase)
        observations = [Observation(track["id"], {track["name"]: 0.97} if track["name"] else {},
                                    obstructed=track["reason"] is not None)
                        for track in frame["tracks"]]
        approved = gate.update("synthetic", phase, observations)
        frames.append(frame | {"tracks": [
            track | {"name": approved.get(track["id"]),
                     "reason": None if track["id"] in approved else
                     track["reason"] or "gathering fresh evidence"}
            for track in frame["tracks"]]})
    return tuple(frames)


def replay(tick):
    frame = gated_cycle()[tick % 100]
    return frame | {"tick": tick, "tracks": [dict(track) for track in frame["tracks"]]}


class Store:
    def __init__(self, path, config=None):
        self.path = Path(path)
        self.config = config or {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS review (
                    id INTEGER PRIMARY KEY CHECK (id = 1), label TEXT,
                    revision INTEGER NOT NULL, updated TEXT
                );
                INSERT OR IGNORE INTO review VALUES (1, NULL, 0, NULL);
                CREATE TABLE IF NOT EXISTS history (
                    revision INTEGER PRIMARY KEY, label TEXT NOT NULL, updated TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS review_events (
                    revision INTEGER PRIMARY KEY, label TEXT, updated TEXT NOT NULL
                );
                INSERT OR IGNORE INTO review_events SELECT revision, label, updated FROM history;
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, report TEXT NOT NULL
                );
            """)
            for report in json.loads((ROOT / "experiments.json").read_text()):
                db.execute("INSERT OR IGNORE INTO experiments VALUES (?, ?)",
                           (report["id"], json.dumps(report)))

        import clip_review
        with self.connect() as db:
            db.executescript(clip_review.SCHEMA)
        self.crops = CropQueue(self.connect, self.path, LABELS)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def review(self):
        with self.connect() as db:
            return dict(db.execute("SELECT label, revision, updated FROM review").fetchone())

    def label(self, label, revision, *, undo=False):
        if type(revision) is not int or revision < 0 or (not undo and label not in LABELS):
            raise ValueError("Invalid label or revision")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = dict(db.execute("SELECT label, revision, updated FROM review").fetchone())
            if current["revision"] != revision:
                return False, current
            if undo:
                if revision == 0:
                    raise ValueError("No edit to undo")
                previous = db.execute(
                    "SELECT label FROM review_events WHERE revision = ?", (revision - 1,)
                ).fetchone()
                label = previous["label"] if previous else None
            updated = utc_now()
            db.execute("UPDATE review SET label = ?, revision = ?, updated = ? WHERE id = 1",
                       (label, revision + 1, updated))
            db.execute("INSERT INTO review_events VALUES (?, ?, ?)", (revision + 1, label, updated))
            current = {"label": label, "revision": revision + 1, "updated": updated}
        return True, current

    def export_fixture(self):
        review = self.review()
        manifest = {"schema": 1, "kind": "synthetic-review", "training_eligible": False,
                    "samples": [FIXTURE | review] if review["label"] not in (None, "Defer") else []}
        digest = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        return manifest | {"dataset_version": digest}

    def import_recognition(self, run):
        split = "holdout" if "holdout" in run else "validation"
        evaluation = run[split]
        evaluation_set = run[split + "_set"]
        model = run["model_sha256"]
        report_id = "recognition-" + sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()[:20]
        thresholds = run["artifact"]["config"]
        summary = f"similarity {thresholds['minimum_similarity']:g} · margin {thresholds['margin']:g}"
        report = {
            "id": report_id, "title": f"Centroid baseline · {split} · {summary} · {model[:10]}",
            "status": "synthetic measurement" if run["synthetic"] else "offline measurement",
            "timestamp": run["timestamp"], "recipe": "python3 recognition.py " +
                      ("--final" if split == "holdout" else "--validation-only") + " MANIFEST EMBEDDINGS CONFIG",
            "revision": run["revision"],
            "input": f"Manifest {run['dataset_manifest'][:12]} · {split} {evaluation_set[:12]}",
            "result": f"{evaluation['failure_count']} errors or abstentions on named goats and false names on unknowns",
            "decision": "Stored for review. Model promotion is a separate operation.",
            "next": "Compare held-out support, coverage and precision, then inspect individual failures.",
            "recognition": {**evaluation, "split": split, "evaluation_set": evaluation_set,
                            "synthetic": run["synthetic"], "model_sha256": model},
        }
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?, ?)", (report_id, json.dumps(report)))
        return report_id

    def experiments(self, experiment_id=None):
        with self.connect() as db:
            if experiment_id is not None:
                row = db.execute("SELECT report FROM experiments WHERE id = ?",
                                 (experiment_id,)).fetchone()
                return json.loads(row[0]) if row else None
            return [json.loads(row[0]) for row in db.execute(
                "SELECT report FROM experiments ORDER BY id")]


def dispatch(store, method, target, body=b"", tick=0):
    url = urlsplit(target)
    path = url.path
    if path=="/api/clips" or path.startswith("/api/clips/"):
        import clip_review
        return clip_review.dispatch(store,method,path,body)
    if method == "GET" and path == "/api/shadow":
        if not vision_control.collection_allowed():
            return json_response(200, {"mode": "disabled"})
        return json_response(200, shadow_runtime.read(store.path.parent / "shadow-status.json"))
    if method == "GET" and path == "/api/broadcast":
        return json_response(200, public_stats(store.path.parent / "obs-counters.json"))
    if method == "GET" and path == "/api/observation":
        return json_response(200, evidence(store,latest_report(store.path.parent)))
    if method == "GET" and path == "/api/stills":
        try:
            offset = int(parse_qs(url.query).get("offset", ["0"])[0])
            mode = parse_qs(url.query).get("mode", ["all"])[0]
            return json_response(200, snapshot_archive.review_listing(store, offset, mode))
        except (OSError, TypeError, ValueError, AttributeError):
            return json_response(400, {"error": "Still index unavailable"})
    if method in ("POST", "GET") and path.startswith("/api/stills/"):
        if not snapshot_archive.image_lock.acquire(blocking=False):
            return json_response(503, {"error": "Image processing busy. Try again."})
        try:
            name = path.removeprefix("/api/stills/")
            if name.endswith("/scene"):
                edit = json.loads(body) if method == "POST" else None
                if method == "POST" and not isinstance(edit, dict):
                    raise ValueError("Invalid scene")
                return json_response(*snapshot_archive.scene(store, name[:-6], edit))
            if method == "GET":
                return 200, "image/jpeg", snapshot_archive.review_image(store, name)
            selection = json.loads(body)
            if not isinstance(selection, dict) or set(selection) - {"conditions"} not in (
                    {"box"}, {"scene_revision", "scene_number"}):
                raise ValueError("Invalid crop request")
            return json_response(200, snapshot_archive.review_image(store, name, selection))
        except snapshot_archive.SceneChanged:
            return json_response(409, {"error":"Scene changed. Reload before choosing a saved box."})
        except ImportError:
            return json_response(503, {"error": "Install Pillow for archived image review"})
        except OSError:
            return json_response(404, {"error": "Still unavailable. Reload the list."})
        except (TypeError, KeyError, AttributeError, ValueError) as error:
            message = str(error) if str(error) in (
                "Crop collection storage limit reached", "Select at least twelve source pixels per side",
                "Crop already exists on another frame") else "Invalid selection or unavailable image"
            return json_response(400, {"error": message})
        finally:
            snapshot_archive.image_lock.release()
    if method == "GET" and path == "/api/camera":
        control = vision_control.state()
        return json_response(200, camera_status(store.path.parent / "instar-status.json") | {
            "obs": broadcast_state(),
            "inference": inference_status(store.path.parent / "inference-status.json"),
            "cpu": cpu_state(), "collection": control["mode"], "control_updated": control["updated"]})
    if method == "GET" and path == "/api/camera/preview":
        folder = store.path.parent
        capture = camera_status(folder / "instar-status.json")
        if capture.get("state") == "received" and capture.get("preview"):
            try:
                with (folder / "recordings/instar/latest-preview.jpg").open("rb") as image:
                    data = image.read(512 * 1024 + 1)
                if len(data) <= 512 * 1024 and sha256(data).hexdigest() == capture["preview"]:
                    return 200, "image/jpeg", data
            except OSError:
                pass
        return json_response(404, {"error": "Fresh snapshot unavailable"})
    if method == "GET" and path == "/api/detector-support":
        from detector_dataset import scene_support
        try:
            return json_response(200, scene_support(store))
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
            return json_response(503, {"error": "Scene counts unavailable. Check recording roles and retention."})
    if method == "GET" and path == "/api/dataset":
        return json_response(200, store.crops.summary(
            NAMES, store.config.get("crop_quota_bytes", DEFAULT_QUOTA),
            store.config.get("reserve_bytes", DEFAULT_RESERVE)) |
            {"training": training_summary(store.path.parent / "training"), "scenes": scene_audit.summary(store),
             "detector_validation": detector_comparison(store.path.parent / "training"),
             "shortcuts": shortcut_summary(store)})
    if method == "POST" and path == "/api/duplicate":
        try:
            return json_response(*store.crops.choose_duplicate(json.loads(body),utc_now()))
        except (ValueError,KeyError,TypeError,AttributeError):
            return json_response(400,{"error":"Invalid duplicate decision"})
    if method == "GET" and path == "/api/crops":
        query = parse_qs(url.query)
        try:
            return json_response(200, store.crops.page(
                query.get("status", [None])[0], int(query.get("offset", ["0"])[0]),
                query.get("identity", [None])[0], query.get("source", [None])[0],
                query.get("score", [None])[0], query.get("split", [None])[0]))
        except ValueError:
            return json_response(400, {"error": "Invalid queue filter"})
    if path.startswith("/api/crops/"):
        crop_id = path.removeprefix("/api/crops/")
        if crop_id.endswith("/segment"):
            crop_id = crop_id.removesuffix("/segment")
            if method == "GET":
                segment = store.crops.segment(crop_id)
                if segment:
                    return json_response(200, segment)
                return json_response(404, {"error": "Crop unavailable"})
            if method == "POST":
                try:
                    status, result = store.crops.change_segment(crop_id, json.loads(body), utc_now())
                    return json_response(status, result)
                except (ValueError, KeyError, TypeError, AttributeError):
                    return json_response(400, {"error": "Invalid segment edit"})
        if method == "GET":
            if crop_id.endswith(("/image", "/context")):
                crop_id, kind = crop_id.rsplit("/", 1)
                image = store.crops.image(crop_id, context=kind == "context")
                if image is not None:
                    return 200, "image/png", image
            else:
                item = store.crops.review(crop_id)
                if item:
                    return json_response(200, item)
        if method == "POST":
            try:
                data = json.loads(body)
                status, result = store.crops.edit(crop_id, data.get("label"), data["revision"],
                                                  utc_now(), data.get("action") == "undo")
                return json_response(status, result)
            except (ValueError, KeyError, TypeError, AttributeError):
                return json_response(400, {"error": "Invalid crop edit"})
    if method == "GET":
        if path in STATIC:
            filename, mime = STATIC[path]
            return 200, mime, (ROOT / "static" / filename).read_bytes()
        if path == "/api/preview":
            return json_response(200, replay(tick))
        if path == "/api/review":
            return json_response(200, store.review())
        if path == "/api/review/export":
            return json_response(200, store.export_fixture())
        if path == "/api/project":
            return json_response(200, json.loads((ROOT / "project.json").read_text()))
        if path == "/api/experiments":
            return json_response(200, store.experiments())
        if path.startswith("/api/experiments/"):
            report = store.experiments(path.removeprefix("/api/experiments/"))
            if report:
                return json_response(200, report)
    if method == "POST" and path == "/api/review":
        try:
            data = json.loads(body)
            if data.get("action") == "undo":
                saved, current = store.label(None, data["revision"], undo=True)
            else:
                saved, current = store.label(data["label"], data["revision"])
        except (ValueError, TypeError, KeyError, AttributeError):
            return json_response(400, {"error": "Invalid edit"})
        return json_response(200 if saved else 409, current)
    return json_response(404, {"error": "Page unavailable"})


def json_response(status, data):
    return status, "application/json", json.dumps(data).encode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.example.json")
    parser.add_argument("--export-fixture", action="store_true",
                        help="Print the synthetic review manifest without starting the server")
    parser.add_argument("--import-crop", nargs=2, metavar=("PNG", "PROVENANCE_JSON"))
    parser.add_argument("--export-crops", action="store_true")
    parser.add_argument("--import-recognition", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    store = Store(ROOT / config["database"], config)
    if args.export_fixture:
        print(json.dumps(store.export_fixture(), indent=2))
        return
    if args.import_crop:
        image, metadata = map(Path, args.import_crop)
        try:
            with image.open("rb") as file:
                data = file.read(MAX_IMAGE + 1)
            crop_id, inserted = store.crops.add(data, json.loads(metadata.read_text()),
                                               config.get("crop_quota_bytes", DEFAULT_QUOTA),
                                               config.get("reserve_bytes", DEFAULT_RESERVE))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            parser.error(str(exc))
        print(json.dumps({"id": crop_id, "inserted": inserted}))
        return
    if args.export_crops:
        print(json.dumps(store.crops.export(), indent=2))
        return
    if args.import_recognition:
        try:
            print(store.import_recognition(json.loads(args.import_recognition.read_text())))
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
            parser.error(str(exc))
        return
    started = time.monotonic()
    port = config["port"]
    lan = config.get("lan")
    lan_address = IPv4Address(lan["bind"]) if lan else None
    lan_network = IPv4Network(lan["network"]) if lan else None
    if lan and (lan_address not in lan_network or lan_address.is_loopback):
        parser.error("lan.bind must be a non-loopback IPv4 address in lan.network")
    loopback_hosts = {f"127.0.0.1:{p}" for p in config.get("browser_ports", [port, 8791])}
    lan_host = f"{lan_address}:{port}"

    class Handler(BaseHTTPRequestHandler):
        def stream_replay(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.connection.settimeout(3)
            try:
                self.wfile.write(b"retry: 1500\n\n")
                while True:
                    elapsed = time.monotonic() - started
                    tick = int(elapsed * 5)
                    frame = replay(tick)
                    frame["generated_ms"] = round(time.time() * 1000)
                    self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(max(0, started + (tick + 1) / 5 - time.monotonic()))
            except (ConnectionError, TimeoutError):
                return

        def respond(self):
            peer = IPv4Address(self.client_address[0])
            host = self.headers.get("Host")
            origin = self.headers.get("Origin")
            on_loopback = self.server.server_address[0] == "127.0.0.1"
            if on_loopback:
                allowed = peer.is_loopback and host in loopback_hosts
            else:
                allowed = peer in lan_network and host == lan_host
            if not allowed or (origin and origin != f"http://{host}"):
                self.send_error(403)
                return
            if self.command == "GET" and self.path == "/api/events":
                self.stream_replay()
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = -1
            if not 0 <= size <= 2048:
                self.send_error(400)
                return
            if self.command == "POST" and (origin != f"http://{host}" or
                                            self.headers.get_content_type() != "application/json"):
                self.send_error(403)
                return
            status, mime, data = dispatch(
                store, self.command, self.path,
                self.rfile.read(size), int((time.monotonic() - started) * 5),
            )
            self.send_response(status)
            self.send_header("Content-Type", mime if mime.startswith("image/") else f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        do_GET = respond
        do_POST = respond

        def log_message(self, format, *args):
            pass

    with ExitStack() as stack:
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", port), Handler))
        if lan:
            lan_server = stack.enter_context(ThreadingHTTPServer((str(lan_address), port), Handler))
            lan_thread = Thread(target=lan_server.serve_forever, daemon=True)
            lan_thread.start()
            stack.callback(lan_thread.join)
            stack.callback(lan_server.shutdown)
            print(f"Dashboard http://{lan_host}/ ({lan_network})", flush=True)
        print(f"Dashboard http://127.0.0.1:{port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
