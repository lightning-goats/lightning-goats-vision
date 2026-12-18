"""Dell-only controls for reviewed identity and detector jobs. Never promotes a model."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from uuid import uuid4

from dashboard import ROOT, Store, utc_now
from host_pressure import obs_running
from fit_guard import FitGuard, reserve_reader
from recognition import NAMES, digest, run, split_membership
from reviewed_dataset import extract, save, snapshot
from vision_control import collection_allowed


class Interrupted(Exception):
    pass


def exported_features(folder, manifest, audit_path, checkpoint):
    """Use a matching, screened non-final export with a verified digest."""
    if not (folder/"similarity.json").exists() or not (folder/"embeddings.json").exists():
        return None
    audit = json.loads((folder/"similarity.json").read_text())
    if "embedding_digest" not in audit:
        return None
    if (audit["dataset_version"] != manifest["dataset_version"] or audit["final"] is not False
            or audit["counts"]["cross_split"] != 0 or
            json.loads((folder/"manifest.json").read_text()) != manifest):
        raise ValueError("Invalid export audit")
    embeddings = json.loads((folder/"embeddings.json").read_text())
    if digest(embeddings) != audit["embedding_digest"]:
        raise ValueError("Exported features changed")
    checkpoint()
    save(audit_path, audit)
    return embeddings


class Jobs:
    def __init__(self, store):
        self.store = store
        self.root = store.path.parent / "training"
        self.root.mkdir(mode=0o700, exist_ok=True)

    @contextmanager
    def lock(self, name="state", flags=fcntl.LOCK_EX):
        with (self.root / (name+".lock")).open("a") as handle:
            fcntl.flock(handle, flags)
            yield

    def path(self, key):
        if len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid job identifier")
        return self.root / (key + ".json")

    def get(self, key):
        return json.loads(self.path(key).read_text())

    def update(self, job, state, reason=None):
        job.update(state=state, updated=utc_now(), reason=reason)
        job["history"].append({k: job[k] for k in ("state", "updated", "reason")})
        save(self.path(job["id"]), job)
        return state

    def enqueue(self, days, config):
        if set(config) != {"minimum_similarity", "margin"} or any(
                type(x) not in (float, int) or not 0 <= x <= 1 for x in config.values()):
            raise ValueError("Invalid thresholds")
        manifest = snapshot(self.store, days, "America/Denver")
        parts = split_membership(manifest)
        if len({s["label"] for s in parts["train"] if s["label"] in NAMES}) < 2 or not parts["validation"]:
            raise ValueError("Need two training identities and an independent validation day")
        key = uuid4().hex
        job = dict(id=key, days=days, config=config, version=manifest["dataset_version"],
                   created=utc_now(), history=[])
        save(self.root / "inputs" / (key+".json"), manifest)
        self.update(job, "queued")
        return key

    def control(self, key, action):
        if action == "resume":
            with self.lock("worker", fcntl.LOCK_EX | fcntl.LOCK_NB):
                return self.change(key, action)
        return self.change(key, action)

    def enqueue_detector(self, days):
        from detector_dataset import snapshot as scenes, check_annotations
        manifest = scenes(self.store, days)
        if manifest["samples"]:
            check_annotations(self.store,manifest)
        for split in ("train","validation"):
            rows = [s for s in manifest["samples"] if s["split"] == split]
            if not any(s["labels"] for s in rows):
                raise ValueError("Need reviewed goats on training and independent validation days")
            if split == "train" and len(rows)>256:
                raise ValueError("Training sample limit exceeded")
        key = uuid4().hex
        job = dict(id=key,kind="goat-head",days=days,version=manifest["version"],
                   created=utc_now(),history=[])
        save(self.root/"inputs"/(key+".json"),manifest)
        self.update(job,"queued")
        return key

    def change(self, key, action):
        allowed, target = {
            "pause": (("queued", "running"), "paused"),
            "cancel": (("queued", "running", "paused"), "cancelled"),
            "resume": (("paused", "running"), "queued"),
        }[action]
        with self.lock():
            job = self.get(key)
            if job["state"] not in allowed:
                raise ValueError("Invalid training job transition")
            return self.update(job, target, "operator")

    def execute(self, key, revision, *, guarded=False):
        with (self.lock("worker", fcntl.LOCK_EX | fcntl.LOCK_NB),
              reserve_reader(self.root.parent) as acquired):
            guard = FitGuard() if guarded else None
            reason = None if acquired else "Reader or fit lock unavailable"
            if not reason and guard:
                reason = guard.reason()
            with self.lock():
                job = self.get(key)
                if job["state"] != "queued":
                    raise ValueError("Expected a queued job")
                if guarded and (job.get("kind") is not None or
                                len(json.loads((self.root/"inputs"/(key+".json")).read_text())["samples"]) > 256):
                    raise ValueError("Guarded fitting supports only small identity jobs")
                job["guarded"] = guarded
                job["revision"] = revision
                if not collection_allowed():
                    reason = "Vision disabled"
                elif not reason and not guard and obs_running():
                    reason = "OBS open"
                if reason:
                    self.update(job, "queued", reason)
                    return "deferred"
                self.update(job, "running")

            def checkpoint():
                if self.get(key)["state"] != "running":
                    raise Interrupted("Operator request")
                reason = guard.reason() if guard else ("OBS open" if obs_running() else None)
                if reason or not collection_allowed():
                    raise Interrupted(reason or "Vision disabled")

            def verify():
                if job.get("kind") == "goat-head":
                    from detector_dataset import snapshot as scenes, check_annotations
                    manifest = scenes(self.store,job["days"])
                    if manifest["version"] != job["version"]:
                        raise ValueError("Scene reviews changed since queueing")
                    check_annotations(self.store,manifest)
                    return manifest
                manifest = snapshot(self.store, job["days"], "America/Denver")
                if guarded and len(manifest["samples"]) > 256:
                    raise Interrupted("Guarded fit size exceeded")
                if manifest["dataset_version"] != job["version"]:
                    raise ValueError("Reviews changed since queueing")
                return manifest

            try:
                checkpoint()
                manifest = verify()
                if job.get("kind") == "goat-head":
                    from goat_head import run as adapt
                    result = adapt(self.store,manifest,checkpoint)
                    checkpoint()
                    verify()
                    with self.lock():
                        checkpoint()
                        save(self.root/"results"/(key+".json"),result | {"revision":revision,"job":key})
                        job["model"] = result["model"]
                        job["validation"] = result["validation"]
                        return self.update(job,"completed")
                audit_path = self.root / "similarity" / (key+".json")
                features = None
                if guarded:
                    folder = self.root.parent / "datasets" / manifest["dataset_version"]
                    features = exported_features(folder, manifest, audit_path, checkpoint)
                job["reused_export"] = features is not None
                if features is None:
                    features = extract(self.store, manifest, checkpoint=checkpoint, audit_path=audit_path)
                checkpoint()
                result = run(manifest, features, job["config"], revision, final=False, checkpoint=checkpoint)
                verify()
                checkpoint()
                with self.lock():
                    if self.get(key)["state"] != "running" or not collection_allowed():
                        raise Interrupted("Operator request")
                    save(self.root / "results" / (key+".json"), result)
                    job["experiment"] = self.store.import_recognition(result)
                    return self.update(job, "completed")
            except Exception as exc:
                with self.lock():
                    job = self.get(key)
                    if job["state"] != "running":
                        return job["state"]
                    if isinstance(exc, Interrupted):
                        return self.update(job, "paused", str(exc))
                    self.update(job, "failed", type(exc).__name__)
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    actions = parser.add_subparsers(dest="action", required=True)
    enqueue = actions.add_parser("queue")
    enqueue.add_argument("days", type=Path)
    enqueue.add_argument("thresholds", type=Path)
    actions.add_parser("queue-detector").add_argument("days",type=Path)
    actions.add_parser("list")
    for action in ("run", "run-guarded", "cancel", "pause", "resume"):
        actions.add_parser(action).add_argument("id")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    jobs = Jobs(Store(ROOT / config["database"], config))
    if args.action == "queue":
        print(jobs.enqueue(json.loads(args.days.read_text()), json.loads(args.thresholds.read_text())))
    elif args.action == "queue-detector":
        print(jobs.enqueue_detector(json.loads(args.days.read_text())))
    elif args.action == "list":
        for path in sorted(jobs.root.glob("*.json")):
            print(json.dumps(jobs.get(path.stem)))
    elif args.action in ("run", "run-guarded"):
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        for module in ("training_jobs.py", "fit_guard.py", "recognition.py", "reviewed_dataset.py", "crop_similarity.py",
                       "goat_head.py", "detector_features.py", "detector_dataset.py", "detection.py", "scene_audit.py",
                       "detector_audit.py", "regions.py"):
            revision += ":" + sha256((ROOT/module).read_bytes()).hexdigest()
        print(jobs.execute(args.id, revision, guarded=args.action == "run-guarded"))
    else:
        print(jobs.control(args.id, args.action))


if __name__ == "__main__":
    main()
