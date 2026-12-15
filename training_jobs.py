"""Dell-only controls for reviewed centroid training and validation. Never promotes a model."""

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
from recognition import NAMES, run, split_membership
from reviewed_dataset import extract, save, snapshot
from vision_control import collection_allowed


class Interrupted(Exception):
    pass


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

    def execute(self, key, revision):
        with self.lock("worker", fcntl.LOCK_EX | fcntl.LOCK_NB):
            with self.lock():
                job = self.get(key)
                if job["state"] != "queued":
                    raise ValueError("Expected a queued job")
                if obs_running() or not collection_allowed():
                    return "deferred"
                job["revision"] = revision
                self.update(job, "running")

            def checkpoint():
                if self.get(key)["state"] != "running":
                    raise Interrupted("Operator request")
                if obs_running() or not collection_allowed():
                    raise Interrupted("OBS open or vision disabled")

            def verify():
                manifest = snapshot(self.store, job["days"], "America/Denver")
                if manifest["dataset_version"] != job["version"]:
                    raise ValueError("Reviews changed since queueing")
                return manifest

            try:
                checkpoint()
                manifest = verify()
                features = extract(self.store, manifest, checkpoint=checkpoint,
                                   audit_path=self.root / "similarity" / (key+".json"))
                checkpoint()
                result = run(manifest, features, job["config"], revision, final=False, checkpoint=checkpoint)
                verify()
                with self.lock():
                    checkpoint()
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
    actions.add_parser("list")
    for action in ("run", "cancel", "pause", "resume"):
        actions.add_parser(action).add_argument("id")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    jobs = Jobs(Store(ROOT / config["database"], config))
    if args.action == "queue":
        print(jobs.enqueue(json.loads(args.days.read_text()), json.loads(args.thresholds.read_text())))
    elif args.action == "list":
        for path in sorted(jobs.root.glob("*.json")):
            print(json.dumps(jobs.get(path.stem)))
    elif args.action == "run":
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        for module in ("training_jobs.py", "recognition.py", "reviewed_dataset.py", "crop_similarity.py"):
            revision += ":" + sha256((ROOT/module).read_bytes()).hexdigest()
        print(jobs.execute(args.id, revision))
    else:
        print(jobs.control(args.id, args.action))


if __name__ == "__main__":
    main()
