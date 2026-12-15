"""Select a model for offline evaluation only. No service reads this selection."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
import tempfile

from dashboard import ROOT, utc_now
from recognition import NAMES, digest, normalize, predict, run, split_membership
from reviewed_dataset import FEATURE_VERSION


def candidate(root, key, expected):
    if not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("Invalid job ID")

    def read(folder):
        with (root / folder / (key + ".json")).open("rb") as source:
            data = source.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("Job file too large")
        return json.loads(data)

    job = read(".")
    if job["id"] != key or job["state"] != "completed":
        raise ValueError("Expected a completed job")
    manifest, result = read("inputs"), read("results")
    validation = split_membership(manifest)["validation"]
    version = digest({k: v for k, v in manifest.items() if k != "dataset_version"})
    model = result["artifact"]
    if not (manifest["synthetic"] is result["synthetic"] is False
            and result["schema"] == 1 and "holdout" not in result
            and manifest["input_kind"] == "reviewed-crops"
            and manifest["embedding_revision"] == model["embedding_revision"] == FEATURE_VERSION
            and version == manifest["dataset_version"] == job["version"] == result["dataset_version"]
            and digest(manifest) == result["dataset_manifest"]
            and validation and result["validation_set"] == digest(sorted(
                (r["id"], r["label"]) for r in validation))
            and result["revision"] == job["revision"]
            and job["experiment"] == "recognition-" + digest(result)[:20]
            and model["config"] == job["config"]
            and digest(model) == result["model_sha256"] == expected):
        raise ValueError("Job, reviewed inputs, result or expected checksum mismatch")
    config = model["config"]
    vectors = model["centroids"]
    if (model["algorithm"] != "cosine-centroid-v1"
            or set(config) != {"margin", "minimum_similarity"}
            or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in config.values())
            or len(vectors) < 2 or not set(vectors) <= set(NAMES)
            or any(len(v) != 384 or any(type(x) not in (float, int) for x in v)
                   or not math.isclose(math.hypot(*v), 1) for v in vectors.values())):
        raise ValueError("Invalid centroid model")
    return dict(job=key, experiment=job["experiment"], revision=job["revision"],
                dataset_version=version, model_sha256=expected, artifact=model)


def head(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='private_models'").fetchone():
        return 0, None, None
    return db.execute("SELECT generation, selected, previous FROM private_models "
                      "ORDER BY generation DESC LIMIT 1").fetchone() or (0, None, None)


def load(db, selected):
    if selected is None:
        return None
    row = db.execute("SELECT package, checksum FROM private_models WHERE generation=?",
                     (selected,)).fetchone()
    if not row or not row[0]:
        raise ValueError("Missing model archive")
    package = json.loads(row[0])
    if digest(package) != row[1] or digest(package["artifact"]) != package["model_sha256"]:
        raise ValueError("Corrupt model archive")
    return package


def status(db):
    generation, selected, previous = head(db)
    info = dict(scope="offline", generation=generation, selected=selected, previous=previous)
    try:
        package = load(db, selected)
        if package:
            info.update(config=package.pop("artifact")["config"], **package)
    except (TypeError, KeyError, ValueError):
        info["error"] = "Invalid archive. Roll back or clear."
    return info


def change(db, action, generation, package=None):
    with db:
        db.execute("BEGIN IMMEDIATE")
        current, selected, previous = head(db)
        if current != generation:
            raise ValueError("Stale generation. Check status again.")
        if action == "select":
            load(db, selected)
            previous, selected = selected, current + 1
        elif action == "rollback" and selected is not None:
            selected = previous
            load(db, selected)
            previous = db.execute("SELECT previous FROM private_models WHERE generation=?",
                                  (selected,)).fetchone()[0] if selected else None
        elif action == "clear":
            selected = previous = None
        else:
            raise ValueError("No applicable action")
        db.execute("""CREATE TABLE IF NOT EXISTS private_models (
            generation INTEGER PRIMARY KEY, updated TEXT, action TEXT,
            selected INTEGER, previous INTEGER, package TEXT, checksum TEXT)""")
        db.execute("INSERT INTO private_models VALUES (?,?,?,?,?,?,?)",
                   (current + 1, utc_now(), action, selected, previous,
                    json.dumps(package) if package else None, digest(package) if package else None))
        return status(db)


def select(db, root, generation, job, expected):
    package = candidate(root, job, expected)
    row = db.execute("SELECT report FROM experiments WHERE id=?", (package["experiment"],)).fetchone()
    report = json.loads(row[0])["recognition"] if row else {}
    if (report.get("synthetic") is not False or report["split"] != "validation"
            or report["model_sha256"] != expected):
        raise ValueError("Missing matching validation report")
    return change(db, "select", generation, package)


def rehearse():
    from recognition_demo import fixture
    manifest, embeddings, _ = fixture()
    embeddings = {r["id"]: embeddings[r["id"]] for r in manifest["samples"] if r["split"] != "holdout"}
    vector = next(embeddings[r["id"]] for r in manifest["samples"]
                  if r["split"] == "validation" and r["label"] == "Nova")
    steps = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "isolated.sqlite"
        for generation, threshold in enumerate((.60, .99, None, None)):
            with closing(sqlite3.connect(path)) as db:
                if threshold:
                    result = run(manifest, embeddings, dict(minimum_similarity=threshold, margin=.08),
                                 "synthetic", final=False)
                    change(db, "select", generation, dict(synthetic=True, artifact=result["artifact"],
                                                          model_sha256=result["model_sha256"]))
                else:
                    change(db, "rollback", generation)
            with closing(sqlite3.connect(path)) as db:
                package = load(db, head(db)[1])
                label = None
                if package:
                    model = package["artifact"]
                    label = predict(model["centroids"], normalize(vector), model["config"])
                steps.append((status(db).get("model_sha256"), label))
    if ([s[1] for s in steps] != ["Nova", "Abstain", "Nova", None]
            or steps[0] != steps[2] or steps[0][0] == steps[1][0]):
        raise ValueError("Recovery check failed")
    return dict(synthetic=True, steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("rehearse", "status", "select", "rollback", "clear"):
        command = actions.add_parser(action)
        if action == "select":
            command.add_argument("job")
            command.add_argument("--expect", required=True)
        if action not in ("status", "rehearse"):
            command.add_argument("--generation", required=True, type=int)
    args = parser.parse_args()
    if args.action == "rehearse":
        return rehearse()
    path = ROOT / json.loads(args.config.read_text())["database"]
    mode = "ro" if args.action == "status" else "rw"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db:
        if args.action == "status":
            return status(db)
        if args.action == "select":
            return select(db, path.parent / "training", args.generation, args.job, args.expect)
        return change(db, args.action, args.generation)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), indent=2))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as error:
        raise SystemExit(str(error)) from error
