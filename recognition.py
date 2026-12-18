"""Deterministic centroid baseline for versioned crop embeddings."""

import argparse
from collections import Counter
from datetime import date, UTC, datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import time


NAMES = ("Cosmo", "Nova", "Newton", "Rowan", "Dexter")
UNKNOWN = ("Unknown", "Not a goat")
SPLITS = ("train", "validation", "holdout")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def split_membership(manifest):
    if manifest.get("schema") != 1 or not manifest.get("embedding_revision"):
        raise ValueError("Expected manifest schema 1 and an embedding_revision")
    if type(manifest.get("synthetic")) is not bool:
        raise ValueError("Manifest must identify whether inputs are synthetic")
    seen = {}
    sample_ids = set()
    partitions = {name: [] for name in SPLITS}
    for row in manifest["samples"]:
        split = row["split"]
        if split not in partitions or row["label"] not in NAMES + UNKNOWN:
            raise ValueError("Invalid split or identity")
        sample_id = row["id"]
        if sample_id in sample_ids or len(sample_id) != 64 or any(c not in "0123456789abcdef" for c in sample_id):
            raise ValueError("Require unique lowercase SHA-256 crop IDs")
        sample_ids.add(sample_id)
        if date.fromisoformat(row["day"]).isoformat() != row["day"]:
            raise ValueError("Use an ISO calendar day")
        for key in ("session", "day", "related_group"):
            value = row[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing {key}")
            if seen.setdefault((key, value), split) != split:
                raise ValueError(f"{key} crosses split boundaries")
        partitions[split].append(row)
    return partitions


def validate(manifest, embeddings, *, final=True):
    members = split_membership(manifest)
    partitions = {}
    dimension = None
    for split in SPLITS if final else ("train", "validation"):
        if not members[split]:
            raise ValueError(f"Missing {split} samples")
        partitions[split] = []
        for row in members[split]:
            vector = embeddings[row["id"]]
            if vector is not None:
                if not isinstance(vector, list) or not vector or any(
                    type(value) not in (float, int) or not math.isfinite(value) for value in vector
                ):
                    raise ValueError("Invalid embedding")
                dimension = dimension if dimension is not None else len(vector)
                if len(vector) != dimension:
                    raise ValueError("Embedding dimensions differ")
                vector = normalize(vector)
            partitions[split].append((row, vector))
    expected_ids = {row["id"] for split in partitions for row in members[split]}
    if set(embeddings) != expected_ids:
        raise ValueError("Embeddings do not match evaluation partitions")
    return partitions


def normalize(vector):
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Embedding requires finite, nonzero norm")
    return [value / norm for value in vector]


def train(rows):
    groups = {name: [] for name in NAMES}
    for sample, vector in rows:
        if vector is not None and sample["label"] in groups:
            groups[sample["label"]].append(vector)
    return {name: normalize([math.fsum(column) / len(vectors) for column in zip(*vectors)])
            for name, vectors in groups.items() if vectors}


def predict(model, query, config):
    if query is None or len(model) < 2:
        return "Abstain"
    scores = sorted(((math.fsum(a * b for a, b in zip(vector, query)), name)
                     for name, vector in model.items()), reverse=True)
    best, name = scores[0]
    if best >= config["minimum_similarity"] and best - scores[1][0] >= config["margin"]:
        return name
    return "Abstain"


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def omitted_identity(train_rows, validation_rows, config, checkpoint=None):
    """Refit on the other identities and challenge only with validation vectors."""
    folds = {}
    for omitted in NAMES:
        if checkpoint:
            checkpoint()
        model = train([(s,v) for s,v in train_rows if s["label"] != omitted])
        targets = [(s,v) for s,v in validation_rows if s["label"] == omitted]
        visible = [(s,v) for s,v in targets if v is not None]
        reason = None
        if not any(s["label"] == omitted and v is not None for s,v in train_rows):
            reason = "No training example to omit"
        elif len(model) < 2:
            reason = "Fewer than two other trained identities"
        elif not visible:
            reason = "No usable validation crop"
        fold = {"support":len(targets), "usable":len(visible), "skipped":reason,
                "training_names":sorted(model), "rejection":None}
        folds[omitted] = fold
        if reason:
            continue
        guesses = Counter()
        failures = []
        known_correct = known_support = 0
        for i,(sample, vector) in enumerate(validation_rows):
            if checkpoint and i and i % 256 == 0:
                checkpoint()
            actual = sample["label"]
            if vector is None or (actual != omitted and actual not in model):
                continue
            shown = predict(model, vector, config)
            if actual != omitted:
                known_support += 1
                known_correct += int(shown == actual)
                continue
            guesses[shown] += 1
            if shown != "Abstain" and len(failures) < 3:
                failures.append({"crop_id":sample["id"], "shown":shown})
        fold.update(model_sha256=digest({"centroids":model,"config":config}),
                    days=len({s["day"] for s,_ in visible}),
                    sessions=len({s["session"] for s,_ in visible}),
                    guesses=dict(guesses), rejected=guesses["Abstain"],
                    rejection=guesses["Abstain"]/len(visible), failures=failures,
                    known_correct=known_correct, known_support=known_support,
                    known_coverage=fraction(known_correct,known_support))
    return folds


def evaluate(rows, model, config):
    return score_predictions((sample, predict(model, vector, config), vector is not None)
                             for sample, vector in rows)


def score_predictions(predictions):
    """Score ordered (reviewed sample, displayed name, usable crop) records."""
    labels = NAMES + UNKNOWN
    predicted = NAMES + ("Abstain",)
    matrix = {actual: dict.fromkeys(predicted, 0) for actual in labels}
    detected = Counter()
    failures = []
    for sample, name, usable in predictions:
        actual = sample["label"]
        matrix[actual][name] += 1
        detected[actual] += usable
        if (actual in NAMES and name != actual) or (actual in UNKNOWN and name != "Abstain"):
            failures.append({"crop_id": sample["id"], "actual": actual, "shown": name,
                             "session": sample["session"], "detected": usable})
    metrics = {}
    for name in NAMES:
        support = sum(matrix[name].values())
        correct = matrix[name][name]
        claims = sum(row[name] for row in matrix.values())
        metrics[name] = {"support": support, "named": claims, "correct": correct,
                         "precision": fraction(correct, claims), "coverage": fraction(correct, support),
                         "detection_recall": fraction(detected[name], support),
                         "abstention_rate": fraction(matrix[name]["Abstain"], support)}
    unknown = sum(sum(matrix[name].values()) for name in UNKNOWN)
    usable = sum(detected[name] for name in UNKNOWN)
    return {"unknown_usable":usable, "unknown_crop_rejection":fraction(
                sum(matrix[name]["Abstain"] for name in UNKNOWN) - (unknown-usable), usable),
            "per_goat": metrics, "confusion": matrix, "failure_count": len(failures),
            "failures": failures[:20], "unknown_rejection": fraction(
                sum(matrix[name]["Abstain"] for name in UNKNOWN), unknown),
            "unknown_support": unknown}


def run(manifest, embeddings, config, revision, *, final=None, checkpoint=None):
    started = time.monotonic()
    if final is None:
        final = manifest["synthetic"]
    required = {"minimum_similarity", "margin"}
    if set(config) != required or any(type(value) not in (float, int) or not 0 <= value <= 1
                                      for value in config.values()):
        raise ValueError("Specify minimum_similarity and margin in [0, 1]")
    partitions = validate(manifest, embeddings, final=final)
    if checkpoint:
        checkpoint()
    model = train(partitions["train"])
    if len(model) < 2:
        raise ValueError("Train at least two identities for the baseline")
    artifact = {"algorithm": "cosine-centroid-v1", "centroids": model, "config": config,
                "embedding_revision": manifest["embedding_revision"]}
    validation = evaluate(partitions["validation"], model, config)
    validation["omitted_identity"] = omitted_identity(partitions["train"], partitions["validation"],
                                                       config, checkpoint)
    result = {"schema": 1, "synthetic": manifest["synthetic"], "revision": revision,
              "timestamp": datetime.now(UTC).isoformat(), "seed": None,
              "dataset_manifest": digest(manifest), "embedding_input": digest(embeddings),
              "validation_set": digest(sorted((row["id"], row["label"]) for row, _ in partitions["validation"])),
              "partition_counts": {key: len(rows) for key, rows in partitions.items()},
              "training_support": {name:sum(r["label"] == name and v is not None
                                            for r,v in partitions["train"]) for name in NAMES},
              "artifact": artifact, "model_sha256": digest(artifact),
              "elapsed_seconds": round(time.monotonic() - started, 6),
              "validation": validation}
    if final:
        result["holdout_set"] = digest(sorted((row["id"], row["label"]) for row, _ in partitions["holdout"]))
        result["holdout"] = evaluate(partitions["holdout"], model, config)
    if manifest.get("input_kind") == "reviewed-crops":
        # Crops have already been selected by a detector. Misses need separate frame annotations.
        for split in ("validation", "holdout"):
            if split in result:
                for metrics in result[split]["per_goat"].values():
                    metrics["detection_recall"] = None
        result["dataset_version"] = manifest["dataset_version"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation-only", dest="final", action="store_false", default=None,
                      help="Evaluate only validation, including on synthetic inputs")
    mode.add_argument("--final", action="store_true", default=None,
                        help="Evaluate a frozen configuration on the reserved holdout")
    for name in ("manifest", "embeddings", "configuration"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root).strip()
    revision += ":" + sha256(Path(__file__).read_bytes()).hexdigest()
    try:
        inputs = [json.loads(path.read_text()) for path in
                  (args.manifest, args.embeddings, args.configuration)]
        def safe_to_fit():
            from host_pressure import obs_running
            from vision_control import collection_allowed
            if not inputs[0]["synthetic"] and (obs_running() or not collection_allowed()):
                raise ValueError("Real training deferred while OBS is open or vision disabled")
        print(json.dumps(run(*inputs, revision, final=args.final, checkpoint=safe_to_fit),
                         indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
