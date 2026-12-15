"""Dell-local persistent stop for optional collection, inference and overlay delivery."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4


CONTROL = Path(__file__).resolve().parent / "local" / "vision-control.json"


def state():
    try:
        with CONTROL.open("rb") as handle:
            content = handle.read(1025)
        if len(content) > 1024:
            raise ValueError("Oversized control record")
        data = json.loads(content)
        if (data["mode"] in ("disabled", "collection") and isinstance(data["generation"], str)
                and len(data["generation"]) == 32 and isinstance(data["updated"], str)):
            return {key: data[key] for key in ("mode", "generation", "updated")}
    except FileNotFoundError:
        if not CONTROL.is_symlink():
            return {"mode": "collection", "generation": "initial", "updated": None}
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return {"mode": "disabled", "generation": "invalid", "updated": None}


def collection_allowed():
    return state()["mode"] == "collection"


def set_mode(mode):
    if mode not in ("disabled", "collection"):
        raise ValueError("Unsupported mode")
    record = {"mode": mode, "generation": uuid4().hex, "updated": datetime.now(UTC).isoformat()}
    CONTROL.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=CONTROL.parent, mode="w", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(record, handle)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, CONTROL)
        finally:
            temporary.unlink(missing_ok=True)
    directory = os.open(CONTROL.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class OverlayGate:
    """A process spanning a disable or resume must be explicitly restarted."""

    def __init__(self):
        self.started = state()

    def allows_output(self):
        return self.started["mode"] == "collection" and state() == self.started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "disable", "resume-collection"))
    args = parser.parse_args()
    if args.action == "disable":
        set_mode("disabled")
    elif args.action == "resume-collection":
        set_mode("collection")
    print(json.dumps(state()))


if __name__ == "__main__":
    main()
