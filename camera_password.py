"""Enter the INSTAR account password from a private Dell terminal."""

from getpass import getpass
from pathlib import Path
import os
import sys
import tempfile


def main():
    if not sys.stdin.isatty():
        raise SystemExit("Run interactively from a Dell terminal.")
    settings = Path(__file__).resolve().parent / "local" / "instar.json"
    if not settings.is_file():
        raise SystemExit("Set up local/instar.json first.")
    folder = Path.home() / ".config" / "lightning-goats-vision"
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    password = getpass("INSTAR password (input hidden): ")
    if not password or password != getpass("Repeat password: "):
        raise SystemExit("Empty or mismatched input. Previous password preserved.")
    destination = folder / "instar-password"
    with tempfile.NamedTemporaryFile(dir=folder, mode="w", delete=False) as handle:
        path = Path(handle.name)
        try:
            handle.write(password)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(path, destination)
        finally:
            path.unlink(missing_ok=True)
    print("Saved privately for the Dell camera collector.")


if __name__ == "__main__":
    main()
