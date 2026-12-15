import hashlib
from pathlib import Path

FROZEN_FILE = Path("data/annotated/FROZEN.sha256")


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path) -> str:
    h = _sha(path)
    FROZEN_FILE.write_text(f"{h}  {Path(path).name}\n")
    return h


def check_frozen(path) -> None:
    if not FROZEN_FILE.exists():
        raise RuntimeError("own test set is not frozen: run src.freeze.freeze after re-annotation")
    if FROZEN_FILE.read_text().split()[0] != _sha(path):
        raise RuntimeError(f"{path} changed after being frozen (hash mismatch)")
