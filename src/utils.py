"""Shared helpers: seeding, project paths (Colab + Google Drive), JSON logging."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def project_root(use_drive: bool = True, drive_subdir: str = "acem") -> Path:
    """Project root. Order: $ACEM_ROOT, then Google Drive (Colab), then /content, then cwd."""
    env = os.environ.get("ACEM_ROOT")
    if env:
        return Path(env).resolve()
    if in_colab():
        if use_drive:
            from google.colab import drive
            if not Path("/content/drive/MyDrive").exists():
                drive.mount("/content/drive")
            return Path("/content/drive/MyDrive") / drive_subdir
        return Path("/content") / drive_subdir
    return Path.cwd().resolve()


def ensure_dirs(root: Path) -> dict:
    paths = {
        "raw": root / "data" / "raw" / "wdc_products",
        "processed": root / "data" / "processed",
        "metrics": root / "results" / "metrics",
        "plots": root / "results" / "plots",
        "errors": root / "results" / "error_analysis",
        "preds": root / "results" / "predictions",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def save_json(obj, path: Path) -> None:
    Path(path).write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False))


def append_jsonl(obj, path: Path) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_jsonable(obj), ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
