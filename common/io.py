"""Small file helpers. Writes are atomic so a Colab disconnect cannot leave half a file."""

import json
import os
from pathlib import Path

import numpy as np
import torch


def _default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot save {type(value)} as JSON")


def _replace(path: Path, write) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    os.replace(temporary, path)


def save_json(path: Path, data) -> None:
    text = json.dumps(data, indent=2, default=_default)
    _replace(path, lambda p: p.write_text(text, encoding="utf-8"))


def load_json(path: Path, default=None):
    path = Path(path)
    if not path.exists() and default is not None:
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_torch(path: Path, data) -> None:
    _replace(path, lambda p: torch.save(data, p))


def load_torch(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)
