"""Fail-closed provenance for resumable research experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
                                    allow_nan=False).encode()).hexdigest()


def frame_digest(frame: pd.DataFrame | pd.Series) -> str:
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    h = hashlib.sha256()
    schema = [(str(c), str(d)) for c, d in zip(frame.columns, frame.dtypes)]
    h.update(json.dumps(schema).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()


def array_digest(array) -> str:
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def write_json_atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def ensure_manifest(out: Path, manifest: dict):
    """Reject incompatible or unidentifiable outputs BEFORE writing run state."""
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Incompatible run manifest; use a fresh output directory. Existing provenance was preserved.")
        return
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory contains artifacts without a compatible manifest; use a fresh directory.")
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, manifest)
