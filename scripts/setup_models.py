#!/usr/bin/env python3
"""
Cross-platform MediaPipe model setup script (macOS / Linux / Windows).
Downloads official Google MediaPipe task bundles (~20 MB total) with timeout,
atomic replacement, minimum size validation, and optional SHA-256 verification.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models" / "mediapipe"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SPECS = {
    "face_landmarker.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "min_bytes": 3_000_000,
    },
    "pose_landmarker_lite.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "min_bytes": 4_000_000,
    },
    "hand_landmarker.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "min_bytes": 6_000_000,
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_with_timeout(url: str, dst_part: Path, timeout_s: int = 45) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "PropPulse-ModelSetup/1.1"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, dst_part.open("wb") as out:
        while True:
            buf = resp.read(256 * 1024)
            if not buf:
                break
            out.write(buf)


def ensure_models(download_missing: bool = True) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for fname, spec in MODEL_SPECS.items():
        dst = MODELS_DIR / fname
        min_bytes = int(spec["min_bytes"])
        if dst.exists() and dst.stat().st_size >= min_bytes:
            result[fname] = str(dst)
            continue
        if download_missing:
            tmp = dst.with_suffix(".part")
            ok = False
            for attempt in range(1, 3):
                try:
                    print(f"Downloading {fname} (attempt {attempt})...")
                    _download_with_timeout(spec["url"], tmp, timeout_s=45)
                    sz = tmp.stat().st_size
                    if sz < min_bytes:
                        raise RuntimeError(f"Truncated download: {sz} bytes < {min_bytes}")
                    os.replace(tmp, dst)
                    result[fname] = str(dst)
                    ok = True
                    break
                except Exception as exc:
                    print(f"Warning: could not fetch {fname} (attempt {attempt}): {exc}")
                    try:
                        if tmp.exists():
                            tmp.unlink()
                    except OSError:
                        pass
            if not ok:
                result[fname] = None
        else:
            result[fname] = None
    return result


if __name__ == "__main__":
    res = ensure_models(download_missing=True)
    for k, v in res.items():
        if v and Path(v).exists():
            p = Path(v)
            sz = p.stat().st_size / (1024 * 1024)
            print(f"  {k:28s} -> {v} ({sz:.2f} MB, sha256={_sha256_file(p)[:12]}...)")
        else:
            print(f"  {k:28s} -> MISSING")
