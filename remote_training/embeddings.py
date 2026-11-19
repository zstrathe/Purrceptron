# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""The Pi's store of crop embeddings (numbers that describe how a cat looks).

An "embed" job (train/embed_crops.py, run on the training backend) turns each
cat crop into a vector; this module keeps them in
data/embeddings/<model>.npz so the Label tab can group crops by cat without
asking the backend again.

Each entry is keyed by the image's capture time ("<label>_<YYYYmmdd>_<HHMMSS>_<ms>"
gives "<YYYYmmdd>_<HHMMSS>_<ms>", as for the test set), which survives relabeling.
Next to the vector it keeps a signature of what the crop depended on (the
bounding box and the padding), so a redrawn bounding box makes the entry stale.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np

from remote_training.test_set import image_key
from utils.sidecars import best_detection, read_sidecar

MODEL_ID = "dinov2_vits14_lc"     # must match train/embed_crops.py
_IMG_EXT = {".jpg", ".jpeg"}


def image_stamp(path: Path | str) -> str:
    """The part of an image's name that relabeling keeps (its capture time),
    the same key the test set uses."""
    return image_key(path)


def crop_signature(meta: dict | None, padding: float) -> str | None:
    """What a crop depends on, hashed; None when there is no bounding box."""
    best = best_detection(meta)
    if best is None:
        return None
    ident = json.dumps([MODEL_ID, [round(float(v), 5) for v in best["bbox_norm"]],
                        round(float(padding), 4)])
    return hashlib.sha1(ident.encode()).hexdigest()[:12]


def scan_images(raw_dir: Path, folders: list[str], padding: float) -> list[dict]:
    """Every image in the given folders: {folder, filename, stamp, sig}; sig is
    None for images without a bounding box."""
    out = []
    for folder in folders:
        d = raw_dir / folder
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in _IMG_EXT:
                continue
            out.append({"folder": folder, "filename": p.name, "stamp": image_stamp(p),
                        "sig": crop_signature(read_sidecar(p), padding)})
    return out


class EmbeddingStore:
    """Vectors by capture stamp, loaded lazily and saved atomically. Safe to
    share between the job thread (which adds) and request threads (which read)."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[str, np.ndarray]] | None = None
        self._mtime: float | None = None

    def _load(self) -> dict[str, tuple[str, np.ndarray]]:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            mtime = None
        if self._entries is not None and mtime == self._mtime:
            return self._entries
        entries: dict[str, tuple[str, np.ndarray]] = {}
        if mtime is not None:
            try:
                with np.load(self.path, allow_pickle=False) as z:
                    for stamp, sig, vec in zip(z["stamps"], z["sigs"], z["vectors"]):
                        entries[str(stamp)] = (str(sig), vec)
            except (OSError, KeyError, ValueError):
                entries = {}
        self._entries, self._mtime = entries, mtime
        return entries

    def _save(self, entries: dict[str, tuple[str, np.ndarray]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stamps = sorted(entries)
        dim = next(iter(entries.values()))[1].shape[0] if entries else 0
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, stamps=np.array(stamps, dtype=str),
                 sigs=np.array([entries[s][0] for s in stamps], dtype=str),
                 vectors=(np.stack([entries[s][1] for s in stamps]).astype(np.float16)
                          if stamps else np.zeros((0, dim), np.float16)))
        os.replace(tmp, self.path)
        self._entries, self._mtime = entries, self.path.stat().st_mtime

    def snapshot(self) -> tuple[float | None, dict[str, tuple[str, np.ndarray]]]:
        """(file mtime, {stamp: (sig, vector)}): the current entries, to
        derive cached data from. Treat the dict as read-only."""
        with self._lock:
            entries = self._load()
            return self._mtime, entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._load())

    def has(self, stamp: str, sig: str | None) -> bool:
        with self._lock:
            e = self._load().get(stamp)
        return sig is not None and e is not None and e[0] == sig

    def missing(self, images: list[dict]) -> list[dict]:
        """The images (from scan_images) with a bounding box but no current vector."""
        with self._lock:
            entries = self._load()
        return [im for im in images
                if im["sig"] is not None and (entries.get(im["stamp"]) or ("",))[0] != im["sig"]]

    def vectors(self, images: list[dict]) -> tuple[np.ndarray, list[int]]:
        """(float32 [m, dim], indices into images) for the images that have a
        current vector."""
        with self._lock:
            entries = self._load()
        rows, idx = [], []
        for i, im in enumerate(images):
            e = entries.get(im["stamp"])
            if e is not None and im["sig"] is not None and e[0] == im["sig"]:
                rows.append(e[1])
                idx.append(i)
        if not rows:
            return np.zeros((0, 0), np.float32), []
        return np.stack(rows).astype(np.float32), idx

    def add(self, new: dict[str, tuple[str, np.ndarray]],
            keep: set[str] | None = None) -> int:
        """Add or replace vectors {stamp: (sig, vector)}. With keep, also drop
        entries whose stamp is not in keep (images deleted since). Returns
        the number of entries afterwards."""
        with self._lock:
            entries = dict(self._load())
            entries.update(new)
            if keep is not None:
                entries = {s: e for s, e in entries.items() if s in keep or s in new}
            self._save(entries)
            return len(entries)
