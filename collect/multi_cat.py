# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""Pictures with more than one animal in them.

An image stands for one animal: the one in its folder, cropped from its
sidecar's best bounding box (utils/sidecars.py). On the Label tab a person
can draw a bounding box around another animal in the picture; the picture is
then copied into that animal's folder with that bounding box, so it becomes
a training image of its own.

A copy keeps the original's capture time in its name, so the test set
(remote_training/test_set.py) keeps both on the same side, and the Label tab
finds the pictures from the same moment by that time to show each one's
bounding box on the others.
"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

from remote_training.test_set import image_key
from utils import sidecars

SAME_IOU = 0.5      # bounding boxes this close are on the same animal
_IMG_EXT = (".jpg", ".jpeg")


def iou(a: list[float], b: list[float]) -> float:
    """Overlap of two [xmin, ymin, w, h] bounding boxes (0-1)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _boxes(siblings: list[tuple[Path, dict | None]]) -> list[dict]:
    """The bounding boxes of the other pictures from the same moment, with
    the folder each is in ("cat"), for drawing on this one."""
    out = []
    for path, meta in siblings:
        best = sidecars.best_detection(meta)
        if best is not None:
            out.append({**sidecars.to_center(best["bbox_norm"]), "cat": path.parent.name})
    return out


def describe_all(entries: list[tuple[Path, dict | None]]) -> dict[Path, list[dict]]:
    """For each image that has pictures from the same moment in other
    folders: their bounding boxes (sidecars already read)."""
    by_key: dict[str, list[tuple[Path, dict | None]]] = {}
    for path, meta in entries:
        by_key.setdefault(image_key(path), []).append((path, meta))
    out = {}
    for group in by_key.values():
        if len(group) < 2:
            continue
        for path, _meta in group:
            boxes = _boxes([s for s in group if s[0] != path])
            if boxes:
                out[path] = boxes
    return out


def siblings_of(path: Path, raw_dir: Path) -> list[tuple[Path, dict | None]]:
    """The other images (in any folder) from the same moment as this one."""
    key = image_key(path)
    out = []
    for d in raw_dir.iterdir():
        if not d.is_dir() or d.name.startswith("."):
            continue
        for p in d.glob(f"*{key}*"):
            if p != path and p.suffix.lower() in _IMG_EXT and image_key(p) == key:
                out.append((p, sidecars.read_sidecar(p)))
    return out


def others_of(path: Path, raw_dir: Path) -> list[dict]:
    return _boxes(siblings_of(path, raw_dir))


def add_copy(path: Path, bbox_norm: list[float], label: str, raw_dir: Path) -> Path:
    """Copy the image into label's folder with bbox_norm ([xmin, ymin, w, h])
    as the bounding box to crop. Returns the new image's path. Raises
    ValueError if that's the picture's own animal or it has a copy already."""
    meta = sidecars.read_sidecar(path) or {}
    best = sidecars.best_detection(meta)
    if best is not None and iou(best["bbox_norm"], bbox_norm) >= SAME_IOU:
        raise ValueError("The new bounding box is on the picture's own animal; "
                         "draw it around the other one")
    for sib, sib_meta in siblings_of(path, raw_dir):
        b = sidecars.best_detection(sib_meta)
        if b is not None and iou(b["bbox_norm"], bbox_norm) >= SAME_IOU:
            raise ValueError(f"That one is saved as {sib.parent.name} already")
    dest = raw_dir / label / f"{label}_{image_key(path)}{path.suffix}"
    if dest.exists() or sidecars.sidecar_path(dest).exists():
        raise ValueError(f"{label} already has a picture from this moment ({dest.name})")
    new = copy.deepcopy(meta)
    for k in ("original_detections", "visit_id", "created_by", "other_detections"):
        new.pop(k, None)
    new["detections"] = [{"label": (best or {}).get("label", "cat"), "confidence": 1.0,
                          "bbox_norm": [round(float(v), 6) for v in bbox_norm],
                          "source": "manual"}]
    if best is not None:
        new["other_detections"] = [copy.deepcopy(best)]
    new["copied_from"] = f"{path.parent.name}/{path.name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)          # keeps the capture time (file time)
    try:
        sidecars.write_sidecar(dest, new)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return dest
