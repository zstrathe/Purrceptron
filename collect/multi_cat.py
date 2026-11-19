# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""Pictures with more than one animal in them.

An image stands for one animal: the one in its folder, cropped from its
sidecar's best bounding box (utils/sidecars.py). The other animals' bounding
boxes are kept in the sidecar too: under "other_detections", or, in older
captures, next to it in "detections". This module lets the Label tab use
them:

- name another animal: a copy of the image goes into that animal's folder,
  with that bounding box as the one to crop, so it becomes a training image
  of its own;
- swap: the other bounding box is this image's animal (older captures
  cropped the highest-confidence bounding box, which may be the other one);
- dismiss: it isn't another animal (the detector often adds a second
  bounding box around most of the frame, or around part of the same animal).
  It's listed under "dismissed_detections"; Reset bounding box brings it back.

A copy keeps the original's capture time in its name, so the test set
(remote_training/test_set.py) keeps both copies on the same side. Whether
another animal is named already is worked out from the images, not stored:
it is, when another folder holds an image from the same moment whose
bounding box is that one.
"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

from remote_training.test_set import image_key
from utils import sidecars

SAME_IOU = 0.7      # two bounding boxes this close are the same animal
NAMED_IOU = 0.5     # a copy's bounding box this close names that animal
_IMG_EXT = (".jpg", ".jpeg")


def iou(a: list[float], b: list[float]) -> float:
    """Overlap of two [xmin, ymin, w, h] bounding boxes (0-1)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _valid(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("bbox_norm"), list) and len(d["bbox_norm"]) == 4


def other_detections(meta: dict | None) -> list[dict]:
    """The other animals' bounding boxes, in a fixed order: the rest of
    "detections" (older captures), then "other_detections". Only the same
    kind of animal as the image's own, and none that is the image's own
    bounding box or repeats an earlier one."""
    best = sidecars.best_detection(meta)
    if best is None:
        return []
    kind = best.get("label")
    dismissed = [d for d in meta.get("dismissed_detections") or [] if _valid(d)]
    out: list[dict] = []
    for d in [*(meta.get("detections") or []), *(meta.get("other_detections") or [])]:
        if d is best or not _valid(d) or (kind and d.get("label") not in (None, kind)):
            continue
        if any(iou(d["bbox_norm"], k["bbox_norm"]) >= SAME_IOU for k in [best, *out, *dismissed]):
            continue
        out.append(d)
    return out


def _named(other: dict, siblings: list[tuple[Path, dict | None]]) -> str | None:
    """The folder of an image from the same moment whose bounding box is this one."""
    for path, meta in siblings:
        b = sidecars.best_detection(meta)
        if b is not None and iou(b["bbox_norm"], other["bbox_norm"]) >= NAMED_IOU:
            return path.parent.name
    return None


def describe(path: Path, meta: dict | None,
             siblings: list[tuple[Path, dict | None]]) -> list[dict]:
    """The other bounding boxes for the Label tab: center format, confidence
    and "named" (the folder that has an image of that animal, or None).
    siblings: the other images from the same moment (same image_key)."""
    out = []
    for d in other_detections(meta):
        out.append({**sidecars.to_center(d["bbox_norm"]),
                    "confidence": d.get("confidence"),
                    "named": _named(d, [s for s in siblings if s[0] != path])})
    return out


def describe_all(entries: list[tuple[Path, dict | None]]) -> dict[Path, list[dict]]:
    """describe() for many images at once (sidecars already read). Only
    images that have other bounding boxes are in the result."""
    by_key: dict[str, list[tuple[Path, dict | None]]] = {}
    for path, meta in entries:
        by_key.setdefault(image_key(path), []).append((path, meta))
    out = {}
    for path, meta in entries:
        if len((meta or {}).get("detections") or []) < 2 and not (meta or {}).get("other_detections"):
            continue
        others = describe(path, meta, by_key.get(image_key(path), []))
        if others:
            out[path] = others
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


def describe_one(path: Path, raw_dir: Path) -> list[dict]:
    return describe(path, sidecars.read_sidecar(path), siblings_of(path, raw_dir))


def _pick(path: Path, index: int) -> tuple[dict, dict, dict, list[dict]]:
    meta = sidecars.read_sidecar(path)
    best = sidecars.best_detection(meta)
    others = other_detections(meta)
    if best is None or not 0 <= index < len(others):
        raise ValueError("That bounding box is no longer there; reload the tab")
    return meta, best, others[index], others


def add_copy(path: Path, index: int, label: str, raw_dir: Path) -> Path:
    """Copy the image into label's folder, cropping other bounding box
    `index` there. Returns the new image's path. Raises ValueError."""
    meta, best, chosen, others = _pick(path, index)
    if label == path.parent.name:
        raise ValueError(f"This picture is already saved as {label}. If the dashed "
                         "bounding box is that one, use Swap instead.")
    named = _named(chosen, siblings_of(path, raw_dir))
    if named:
        raise ValueError(f"That one is already saved as {named}")
    key = image_key(path)
    dest = raw_dir / label / f"{label}_{key}{path.suffix}"
    if dest.exists() or sidecars.sidecar_path(dest).exists():
        raise ValueError(f"{label} already has a picture from this moment ({dest.name})")
    new = copy.deepcopy(meta)
    for k in ("original_detections", "visit_id", "created_by"):
        new.pop(k, None)
    new["detections"] = [copy.deepcopy(chosen)]
    new["other_detections"] = [copy.deepcopy(best)] + [copy.deepcopy(o) for o in others
                                                        if o is not chosen]
    new["copied_from"] = f"{path.parent.name}/{path.name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)          # keeps the capture time (file time)
    try:
        sidecars.write_sidecar(dest, new)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return dest


def swap(path: Path, index: int, raw_dir: Path | None = None) -> None:
    """Make other bounding box `index` this image's own (the one cropped);
    the old one becomes an other bounding box. Reset bounding box brings
    the Pi's back, as after any edit."""
    meta, best, chosen, others = _pick(path, index)
    named = _named(chosen, siblings_of(path, raw_dir or path.parent.parent))
    if named:
        raise ValueError(f"That one is saved as {named} already, in its own picture")
    best, others = copy.deepcopy(best), copy.deepcopy(others)
    if "original_detections" not in meta and meta.get("created_by") != "annotate":
        meta["original_detections"] = meta.get("detections", [])
    meta["detections"] = [{**chosen, "source": "swap"}]
    # The chosen one stays listed too (hidden while it's the image's own), so
    # Reset bounding box brings back both animals, whichever format.
    meta["other_detections"] = [best, *others]
    sidecars.write_sidecar(path, meta)


def dismiss(path: Path, index: int) -> None:
    """Other bounding box `index` is not another animal: stop offering it."""
    meta, _best, chosen, _others = _pick(path, index)
    meta.setdefault("dismissed_detections", []).append(copy.deepcopy(chosen))
    sidecars.write_sidecar(path, meta)
