# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""The Label tab's "group by cat" popup: which crops to group, and the groups.

Two modes, one popup:

    sort      unlabeled/ crops (early on, or visits nobody named): name each group
    confirm   crops in the cat folders that no person has confirmed yet (most
              were labeled by the classifier): one group per label. A group is
              confirmed as it is; labels are only changed one image (or one
              explicit selection) at a time, never by grouping

Crops a person already confirmed are the reference: they suggest a cat for each
crop and group. Labeling itself goes through the Label tab's own endpoints
(/api/label, /api/label/trash), so a group label counts as person-confirmed
exactly like labeling the images one at a time.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from collect import grouping
from remote_training.embeddings import EmbeddingStore, scan_images
from remote_training.test_set import confirmed_relpaths
from utils.sidecars import best_detection, read_sidecar

MODES = ("sort", "confirm")


# The store's vectors projected to grouping.DIMS dimensions, per store
# version: projecting all of them takes about a second on the Pi, so it is done
# once after each embed job instead of on every grouping.
_proj_lock = threading.Lock()
_proj: dict = {}


def _projected(store: EmbeddingStore) -> dict[str, tuple[str, np.ndarray]]:
    mtime, entries = store.snapshot()
    key = (str(store.path), mtime)
    with _proj_lock:
        if _proj.get("key") != key:
            stamps = list(entries)
            projected = {}
            if stamps:
                mat = grouping.unit(np.stack([entries[s][1] for s in stamps]))
                basis = grouping.projection(mat)
                if basis is not None:
                    mat = grouping.unit(mat @ basis)
                projected = {s: (entries[s][0], mat[i]) for i, s in enumerate(stamps)}
            _proj.clear()
            _proj.update(key=key, entries=projected)
        return _proj["entries"]


def _vectors(projected: dict, images: list[dict]) -> tuple[np.ndarray, list[int]]:
    """(vectors, indices into images) of the images with a current vector."""
    rows, idx = [], []
    for i, im in enumerate(images):
        e = projected.get(im["stamp"])
        if e is not None and im["sig"] is not None and e[0] == im["sig"]:
            rows.append(e[1])
            idx.append(i)
    return (np.stack(rows) if rows else np.zeros((0, 0), np.float32)), idx


def _split(in_cats: list[dict], unlabeled: list[dict], confirmed: set[str], mode: str):
    """(pool, references) for a mode, from one scan of the folders."""
    refs = [im for im in in_cats if f"{im['folder']}/{im['filename']}" in confirmed]
    if mode == "sort":
        return unlabeled, refs
    return [im for im in in_cats if f"{im['folder']}/{im['filename']}" not in confirmed], refs


def _scan(raw_dir: Path, cats: list[str], padding: float):
    return (scan_images(raw_dir, cats, padding), scan_images(raw_dir, ["unlabeled"], padding),
            confirmed_relpaths(raw_dir))


def pool_counts(raw_dir: Path, cats: list[str], padding: float,
                store: EmbeddingStore) -> dict:
    """Per mode: crops to look at, how many can be grouped now, how many have
    no bounding box, and how many still need describing. missing_total: all
    images an embed job would describe (both modes and the confirmed ones)."""
    in_cats, unlabeled, confirmed = _scan(raw_dir, cats, padding)
    out: dict = {}
    for mode in MODES:
        pool, _ = _split(in_cats, unlabeled, confirmed, mode)
        boxed = [im for im in pool if im["sig"] is not None]
        missing = len(store.missing(boxed))
        out[mode] = {"images": len(pool), "no_bbox": len(pool) - len(boxed),
                     "not_described": missing, "ready": len(boxed) - missing}
    out["missing_total"] = len(store.missing([*in_cats, *unlabeled]))
    return out


def build(mode: str, raw_dir: Path, cats: list[str], padding: float,
          store: EmbeddingStore, k: int | None = None,
          only: set[tuple[str, str]] | None = None, seed: int = 0) -> dict:
    """Group the mode's crops (or just `only`, a set of (folder, filename),
    to split one group). k None: one group per cat (by nearest confirmed
    crops, plus "unsure"), or k-means with one group per cat when nothing is
    confirmed yet; a number: k-means into that many groups. Crops without a
    bounding box or a current embedding are counted and left out."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}")
    in_cats, unlabeled, confirmed = _scan(raw_dir, cats, padding)
    pool, refs = _split(in_cats, unlabeled, confirmed, mode)
    if only is not None:
        pool = [im for im in pool if (im["folder"], im["filename"]) in only]
    boxed = [im for im in pool if im["sig"] is not None]
    projected = _projected(store)
    vecs, idx = _vectors(projected, boxed)
    members = [boxed[i] for i in idx]
    ref_vecs, ref_idx = _vectors(projected, refs)
    ref_cats = [refs[i]["folder"] for i in ref_idx]
    by_label = mode == "confirm" and k is None
    per_cat = k is None and bool(ref_cats) and not by_label
    k = len(cats) if k is None else k
    k = int(max(1, min(k, grouping.MAX_GROUPS, len(members) or 1)))
    groups = grouping.build_groups(
        vecs, [m["folder"] for m in members], k,
        ref=ref_vecs if len(ref_vecs) else None, ref_cats=ref_cats or None,
        confirm_mode=(mode == "confirm"), seed=seed,
        cats=cats if (per_cat or by_label) else None, by_label=by_label) if members else []
    return {
        "mode": mode,
        "model": store.path.stem,
        "k": len(groups),
        "per_cat": per_cat,
        "by_label": by_label,
        "cats": cats,
        "counts": {"images": len(pool), "grouped": len(members),
                   "no_bbox": len(pool) - len(boxed),
                   "not_described": len(boxed) - len(members)},
        "references": {c: ref_cats.count(c) for c in cats},
        "groups": [{
            "suggestion": g["suggestion"],
            "folders": g["folders"],
            "unsure": g.get("unsure", False),
            "members": [{"folder": members[m["i"]]["folder"],
                         "filename": members[m["i"]]["filename"],
                         "v": members[m["i"]]["sig"],
                         "sim": m["sim"], "flag": m["flag"]} for m in g["members"]],
        } for g in groups],
    }


def crop_preview(img_path: Path, padding: float, max_side: int = 200,
                 frame: bool = False) -> bytes | None:
    """JPEG of the image's cat (best bounding box plus padding), aspect kept,
    longest side max_side; with frame, the whole picture with the bounding
    box drawn. Made on request and cached by the browser, so nothing is
    written to the SD card. Small previews decode the image at half size."""
    best = best_detection(read_sidecar(img_path))
    if best is None:
        return None
    flag = cv2.IMREAD_REDUCED_COLOR_2 if max_side <= 300 and not frame else cv2.IMREAD_COLOR
    img = cv2.imread(str(img_path), flag)
    if img is None:
        return None
    h, w = img.shape[:2]
    x, y, bw, bh = best["bbox_norm"]
    if frame:
        out = img
        cv2.rectangle(out, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)),
                      (122, 168, 123), max(2, w // 400))
    else:
        x1 = max(0, int((x - bw * padding) * w))
        y1 = max(0, int((y - bh * padding) * h))
        x2 = min(w, int((x + bw * (1 + padding)) * w))
        y2 = min(h, int((y + bh * (1 + padding)) * h))
        if x2 <= x1 or y2 <= y1:
            return None
        out = img[y1:y2, x1:x2]
    scale = max_side / max(out.shape[:2])
    if scale < 1:
        out = cv2.resize(out, (max(1, round(out.shape[1] * scale)),
                               max(1, round(out.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


class GroupActions:
    """What the popup does to images, and undoing the last of it.

        confirm   mark images checked as they are (never moves a file)
        label     give images a cat (moves them; marks them checked)
        trash     move images to the trash folder

    The last action is remembered (one level, in memory) with what each image
    was before: its place and its review value. undo() puts that back."""

    ACTIONS = ("confirm", "label", "trash")

    def __init__(self, reviewer):
        self.reviewer = reviewer
        self._lock = threading.Lock()
        self._last: dict | None = None
        self._next_id = 1

    def apply(self, action: str, paths: list[Path], label: str | None = None) -> dict:
        if action not in self.ACTIONS:
            raise ValueError(f"Unknown action {action!r}")
        rv = self.reviewer
        with self._lock:
            before = [rv.review_value(p) if p.exists() else None for p in paths]
            if action == "confirm":
                rv.mark_reviewed_paths(paths)
                results = [{"status": "ok", "action": "confirmed"} if p.exists()
                           else {"status": "error", "message": "Image no longer exists"}
                           for p in paths]
            elif action == "label":
                results = rv.label_paths(paths, label)
            else:
                results = rv.trash_paths(paths)
            entries = []
            for p, value, r in zip(paths, before, results):
                if r.get("status") != "ok":
                    continue
                if action == "trash":
                    entries.append(("move", str(rv.trash_dir / r["trashed_as"]), str(p), value))
                elif action == "label" and r.get("action") == "labeled":
                    entries.append(("move", str(p.parent.parent / r["label"] / r["filename"]),
                                    str(p), value))
                else:
                    entries.append(("review", str(p), None, value))
            undo_id = self._next_id
            self._next_id += 1
            self._last = {"id": undo_id, "action": action, "label": label, "entries": entries}
        ok = sum(1 for r in results if r.get("status") == "ok")
        return {"results": results, "ok": ok, "failed": len(results) - ok,
                "undo": {"id": undo_id, "action": action, "label": label, "n": len(entries)}}

    def undo(self, undo_id: int) -> dict:
        with self._lock:
            last = self._last
            if not last or last["id"] != undo_id:
                return {"status": "error", "message": "Nothing to undo (only the last action can be)"}
            self._last = None
            reviews = [(Path(a), value) for kind, a, _, value in last["entries"] if kind == "review"]
            moves = [(Path(a), Path(b), value) for kind, a, b, value in last["entries"]
                     if kind == "move"]
            self.reviewer.set_review_values(reviews)
            moved = self.reviewer.move_back(moves)
        failed = sum(1 for r in moved if r.get("status") != "ok")
        return {"status": "ok", "undone": len(reviews) + len(moves) - failed, "failed": failed}
