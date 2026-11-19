# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""Build a job bundle on the Pi.

Packs the job's input, a copy of train/ and utils/, and a manifest into one
.tar.gz. The input depends on the task (see train/run_job.py for the layout
the remote side expects):

    train     crops of the labeled images in data/raw/<cat>/, split by session;
              test-set images (remote_training/test_set.py) are left out and
              kept on the Pi in <job_dir>/test/ for scoring the model
    crossval  the same crops, not split
    detect    full images in data/raw/ that have no bounding box yet
    embed     crops of unlabeled and person-confirmed images whose embedding
              the Pi doesn't have yet (remote_training/embeddings.py), for
              sorting unlabeled images by cat
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Callable

from remote_training.embeddings import EmbeddingStore, scan_images
from remote_training.test_set import confirmed_relpaths, load_assigned, settings_from
from utils.config import resolve_path
from utils.runtime_paths import ram_dir_with_room
from utils.sidecars import has_bbox

_IMG_EXT = {".jpg", ".jpeg"}

TASKS = ("train", "crossval", "detect", "embed")


class PackagingError(RuntimeError):
    pass


def pi_torch_version() -> str:
    """Torch version of this venv, read without importing torch."""
    try:
        return metadata.version("torch")
    except metadata.PackageNotFoundError:
        return ""


def pi_executorch_version() -> str:
    """ExecuTorch runtime version of this venv ('' if it is not installed)."""
    try:
        return metadata.version("executorch")
    except metadata.PackageNotFoundError:
        return ""


def _images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in _IMG_EXT) if d.is_dir() else []


def count_trainable_images(raw_dir: Path, cats: list[str],
                           config: dict | None = None) -> dict[str, dict[str, int]]:
    """Per cat: labeled images; how many have a bounding box (only those can
    be cropped and used for training); of those, how many a person confirmed
    outside the test set (what automatic retraining trains on), and how many
    confirmed ones are in the test set (what models are scored on)."""
    gap, frac = settings_from(config or {})
    test_set = load_assigned(raw_dir, cats, gap, frac, save=False)
    confirmed = confirmed_relpaths(raw_dir)
    counts = {}
    for cat in cats:
        imgs = _images(raw_dir / cat)
        boxed = [p for p in imgs if has_bbox(p)]
        ok = [p for p in boxed if f"{cat}/{p.name}" in confirmed]
        test = sum(1 for p in ok if test_set.is_test(p))
        counts[cat] = {"images": len(imgs), "with_bbox": len(boxed),
                       "confirmed": len(ok) - test, "test": test}
    return counts


def set_aside_test(crop_dir: Path, test_dir: Path, raw_dir: Path, cats: list[str],
                   config: dict, confirmed_only: bool = False) -> dict:
    """Before the train/val split: move the crops of test-set images out of
    crop_dir (the confirmed ones into test_dir/<cat>/, for scoring; the rest
    are dropped), and with confirmed_only also drop crops of images no person
    confirmed. Saves the test set's new assignments.
    Returns {"test": {cat: n}, "unconfirmed_dropped": n}."""
    gap, frac = settings_from(config)
    test_set = load_assigned(raw_dir, cats, gap, frac)
    confirmed = confirmed_relpaths(raw_dir)
    test_counts = {}
    dropped = 0
    for cat in cats:
        test_counts[cat] = 0
        for crop in _images(crop_dir / cat):
            is_confirmed = f"{cat}/{crop.name}" in confirmed
            if test_set.is_test(crop):
                if is_confirmed:
                    dst = test_dir / cat / crop.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(crop, dst)      # the real bytes, not the cache link
                    test_counts[cat] += 1
                crop.unlink()
            elif confirmed_only and not is_confirmed:
                crop.unlink()
                dropped += 1
    return {"test": test_counts, "unconfirmed_dropped": dropped}


def images_missing_bbox(raw_dir: Path, cats: list[str]) -> list[Path]:
    """Images in the cat folders and unlabeled/ that have no bounding box."""
    return [p for folder in (*cats, "unlabeled") for p in _images(raw_dir / folder)
            if not has_bbox(p)]


def images_to_embed(raw_dir: Path, cats: list[str], padding: float,
                    store: EmbeddingStore) -> tuple[list[dict], list[dict]]:
    """(all images with a bounding box in the cat folders and unlabeled/,
    the ones still to describe). Only unlabeled images are grouped, and
    person-confirmed ones are what they are compared with, so only those two
    kinds are described."""
    images = [im for im in scan_images(raw_dir, [*cats, "unlabeled"], padding)
              if im["sig"] is not None]
    confirmed = confirmed_relpaths(raw_dir)
    wanted = [im for im in images if im["folder"] == "unlabeled"
              or f"{im['folder']}/{im['filename']}" in confirmed]
    return images, store.missing(wanted)


def low_priority_prefix(config: dict) -> list[str]:
    """nice, and keep off the classifier's dedicated core, so packaging does
    not slow live detection."""
    prefix = []
    if shutil.which("nice"):
        prefix += ["nice", "-n", "10"]
    clf_core = config.get("classifier", {}).get("cpu_core")
    n = os.cpu_count() or 1
    if shutil.which("taskset") and clf_core is not None and n > 1:
        cpus = [str(c) for c in range(n) if c != clf_core]
        prefix += ["taskset", "-c", ",".join(cpus)]
    return prefix


def _run(label: str, cmd: list[str], cwd: Path, log: Callable[[str], None],
         should_stop: Callable[[], bool]) -> None:
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        log(line.rstrip())
        if should_stop():
            proc.kill()
            proc.wait()
            raise PackagingError("Cancelled")
    rc = proc.wait()
    if rc != 0:
        raise PackagingError(f"{label} failed with exit code {rc}")


def _git_commit(project_root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=project_root,
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def _tree_bytes(path: Path) -> int:
    """Bytes of a file, or of all files under a folder (following links, as
    the tar does)."""
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _count_split(dataset_dir: Path, cats: list[str]) -> dict:
    return {split: {cat: len(_images(dataset_dir / split / cat)) for cat in cats}
            for split in ("train", "val")}


def build_bundle(
    job_id: str,
    job_dir: Path,
    *,
    project_root: Path,
    config_path: Path,
    config: dict,
    python_exe: str,
    log: Callable[[str], None],
    should_stop: Callable[[], bool] = lambda: False,
    task: str = "train",
    cv_folds: int | None = None,
    confirmed_only: bool = False,
    embedding_store: EmbeddingStore | None = None,
) -> tuple[Path, dict]:
    """Prepare the task's input and pack it. Returns (bundle_tar, manifest).

    confirmed_only (train): train only on images a person confirmed.
    embedding_store (embed): which embeddings the Pi already has.

    The bundle is written to RAM (/dev/shm) when it fits, so it never touches
    the SD card; the caller deletes it after uploading.
    """
    if task not in TASKS:
        raise PackagingError(f"Unknown task {task!r}")
    cats: list[str] = config["cats"]
    tc = config.get("classifier_training", {})
    raw_dir = resolve_path(config.get("collection", {}).get("output_dir", "data/raw"),
                           project_root)
    crop_dir = job_dir / "cropped"
    dataset_dir = job_dir / "dataset"
    padding = config.get("classifier", {}).get("crop_padding", 0.20)
    prefix = low_priority_prefix(config)
    manifest = {
        "job_id": job_id,
        "task": task,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cats": cats,
        "classifier_training": tc,
        "crop_padding": padding,
        "pi_torch_version": pi_torch_version(),
        "pi_executorch_version": pi_executorch_version(),
        "git_commit": _git_commit(project_root),
    }
    # (path inside the bundle, path on disk)
    payload: list[tuple[str, Path]] = []

    if task in ("train", "crossval"):
        log(f"Cropping labeled images from {raw_dir} (padding {padding})")
        _run("crop_images.py", prefix + [python_exe, "-u", "train/crop_images.py",
                       "--input-dir", str(raw_dir), "--output-dir", str(crop_dir),
                       "--padding", str(padding), "--config", str(config_path),
                       "--cache-dir", str(project_root / "data" / "crop_cache")],
             project_root, log, should_stop)

    if task == "train":
        aside = set_aside_test(crop_dir, job_dir / "test", raw_dir, cats, config,
                               confirmed_only=confirmed_only)
        manifest["excludes_test_set"] = True
        manifest["confirmed_only"] = confirmed_only
        manifest["test_counts"] = aside["test"]
        log(f"Test set (never trained on): {sum(aside['test'].values())} confirmed images"
            + (f"; {aside['unconfirmed_dropped']} unconfirmed images left out"
               if confirmed_only else ""))
        log("Splitting into train/val by capture session")
        _run("prepare_classifier_dataset.py", prefix + [python_exe, "-u", "train/prepare_classifier_dataset.py",
                       "--source-dir", str(crop_dir), "--output-dir", str(dataset_dir),
                       "--config", str(config_path)],
             project_root, log, should_stop)
        split = _count_split(dataset_dir, cats)
        empty = [c for c in cats if not split["train"][c] or not split["val"][c]]
        if empty:
            raise PackagingError("No train or val images for: " + ", ".join(empty) +
                                 ". Each cat needs images from at least two capture sessions.")
        manifest["split_counts"] = split
        total = sum(sum(v.values()) for v in split.values())
        payload.append(("dataset", dataset_dir))
    elif task == "crossval":
        folds = int(cv_folds or tc.get("cv_folds", 5))
        counts = {cat: len(_images(crop_dir / cat)) for cat in cats}
        short = [c for c, n in counts.items() if n < folds]
        if short:
            raise PackagingError(f"{folds}-fold cross-validation needs at least {folds} "
                                 "cropped images per cat; too few for: " + ", ".join(short))
        manifest["cv_folds"] = folds
        manifest["crop_counts"] = counts
        total = sum(counts.values())
        payload.append(("cropped", crop_dir))
    elif task == "embed":
        if embedding_store is None:
            raise PackagingError("No embedding store given")
        _, todo = images_to_embed(raw_dir, cats, padding, embedding_store)
        if not todo:
            raise PackagingError("Every image with a bounding box is already described.")
        rels = [f"{im['folder']}/{im['filename']}" for im in todo]
        list_file = job_dir / "embed_list.txt"
        list_file.write_text("\n".join(rels) + "\n")
        # What the Pi needs to store each returned vector (kept out of the
        # manifest and the job state, which are rewritten often).
        (job_dir / "embed_items.json").write_text(json.dumps(
            {rel: [im["stamp"], im["sig"]] for rel, im in zip(rels, todo)}))
        log(f"{len(todo)} images to describe; cropping them (padding {padding})")
        _run("crop_images.py", prefix + [python_exe, "-u", "train/crop_images.py",
                       "--input-dir", str(raw_dir), "--output-dir", str(crop_dir),
                       "--padding", str(padding), "--config", str(config_path),
                       "--list", str(list_file)],
             project_root, log, should_stop)
        list_file.unlink(missing_ok=True)
        total = sum(1 for _ in crop_dir.rglob("*.jpg")) if crop_dir.is_dir() else 0
        if not total:
            raise PackagingError("None of the images could be cropped.")
        manifest["embed_model"] = embedding_store.path.stem
        payload.append(("crops", crop_dir))
    else:
        missing = images_missing_bbox(raw_dir, cats)
        if not missing:
            raise PackagingError("Every image already has a bounding box.")
        manifest["images"] = [p.relative_to(raw_dir).as_posix() for p in missing]
        total = len(missing)
        log(f"{total} images without a bounding box")
        payload += [(f"images/{p.relative_to(raw_dir).as_posix()}", p) for p in missing]

    (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    payload_bytes = sum(_tree_bytes(path) for _, path in payload)
    ram_dir = ram_dir_with_room(payload_bytes + 50_000_000)    # + code and tar overhead
    bundle_tar = (ram_dir / f"bundle-{job_id}.tar.gz") if ram_dir else job_dir / "bundle.tar.gz"
    log(f"Packing bundle ({'in RAM' if ram_dir else 'on disk'})")
    t0 = time.time()

    def _skip_cache(ti: tarfile.TarInfo):
        return None if "__pycache__" in ti.name else ti

    if ram_dir:
        # Only one job runs at a time, so other bundles here are leftovers of a
        # run that was killed before cleaning up; they would only hold RAM.
        for stale in ram_dir.glob("bundle-*.tar.gz"):
            stale.unlink(missing_ok=True)
    try:
        # dereference: the split script symlinks crops instead of copying them.
        # compresslevel 1: JPEGs don't compress further, so a higher level only
        # costs Pi CPU time; any gzip reader (tar xzf, tarfile "r:*") reads it.
        with tarfile.open(bundle_tar, "w:gz", compresslevel=1, dereference=True) as tar:
            tar.add(job_dir / "manifest.json", arcname="manifest.json")
            for arcname, path in payload:
                if should_stop():
                    raise PackagingError("Cancelled")
                tar.add(path, arcname=arcname)
            for pkg in ("train", "utils"):
                tar.add(project_root / pkg, arcname=f"code/{pkg}", filter=_skip_cache)
    except BaseException:
        bundle_tar.unlink(missing_ok=True)
        raise
    shutil.rmtree(crop_dir, ignore_errors=True)
    shutil.rmtree(dataset_dir, ignore_errors=True)

    size_mb = bundle_tar.stat().st_size / 1_048_576
    noun = "images" if task == "detect" else "crops"
    log(f"Bundle ready: {total} {noun}, {size_mb:.1f} MB ({time.time() - t0:.0f}s to pack)")
    manifest["bundle_mb"] = round(size_mb, 1)
    return bundle_tar, manifest


def safe_extract(tar_path: Path, dest: Path) -> None:
    """Extract a tarball, refusing absolute paths, '..', and links that
    point outside dest."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tar:
        try:
            tar.extractall(dest, filter="data")
            return
        except TypeError:
            pass  # Python without extraction filters: check members by hand
        root = dest.resolve()
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if not (target == root or root in target.parents) or m.issym() or m.islnk() \
                    or m.isdev():
                raise PackagingError(f"Unsafe path in archive: {m.name}")
        tar.extractall(dest)
