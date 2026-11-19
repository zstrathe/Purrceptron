# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""Group by cat: k-means, suggestions and flags, the embedding store, the
embed job's bundle, and the popup's pools."""
import json
import sys
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from collect import group_labeling, grouping
from remote_training.bundle import PackagingError, build_bundle, images_to_embed
from remote_training.embeddings import EmbeddingStore, crop_signature, image_stamp, scan_images
from train import run_job

ROOT = Path(__file__).resolve().parent.parent
CATS = ["Cat1", "Cat2"]
T0 = datetime(2026, 11, 1, 8, 0, 0)
BOX = [0.2, 0.2, 0.5, 0.5]


def blobs(n_per, centers, noise=0.05, seed=0):
    """Unit-ish vectors around each center; returns (x, true labels)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for j, c in enumerate(centers):
        xs.append(np.asarray(c, np.float32) + noise * rng.standard_normal((n_per, len(c))))
        ys += [j] * n_per
    return np.concatenate(xs).astype(np.float32), np.array(ys)


def axes(k, d=16):
    return [np.eye(d, dtype=np.float32)[i] for i in range(k)]


def add_image(raw, folder, t, bbox=BOX, real=False):
    d = raw / folder
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{folder}_{t:%Y%m%d_%H%M%S}_000.jpg"
    if real:
        img = np.full((90, 160, 3), 120, np.uint8)
        cv2.imwrite(str(p), img)
    else:
        p.write_bytes(b"jpg")
    dets = [{"label": "cat", "confidence": 0.9, "bbox_norm": bbox}] if bbox else []
    p.with_suffix(".json").write_text(json.dumps({"detections": dets}))
    return p


def confirm(raw, paths):
    state_path = raw / ".review_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    for p in paths:
        state[f"{p.parent.name}/{p.name}"] = True
    state_path.write_text(json.dumps(state))


# ── k-means and groups ──────────────────────────────────────────

def test_kmeans_finds_separated_groups_and_is_deterministic():
    x, y = blobs(40, axes(3))
    a, _ = grouping.spherical_kmeans(grouping.unit(x), 3, seed=1)
    b, _ = grouping.spherical_kmeans(grouping.unit(x), 3, seed=1)
    assert np.array_equal(a, b)
    for j in range(3):          # each found group is one true group
        assert len(set(y[a == j])) == 1


def test_one_group_per_cat_with_an_unsure_group():
    x, y = blobs(30, axes(3))
    # Crop 0 sits halfway between Cat1 and Cat2: its neighbours can't agree.
    x[0] = (axes(3)[0] + axes(3)[1]) / 2
    ref, ref_y = blobs(20, axes(3), seed=1)
    cats = ["Cat1", "Cat2", "Cat3"]
    groups = grouping.build_groups(x, ["unlabeled"] * len(x), 99, ref=ref,
                                   ref_cats=[cats[j] for j in ref_y], cats=cats)
    named = [g for g in groups if not g["unsure"]]
    assert [g["suggestion"]["cat"] for g in named] == cats        # in the cats' order
    for g, j in zip(named, range(3)):
        assert all(y[m["i"]] == j for m in g["members"])
    in_unsure = [m["i"] for g in groups if g["unsure"] for m in g["members"]]
    in_named = {m["i"]: m["flag"] for g in named for m in g["members"]}
    # Either unsure, or kept with a cat but flagged as a split vote.
    assert in_unsure == [0] or in_named[0] == {"kind": "split_vote"}


def test_suggestions_and_flags():
    x, y = blobs(30, axes(2))
    ref, ref_y = blobs(20, axes(2), seed=1)
    ref_cats = [CATS[j] for j in ref_y]
    # Confirm mode: crop 0 (looks like Cat1) carries the label Cat2.
    folders = [CATS[j] for j in y]
    folders[0] = "Cat2"
    groups = grouping.build_groups(x, folders, 2, ref=ref, ref_cats=ref_cats, confirm_mode=True)
    assert sorted(g["suggestion"]["cat"] for g in groups) == CATS
    g1 = next(g for g in groups if g["suggestion"]["cat"] == "Cat1")
    flagged = [m for m in g1["members"] if m["flag"]]
    assert [m["i"] for m in flagged] == [0]
    assert flagged[0]["flag"] == {"kind": "labeled", "cat": "Cat2"}
    assert g1["members"][0]["i"] == 0            # flagged crops come first


def test_crop_that_looks_like_another_cat_is_flagged():
    # Group forced to hold both blobs (k=1): the Cat2 minority looks like Cat2.
    x, y = blobs(30, axes(2))
    x = np.concatenate([x[y == 0], x[y == 1][:3]])
    ref, ref_y = blobs(20, axes(2), seed=1)
    groups = grouping.build_groups(x, ["unlabeled"] * len(x), 1, ref=ref,
                                   ref_cats=[CATS[j] for j in ref_y])
    flags = {m["i"]: m["flag"] for m in groups[0]["members"]}
    assert groups[0]["suggestion"]["cat"] == "Cat1"
    assert all(flags[i] == {"kind": "looks_like", "cat": "Cat2"} for i in range(30, 33))
    assert not any(flags[i] for i in range(30))


def test_odd_one_out_without_references():
    x, _ = blobs(30, axes(2)[:1], noise=0.02)
    x = np.concatenate([x, axes(2)[1:]])   # one crop unlike the rest
    groups = grouping.build_groups(x, ["unlabeled"] * len(x), 1)
    assert groups[0]["suggestion"] is None
    odd = [m["i"] for m in groups[0]["members"] if m["flag"]]
    assert odd == [30]


# ── Embedding store ─────────────────────────────────────────────

def test_store_keys_survive_relabel_and_box_edits_go_stale(tmp_path):
    raw = tmp_path / "raw"
    p = add_image(raw, "unlabeled", T0)
    im = scan_images(raw, ["unlabeled"], 0.2)[0]
    store = EmbeddingStore(tmp_path / "emb" / "m.npz")
    assert store.missing([im]) == [im]
    store.add({im["stamp"]: (im["sig"], np.ones(4, np.float16))})
    assert store.missing([im]) == []
    # Relabel: same capture time, new folder and prefix.
    assert image_stamp(p) == image_stamp(raw / "Cat1" / p.name.replace("unlabeled", "Cat1"))
    # A redrawn bounding box (or other padding) needs a new embedding.
    assert crop_signature({"detections": [{"bbox_norm": [0.1, 0.2, 0.3, 0.4]}]}, 0.2) != im["sig"]
    assert crop_signature({"detections": []}, 0.2) is None
    assert crop_signature({"detections": [{"bbox_norm": BOX}]}, 0.1) != im["sig"]
    # Reloads from disk; keep= drops entries of images that are gone.
    again = EmbeddingStore(tmp_path / "emb" / "m.npz")
    vecs, idx = again.vectors([im])
    assert idx == [0] and vecs.shape == (1, 4)
    assert again.add({"20261101_090000_000": ("x", np.ones(4, np.float16))},
                     keep={"20261101_090000_000"}) == 1


# ── Embed job bundle ────────────────────────────────────────────

def test_embed_bundle_holds_only_missing_crops(tmp_path):
    raw = tmp_path / "raw"
    a = add_image(raw, "Cat1", T0, real=True)
    b = add_image(raw, "unlabeled", T0 + timedelta(minutes=1), real=True)
    add_image(raw, "unlabeled", T0 + timedelta(minutes=2), bbox=None, real=True)   # no box: skipped
    store = EmbeddingStore(tmp_path / "store.npz")
    done = scan_images(raw, ["Cat1"], 0.2)[0]
    store.add({done["stamp"]: (done["sig"], np.ones(4, np.float16))})
    cfg_path = tmp_path / "project.yaml"
    cfg = {"cats": CATS, "collection": {"output_dir": str(raw)}, "classifier": {"crop_padding": 0.2}}
    cfg_path.write_text(json.dumps(cfg))
    images, todo = images_to_embed(raw, CATS, 0.2, store)
    assert len(images) == 2 and [t["filename"] for t in todo] == [b.name]

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    tar, manifest = build_bundle("20261101-080000", job_dir, project_root=ROOT,
                                 config_path=cfg_path, config=cfg, python_exe=sys.executable,
                                 log=lambda s: None, task="embed", embedding_store=store)
    with tarfile.open(tar) as t:
        crops = [n for n in t.getnames() if n.startswith("crops/") and n.endswith(".jpg")]
    tar.unlink()
    assert crops == [f"crops/unlabeled/{b.name}"]
    items = json.loads((job_dir / "embed_items.json").read_text())
    assert list(items) == [f"unlabeled/{b.name}"]
    assert manifest["task"] == "embed"
    assert a.exists()

    store.add({t["stamp"]: (t["sig"], np.ones(4, np.float16)) for t in todo})
    with pytest.raises(PackagingError):
        build_bundle("20261101-080001", job_dir, project_root=ROOT,
                     config_path=cfg_path, config=cfg, python_exe=sys.executable,
                     log=lambda s: None, task="embed", embedding_store=store)


def test_run_job_knows_the_embed_task():
    proof, files = run_job._TASKS["embed"]
    assert proof == "embeddings.npz" and files == ("embeddings.npz",)


# ── The popup's pools ───────────────────────────────────────────

def test_pools_references_and_split(tmp_path):
    raw = tmp_path / "raw"
    rng = np.random.default_rng(0)
    store = EmbeddingStore(tmp_path / "store.npz")
    entries = {}
    confirmed, t = [], T0

    def add(folder, center, is_confirmed=False):
        nonlocal t
        t += timedelta(seconds=10)
        p = add_image(raw, folder, t)
        sig = crop_signature({"detections": [{"bbox_norm": BOX}]}, 0.2)
        entries[image_stamp(p)] = (sig, (center + 0.05 * rng.standard_normal(16)).astype(np.float16))
        if is_confirmed:
            confirmed.append(p)
        return p

    c1, c2 = axes(2)
    for _ in range(10):
        add("Cat1", c1, True)
        add("Cat2", c2, True)
    for _ in range(8):
        add("Cat1", c1)                      # unconfirmed, right label
    wrong = add("Cat1", c2)                  # unconfirmed, labeled Cat1 but looks like Cat2
    for _ in range(6):
        add("unlabeled", c2)
    add_image(raw, "unlabeled", t + timedelta(hours=1), bbox=None)
    confirm(raw, confirmed)
    store.add(entries)

    counts = group_labeling.pool_counts(raw, CATS, 0.2, store)
    assert counts["sort"] == {"images": 7, "no_bbox": 1, "not_described": 0, "ready": 6}
    assert counts["confirm"]["images"] == 9 and counts["missing_total"] == 0

    res = group_labeling.build("sort", raw, CATS, 0.2, store)
    assert res["per_cat"] is True
    assert res["references"] == {"Cat1": 10, "Cat2": 10}
    assert res["counts"]["grouped"] == 6 and res["counts"]["no_bbox"] == 1
    assert {g["suggestion"]["cat"] for g in res["groups"]} == {"Cat2"}

    # Confirm mode: one group per current label; the crop that looks like Cat2
    # stays in Cat1's group, flagged, so confirming the group never moves it.
    res = group_labeling.build("confirm", raw, CATS, 0.2, store)
    assert res["by_label"] is True
    assert [g["suggestion"]["cat"] for g in res["groups"]] == ["Cat1"]
    flags = {m["filename"]: m["flag"] for g in res["groups"] for m in g["members"]}
    assert flags[wrong.name] == {"kind": "looks_like", "cat": "Cat2"}

    res = group_labeling.build("confirm", raw, CATS, 0.2, store, k=2)
    assert res["per_cat"] is False
    by_file = {m["filename"]: m for g in res["groups"] for m in g["members"]}
    assert len(by_file) == 9
    assert by_file[wrong.name]["flag"]["kind"] in ("looks_like", "labeled")

    only = {(m["folder"], m["filename"]) for m in list(by_file.values())[:4]}
    part = group_labeling.build("confirm", raw, CATS, 0.2, store, k=2, only=only)
    assert part["counts"]["grouped"] == 4


def test_crop_and_frame_previews(tmp_path):
    p = add_image(tmp_path / "raw", "unlabeled", T0, real=True)     # 160x90 picture
    crop = cv2.imdecode(np.frombuffer(group_labeling.crop_preview(p, 0.0, 640), np.uint8), 1)
    assert crop.shape[1] == 80 and 44 <= crop.shape[0] <= 45   # the bounding box, never enlarged
    frame = cv2.imdecode(np.frombuffer(group_labeling.crop_preview(p, 0.0, 100, frame=True),
                                       np.uint8), 1)
    assert frame.shape[1] == 100                 # whole picture, scaled down
    add_image(tmp_path / "raw", "unlabeled", T0 + timedelta(seconds=1), bbox=None, real=True)
    assert group_labeling.crop_preview(
        tmp_path / "raw" / "unlabeled" / f"unlabeled_{T0 + timedelta(seconds=1):%Y%m%d_%H%M%S}_000.jpg",
        0.0) is None


# ── Applying and undoing ────────────────────────────────────────

def _reviewer(raw):
    from collect.label_review import LabelReviewApp
    return LabelReviewApp(raw, raw.parent / "trash", CATS, scope="all")


def test_confirm_only_marks_checked_and_undo_restores(tmp_path):
    raw = tmp_path / "raw"
    a = add_image(raw, "Cat1", T0)
    b = add_image(raw, "Cat1", T0 + timedelta(seconds=10))
    rv = _reviewer(raw)
    rv.set_review_values([(b, "skipped")])
    acts = group_labeling.GroupActions(rv)
    res = acts.apply("confirm", [a, b])
    assert res["ok"] == 2 and a.exists() and b.exists()          # nothing moved
    assert rv.review_value(a) is True and rv.review_value(b) is True
    assert acts.undo(res["undo"]["id"])["undone"] == 2
    assert rv.review_value(a) is None and rv.review_value(b) == "skipped"
    assert acts.undo(res["undo"]["id"])["status"] == "error"     # only once


def test_label_and_trash_undo_move_images_back(tmp_path):
    raw = tmp_path / "raw"
    a = add_image(raw, "Cat1", T0)
    c = add_image(raw, "Cat1", T0 + timedelta(seconds=20))
    rv = _reviewer(raw)
    acts = group_labeling.GroupActions(rv)
    res = acts.apply("label", [a], "Cat2")
    moved = raw / "Cat2" / a.name.replace("Cat1_", "Cat2_")
    assert not a.exists() and moved.exists() and rv.review_value(moved) is True
    assert acts.undo(res["undo"]["id"])["undone"] == 1
    assert a.exists() and a.with_suffix(".json").exists() and not moved.exists()
    assert rv.review_value(a) is None

    res = acts.apply("trash", [c])
    assert not c.exists()
    acts.undo(res["undo"]["id"])
    assert c.exists() and c.with_suffix(".json").exists()


def test_confirm_mode_groups_follow_the_labels(tmp_path):
    x, y = blobs(20, axes(2))
    ref, ref_y = blobs(10, axes(2), seed=1)
    folders = [CATS[j] for j in y]
    folders[0] = "Cat2"          # looks like Cat1, labeled Cat2: stays in Cat2's group
    groups = grouping.build_groups(x, folders, 0, ref=ref, ref_cats=[CATS[j] for j in ref_y],
                                   confirm_mode=True, cats=CATS, by_label=True)
    assert [g["suggestion"]["cat"] for g in groups] == CATS
    for g in groups:
        assert {folders[m["i"]] for m in g["members"]} == {g["suggestion"]["cat"]}
    g2 = groups[1]
    assert g2["members"][0] == {**g2["members"][0], "i": 0,
                                "flag": {"kind": "looks_like", "cat": "Cat1"}}
