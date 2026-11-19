"""Pictures with more than one animal: a copy for each other one drawn."""
import json
import os

import pytest

from collect import multi_cat
from remote_training.test_set import TestSet, image_key
from utils import sidecars

A = [0.10, 0.10, 0.30, 0.40]      # the image's own bounding box
B = [0.55, 0.20, 0.35, 0.50]      # the other animal's, drawn on the Label tab


def _image(raw, folder, name, meta):
    d = raw / folder
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_bytes(b"\xff\xd8 not really a jpeg")
    os.utime(p, (1_700_000_000, 1_700_000_000))
    if meta is not None:
        p.with_suffix(".json").write_text(json.dumps(meta))
    return p


@pytest.fixture
def raw(tmp_path):
    return tmp_path / "raw"


@pytest.fixture
def src(raw):
    return _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg",
                  {"detections": [{"label": "cat", "confidence": 0.9, "bbox_norm": A}],
                   "other_detections": [{"label": "cat", "confidence": 0.4, "bbox_norm": B}],
                   "visit_id": 1.5})


def test_copy_for_the_other_cat(raw, src):
    dest = multi_cat.add_copy(src, B, "Cat2", raw)
    assert dest == raw / "Cat2" / "Cat2_20261101_101500_123.jpg"
    assert image_key(dest) == image_key(src)
    assert dest.stat().st_mtime == src.stat().st_mtime
    meta = sidecars.read_sidecar(dest)
    best = sidecars.best_detection(meta)
    assert best["bbox_norm"] == B and best["source"] == "manual"
    assert meta["other_detections"][0]["bbox_norm"] == A
    assert "visit_id" not in meta and meta["copied_from"] == "Cat1/" + src.name
    assert sidecars.best_detection(sidecars.read_sidecar(src))["bbox_norm"] == A   # untouched
    # Each shows the other's bounding box.
    assert multi_cat.others_of(src, raw) == [{**sidecars.to_center(B), "cat": "Cat2"}]
    assert multi_cat.others_of(dest, raw) == [{**sidecars.to_center(A), "cat": "Cat1"}]
    both = multi_cat.describe_all([(p, sidecars.read_sidecar(p)) for p in (src, dest)])
    assert both[src][0]["cat"] == "Cat2" and both[dest][0]["cat"] == "Cat1"


def test_refuses_own_animal_and_repeats(raw, src):
    with pytest.raises(ValueError, match="own animal"):
        multi_cat.add_copy(src, [0.11, 0.1, 0.3, 0.4], "Cat2", raw)
    multi_cat.add_copy(src, B, "Cat2", raw)
    with pytest.raises(ValueError, match="saved as Cat2"):
        multi_cat.add_copy(src, [0.56, 0.2, 0.35, 0.5], "Cat3", raw)
    with pytest.raises(ValueError, match="already has a picture"):
        multi_cat.add_copy(src, [0.0, 0.6, 0.2, 0.3], "Cat2", raw)


def test_image_without_a_sidecar(raw):
    p = _image(raw, "unlabeled", "unlabeled_20261101_101500_123.jpg", None)
    dest = multi_cat.add_copy(p, B, "Cat2", raw)
    assert sidecars.best_detection(sidecars.read_sidecar(dest))["bbox_norm"] == B


def test_copy_lands_on_the_same_side_of_the_test_set(raw, src):
    ts = TestSet(raw)
    ts.assign(["Cat1", "Cat2"], frac=0.5)
    side = ts.is_test(src)
    dest = multi_cat.add_copy(src, B, "Cat2", raw)
    assert ts.assign(["Cat1", "Cat2"], frac=0.5) == 0     # nothing new to assign
    assert ts.is_test(dest) == side
