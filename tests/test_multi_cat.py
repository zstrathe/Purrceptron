"""Pictures with more than one animal: naming the other one, and swapping."""
import json
import os

import pytest

from collect import multi_cat
from remote_training.test_set import TestSet, image_key
from utils import sidecars

A = [0.10, 0.10, 0.30, 0.40]      # the image's own bounding box
B = [0.55, 0.20, 0.35, 0.50]      # the other animal's


def _det(bbox, conf):
    return {"label": "cat", "confidence": conf, "bbox_norm": bbox}


def _image(raw, folder, name, meta):
    d = raw / folder
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_bytes(b"\xff\xd8 not really a jpeg")
    os.utime(p, (1_700_000_000, 1_700_000_000))
    p.with_suffix(".json").write_text(json.dumps(meta))
    return p


@pytest.fixture
def raw(tmp_path):
    return tmp_path / "raw"


def test_others_new_format(raw):
    p = _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg",
               {"detections": [_det(A, 0.9)], "other_detections": [_det(B, 0.6)]})
    others = multi_cat.other_detections(sidecars.read_sidecar(p))
    assert [o["bbox_norm"] for o in others] == [B]


def test_others_old_format_and_filters(raw):
    near_a = [0.11, 0.10, 0.30, 0.40]                     # same animal as A
    meta = {"detections": [_det(B, 0.5), _det(A, 0.9), _det(near_a, 0.4)],
            "other_detections": [{"label": "person", "confidence": 0.9,
                                  "bbox_norm": [0, 0, .1, .1]}, _det(B, 0.5)]}
    p = _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg", meta)
    others = multi_cat.other_detections(sidecars.read_sidecar(p))
    assert [o["bbox_norm"] for o in others] == [B]       # no duplicate, no person, not A


def test_name_other_makes_copy(raw):
    src = _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg",
                 {"detections": [_det(A, 0.9)], "other_detections": [_det(B, 0.6)],
                  "visit_id": 1.5})
    dest = multi_cat.add_copy(src, 0, "Cat2", raw)
    assert dest == raw / "Cat2" / "Cat2_20261101_101500_123.jpg"
    assert image_key(dest) == image_key(src)
    assert dest.stat().st_mtime == src.stat().st_mtime
    meta = sidecars.read_sidecar(dest)
    assert sidecars.best_detection(meta)["bbox_norm"] == B
    assert "visit_id" not in meta and meta["copied_from"] == "Cat1/" + src.name
    # Each now names the other.
    assert multi_cat.describe_one(src, raw)[0]["named"] == "Cat2"
    assert multi_cat.describe_one(dest, raw)[0]["named"] == "Cat1"
    both = multi_cat.describe_all([(p, sidecars.read_sidecar(p)) for p in (src, dest)])
    assert both[src][0]["named"] == "Cat2" and both[dest][0]["named"] == "Cat1"
    # Not twice, and not as the picture's own name.
    with pytest.raises(ValueError, match="already saved as Cat2"):
        multi_cat.add_copy(src, 0, "Cat3", raw)
    with pytest.raises(ValueError, match="Swap"):
        multi_cat.add_copy(dest, 0, "Cat2", raw)


def test_copy_lands_on_the_same_side_of_the_test_set(raw):
    src = _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg",
                 {"detections": [_det(A, 0.9)], "other_detections": [_det(B, 0.6)]})
    ts = TestSet(raw)
    ts.assign(["Cat1", "Cat2"], frac=0.5)
    side = ts.is_test(src)
    dest = multi_cat.add_copy(src, 0, "Cat2", raw)
    assert ts.assign(["Cat1", "Cat2"], frac=0.5) == 0     # nothing new to assign
    assert ts.is_test(dest) == side


@pytest.mark.parametrize("fmt", ["new", "old"])
def test_swap_and_reset(raw, fmt):
    meta = ({"detections": [_det(A, 0.9)], "other_detections": [_det(B, 0.6)]} if fmt == "new"
            else {"detections": [_det(A, 0.9), _det(B, 0.6)]})
    p = _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg", meta)
    multi_cat.swap(p, 0)
    m = sidecars.read_sidecar(p)
    assert sidecars.best_detection(m)["bbox_norm"] == B
    assert [o["bbox_norm"] for o in multi_cat.other_detections(m)] == [A]
    assert sidecars.clear_bbox(p) == "restored"
    m = sidecars.read_sidecar(p)
    assert sidecars.best_detection(m)["bbox_norm"] == A
    assert [o["bbox_norm"] for o in multi_cat.other_detections(m)] == [B]


def test_bad_index(raw):
    p = _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg", {"detections": [_det(A, 0.9)]})
    assert multi_cat.describe_one(p, raw) == []
    with pytest.raises(ValueError):
        multi_cat.add_copy(p, 0, "Cat2", raw)
    with pytest.raises(ValueError):
        multi_cat.swap(p, 0)


def test_dismiss_and_reset(raw):
    whole = [0.0, 0.0, 0.98, 0.98]
    p = _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg",
               {"detections": [_det(A, 0.9), _det(whole, 0.4)]})
    assert len(multi_cat.describe_one(p, raw)) == 1
    multi_cat.dismiss(p, 0)
    assert multi_cat.describe_one(p, raw) == []
    m = sidecars.read_sidecar(p)
    assert sidecars.best_detection(m)["bbox_norm"] == A          # crop unchanged
    assert sidecars.clear_bbox(p) == "restored"
    assert len(multi_cat.describe_one(p, raw)) == 1
    assert sidecars.clear_bbox(p) == "kept_pi"                   # nothing left to undo


def test_no_swap_onto_a_named_cat(raw):
    src = _image(raw, "Cat1", "Cat1_20261101_101500_123.jpg",
                 {"detections": [_det(A, 0.9)], "other_detections": [_det(B, 0.6)]})
    multi_cat.add_copy(src, 0, "Cat2", raw)
    with pytest.raises(ValueError, match="Cat2"):
        multi_cat.swap(src, 0, raw)
