# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""Group cat crops that look alike, for labeling whole groups at once.

Input: crop embeddings (remote_training/embeddings.py). Crops are grouped with
spherical k-means (k-means on unit vectors, so similarity is the cosine).

Groups are deliberately more than the number of cats: with DINOv2 embeddings
of this project's crops, 3 groups put 98.5% of crops with their own cat and
10 groups 99.5%. Several groups per cat are fine, since each is named on its
own.

When some crops are already confirmed, each crop also gets a suggested cat
from its nearest confirmed crops, and each group the cat most of its crops
suggest. Crops that look out of place are flagged; the popup leaves flagged
crops out until the user puts them back:

    looks_like   its own nearest confirmed crops clearly point to another cat
    labeled      (Confirm mode) its current label isn't the group's cat
    odd          much less like the group than the rest of it

Numpy only, so it runs in the dashboard process.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

MAX_GROUPS = 40
PER_GROUP = 250             # automatic group count: about one group per this many crops
NEIGHBOURS = 10
LOOKS_LIKE_SHARE = 0.6      # a crop's own vote this sure of another cat flags it
ODD_MADS = 4.0              # flagged as odd beyond this many robust deviations
DIMS = 128                  # vectors are projected to this many dimensions first


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def auto_k(n: int, n_cats: int) -> int:
    """Default number of groups: at least one per cat, about one per
    PER_GROUP crops, never more than MAX_GROUPS or than there are crops."""
    if n <= 0:
        return 0
    return int(min(n, MAX_GROUPS, max(n_cats, 2, -(-n // PER_GROUP))))


def projection(x: np.ndarray, dims: int = DIMS, sample: int = 1500,
               seed: int = 0) -> np.ndarray | None:
    """[d, dims] basis of the directions the unit vectors x vary most in
    (uncentered PCA, so cosine similarities are kept), from a randomized SVD
    of a sample. None when x is small enough already. Grouping in 128
    dimensions instead of DINOv2's 1000 gave the same groups and flags on this
    project's crops, and is about 5x faster: it matters on the Pi, whose numpy
    is slow at large matrix products."""
    if x.shape[1] <= dims or len(x) <= dims:
        return None
    rng = np.random.default_rng(seed)
    s = x[rng.choice(len(x), min(sample, len(x)), replace=False)]
    q, _ = np.linalg.qr(s.T @ rng.standard_normal((len(s), dims + 16)).astype(np.float32))
    for _ in range(2):                              # power iterations sharpen the basis
        q, _ = np.linalg.qr(s.T @ (s @ q))
    _, _, vt = np.linalg.svd(s @ q, full_matrices=False)
    return (q @ vt.T)[:, :dims].astype(np.float32)


def spherical_kmeans(x: np.ndarray, k: int, seed: int = 0, n_init: int = 2,
                     iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """(labels [n], centers [k, d]) for unit vectors x. k-means++ seeding;
    the run with the highest total similarity wins. Deterministic for a seed."""
    n = len(x)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = np.empty((k, x.shape[1]), np.float32)
        centers[0] = x[rng.integers(n)]
        dist = 1.0 - x @ centers[0]
        for j in range(1, k):
            p = np.clip(dist, 0, None) ** 2
            total = p.sum()
            idx = rng.choice(n, p=p / total) if total > 0 else rng.integers(n)
            centers[j] = x[idx]
            dist = np.minimum(dist, 1.0 - x @ centers[j])
        labels = np.full(n, -1)
        for _ in range(iters):
            new = (x @ centers.T).argmax(1)
            if np.array_equal(new, labels):
                break
            labels = new
            onehot = np.zeros((n, k), np.float32)
            onehot[np.arange(n), labels] = 1
            sums = onehot.T @ x                       # one product, not k masked copies
            for j in range(k):
                norm = np.linalg.norm(sums[j])
                if onehot[:, j].any() and norm > 0:
                    centers[j] = sums[j] / norm
                else:   # empty group: restart it on the crop that fits worst
                    worst = (x * centers[labels]).sum(1).argmin()
                    centers[j] = x[worst]
                    labels[worst] = j
        fit = float((x * centers[labels]).sum())
        if best is None or fit > best[0]:
            best = (fit, labels.copy(), centers.copy())
    return best[1], best[2]


def suggest(query: np.ndarray, ref: np.ndarray, ref_cats: list[str],
            k: int = NEIGHBOURS) -> tuple[list[str | None], np.ndarray]:
    """For each query vector, the cat most of its k nearest reference vectors
    belong to, and that cat's share of the vote. Unit vectors in."""
    if len(ref) == 0 or len(query) == 0:
        return [None] * len(query), np.zeros(len(query))
    k = min(k, len(ref))
    cats = np.array(ref_cats)
    out_cat: list[str | None] = []
    out_share = np.zeros(len(query))
    for start in range(0, len(query), 512):         # bounded memory on the Pi
        sims = query[start:start + 512] @ ref.T
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for row, idx in enumerate(nn):
            cat, votes = Counter(cats[idx]).most_common(1)[0]
            out_cat.append(str(cat))
            out_share[start + row] = votes / k
    return out_cat, out_share


def _odd(sims: np.ndarray) -> np.ndarray:
    """Members far below the group's typical similarity to its centre."""
    if len(sims) < 8:
        return np.zeros(len(sims), bool)
    med = np.median(sims)
    mad = np.median(np.abs(sims - med)) * 1.4826
    return sims < med - ODD_MADS * max(mad, 0.01)


def build_groups(vectors: np.ndarray, folders: list[str], k: int,
                 ref: np.ndarray | None = None, ref_cats: list[str] | None = None,
                 confirm_mode: bool = False, seed: int = 0) -> list[dict]:
    """Group the crops. vectors: [n, d] (any scale); folders: each crop's
    current folder; ref / ref_cats: confirmed crops' vectors and cats.

    Returns groups, biggest first: {members: [{i, sim, flag}], suggestion:
    {cat, share, source} | None, folders: {folder: n}}. Members are ordered
    flagged first, then least typical first; i indexes the input."""
    x = unit(vectors)
    if len(x) == 0:
        return []
    has_ref = ref is not None and ref_cats is not None and len(ref) > 0
    r = unit(ref) if has_ref else None
    basis = projection(np.concatenate([x, r]) if has_ref else x, seed=seed)
    if basis is not None:
        x = unit(x @ basis)
        r = unit(r @ basis) if has_ref else None
    labels, centers = spherical_kmeans(x, k, seed=seed)
    sims = (x * centers[labels]).sum(1)
    own_cat, own_share = (suggest(x, r, ref_cats) if has_ref
                          else ([None] * len(x), np.zeros(len(x))))
    groups = []
    for j in range(centers.shape[0]):
        idx = np.flatnonzero(labels == j)
        if not len(idx):
            continue
        folder_mix = Counter(folders[i] for i in idx)
        suggestion = None
        if has_ref:
            votes = Counter(own_cat[i] for i in idx)
            cat, n = votes.most_common(1)[0]
            suggestion = {"cat": cat, "share": n / len(idx), "source": "neighbours"}
        elif confirm_mode:
            cat, n = folder_mix.most_common(1)[0]
            suggestion = {"cat": cat, "share": n / len(idx), "source": "labels"}
        odd = _odd(sims[idx])
        members = []
        for pos, i in enumerate(idx):
            flag = None
            gcat = suggestion["cat"] if suggestion else None
            if gcat and own_cat[i] and own_cat[i] != gcat and own_share[i] >= LOOKS_LIKE_SHARE:
                flag = {"kind": "looks_like", "cat": own_cat[i]}
            elif confirm_mode and gcat and folders[i] != gcat:
                flag = {"kind": "labeled", "cat": folders[i]}
            elif odd[pos]:
                flag = {"kind": "odd"}
            members.append({"i": int(i), "sim": round(float(sims[i]), 4), "flag": flag})
        members.sort(key=lambda m: (m["flag"] is None, m["sim"]))
        groups.append({"members": members, "suggestion": suggestion,
                       "folders": dict(folder_mix)})
    groups.sort(key=lambda g: -len(g["members"]))
    return groups
