# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""Group cat crops that look alike, for labeling whole groups at once.

Input: crop embeddings (remote_training/embeddings.py). Three ways to group:

    by label  (Confirm mode) one group per current label: the labels the
              classifier wrote are kept unless a person changes them, and the
              embedding only orders the crops and flags the doubtful ones.

    per cat   (the default once some crops are confirmed) each crop joins the
              cat most of its nearest confirmed crops are; crops whose
              neighbours don't agree well enough go to an "unsure" group.
              Measured on this project's crops (92% infrared): 99.6% of crops
              land with their own cat.
    k-means   spherical k-means (on unit vectors, so similarity is the
              cosine) into k groups: with no confirmed crops yet, or when the
              user asks for more, smaller groups. With DINOv2 embeddings, 3
              groups put 98.5% of crops with their own cat and 10 groups 99.5%.

When some crops are confirmed, each crop also gets a suggested cat from its
nearest confirmed crops, and each group the cat most of its crops suggest.
Crops that look out of place are flagged; the popup leaves flagged crops out
until the user puts them back:

    looks_like   its own nearest confirmed crops clearly point to another cat
    split_vote   its nearest confirmed crops disagree (per-cat grouping)
    labeled      (Confirm mode) its current label isn't the group's cat
    odd          much less like the group than the rest of it

Numpy only, so it runs in the dashboard process.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

MAX_GROUPS = 40
NEIGHBOURS = 10
LOOKS_LIKE_SHARE = 0.6      # a crop's own vote this sure of another cat flags it
SURE_SHARE = 0.7            # per cat: a weaker vote than this goes to "unsure"
SPLIT_SHARE = 0.9           # per cat: a vote below this is flagged split_vote
ODD_MADS = 4.0              # flagged as odd beyond this many robust deviations
DIMS = 128                  # vectors are projected to this many dimensions first


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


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
                 confirm_mode: bool = False, seed: int = 0,
                 cats: list[str] | None = None, by_label: bool = False) -> list[dict]:
    """Group the crops. vectors: [n, d] (any scale); folders: each crop's
    current folder; ref / ref_cats: confirmed crops' vectors and cats.
    by_label (with cats): one group per current folder, in the order of cats.
    Otherwise, with cats given and confirmed crops to compare with, one group
    per cat (plus "unsure"), and k is ignored; else k-means into k groups.

    Returns groups: {members: [{i, sim, flag}], suggestion: {cat, share,
    source} | None, folders: {folder: n}, unsure: bool}; per cat in the order
    of cats, otherwise biggest first. Members are ordered flagged first, then
    least typical first; i indexes the input."""
    x = unit(vectors)
    if len(x) == 0:
        return []
    has_ref = ref is not None and ref_cats is not None and len(ref) > 0
    r = unit(ref) if has_ref else None
    basis = projection(np.concatenate([x, r]) if has_ref else x, seed=seed)
    if basis is not None:
        x = unit(x @ basis)
        r = unit(r @ basis) if has_ref else None
    own_cat, own_share = (suggest(x, r, ref_cats) if has_ref
                          else ([None] * len(x), np.zeros(len(x))))
    per_cat = bool(cats) and has_ref and not by_label
    if by_label and cats:
        order = list(cats)
        labels = np.array([order.index(f) if f in order else len(order) for f in folders])
        n_groups = len(order) + 1
    elif per_cat:
        order = list(cats)
        labels = np.array([order.index(c) if c in order and s >= SURE_SHARE else len(order)
                           for c, s in zip(own_cat, own_share)])
        n_groups = len(order) + 1
    else:
        labels, _ = spherical_kmeans(x, k, seed=seed)
        n_groups = int(labels.max()) + 1
    groups = []
    for j in range(n_groups):
        idx = np.flatnonzero(labels == j)
        if not len(idx):
            continue
        centre = x[idx].sum(0)
        centre /= max(np.linalg.norm(centre), 1e-12)
        sims = x[idx] @ centre
        folder_mix = Counter(folders[i] for i in idx)
        unsure = per_cat and j == len(cats)
        suggestion = None
        if by_label and cats:
            label = cats[j] if j < len(cats) else folder_mix.most_common(1)[0][0]
            agree = np.mean([own_cat[i] == label for i in idx]) if has_ref else None
            suggestion = {"cat": label, "share": None if agree is None else float(agree),
                          "source": "label"}
        elif per_cat and not unsure:
            suggestion = {"cat": cats[j], "share": float(np.mean(own_share[idx])),
                          "source": "neighbours"}
        elif has_ref and not unsure:
            cat, n = Counter(own_cat[i] for i in idx).most_common(1)[0]
            suggestion = {"cat": cat, "share": n / len(idx), "source": "neighbours"}
        elif confirm_mode and not unsure:
            cat, n = folder_mix.most_common(1)[0]
            suggestion = {"cat": cat, "share": n / len(idx), "source": "labels"}
        gcat = suggestion["cat"] if suggestion else None
        odd = _odd(sims)
        members = []
        for pos, i in enumerate(idx):
            flag = None
            if gcat and own_cat[i] and own_cat[i] != gcat and own_share[i] >= LOOKS_LIKE_SHARE:
                flag = {"kind": "looks_like", "cat": own_cat[i]}
            elif confirm_mode and gcat and folders[i] != gcat:
                flag = {"kind": "labeled", "cat": folders[i]}
            elif (per_cat or by_label) and gcat and own_cat[i] and own_share[i] < SPLIT_SHARE:
                flag = {"kind": "split_vote"}
            elif odd[pos]:
                flag = {"kind": "odd"}
            members.append({"i": int(i), "sim": round(float(sims[pos]), 4), "flag": flag})
        # Most doubtful first: looks like another cat, then a split vote, then odd.
        rank = {"looks_like": 0, "labeled": 0, "split_vote": 1, "odd": 2}
        members.sort(key=lambda m: (rank.get((m["flag"] or {}).get("kind"), 3), m["sim"]))
        groups.append({"members": members, "suggestion": suggestion,
                       "folders": dict(folder_mix), "unsure": unsure})
    if not per_cat and not by_label:
        groups.sort(key=lambda g: -len(g["members"]))
    return groups
