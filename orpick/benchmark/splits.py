"""Benchmark splits (ORPick §6.3): grouped, leakage-aware, plus OOD splits.

Splitting is by GROUP (family / domain / size), never by raw instance, so that instances
of the same template never straddle train/test (the §7.4 leakage ablation contrasts grouped
vs random-instance splits to expose this).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..core.types import Context


@dataclass
class SplitDescriptor:
    uid: str
    family: str
    domain: str
    size: int


def descriptors(contexts: List[Context]) -> List[SplitDescriptor]:
    return [SplitDescriptor(c.d.uid, c.d.family, c.d.meta.get("domain", "unknown"), c.d.size)
            for c in contexts]


def split(contexts: List[Context], mode: str, seed: int = 0,
          holdout_families: List[str] = None, holdout_domains: List[str] = None,
          size_threshold: int = None, test_frac: float = 0.3) -> Dict[str, List[str]]:
    """Return {'train': [...uids], 'val': [...], 'test': [...]} for a split mode."""
    desc = descriptors(contexts)
    rng = np.random.RandomState(seed)

    def _partition(train_pred):
        train = [d.uid for d in desc if train_pred(d)]
        test = [d.uid for d in desc if not train_pred(d)]
        rng.shuffle(train)
        n_val = max(1, int(0.15 * len(train)))
        return {"train": train[n_val:], "val": train[:n_val], "test": test}

    if mode == "family_held_out":
        ho = set(holdout_families or [])
        return _partition(lambda d: d.family not in ho)
    if mode == "template_held_out":
        ho = set(holdout_families or [])
        return _partition(lambda d: d.family not in ho)
    if mode == "unseen_domain":
        ho = set(holdout_domains or [])
        return _partition(lambda d: d.domain not in ho)
    if mode == "size_extrapolation":
        thr = size_threshold if size_threshold is not None else int(
            np.median([d.size for d in desc]))
        return _partition(lambda d: d.size <= thr)
    if mode == "random":                      # debug-only: by instance
        uids = [d.uid for d in desc]
        rng.shuffle(uids)
        n_test = int(test_frac * len(uids))
        n_val = int(0.15 * (len(uids) - n_test))
        test, rest = uids[:n_test], uids[n_test:]
        return {"train": rest[n_val:], "val": rest[:n_val], "test": test}
    raise ValueError(f"unknown split mode '{mode}'")
