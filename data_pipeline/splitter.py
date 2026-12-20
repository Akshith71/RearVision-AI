"""Leakage-free recording-session dataset splitter (default 70 / 15 / 15)."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from core.types import DatasetSampleRecord


@dataclass(frozen=True)
class DatasetSplits:
    """Partitioned dataset records with disjoint session IDs."""

    train: list[DatasetSampleRecord]
    val: list[DatasetSampleRecord]
    test: list[DatasetSampleRecord]

    def verify_no_leakage(self) -> None:
        """Raise ValueError if any session_id or image_id crosses splits."""
        train_sessions = {r.session_id for r in self.train}
        val_sessions = {r.session_id for r in self.val}
        test_sessions = {r.session_id for r in self.test}

        if (train_sessions & val_sessions) or (train_sessions & test_sessions) or (val_sessions & test_sessions):
            raise ValueError(
                "Session leakage detected between dataset splits! "
                f"train∩val={train_sessions & val_sessions}, "
                f"train∩test={train_sessions & test_sessions}, "
                f"val∩test={val_sessions & test_sessions}"
            )

        train_imgs = {r.image_id for r in self.train}
        val_imgs = {r.image_id for r in self.val}
        test_imgs = {r.image_id for r in self.test}
        if (train_imgs & val_imgs) or (train_imgs & test_imgs) or (val_imgs & test_imgs):
            raise ValueError("Image ID leakage detected between dataset splits!")

    def summary(self) -> dict[str, dict[str, int]]:
        return {
            "train": {
                "images": len(self.train),
                "sessions": len({r.session_id for r in self.train}),
            },
            "val": {
                "images": len(self.val),
                "sessions": len({r.session_id for r in self.val}),
            },
            "test": {
                "images": len(self.test),
                "sessions": len({r.session_id for r in self.test}),
            },
        }


def split_by_session(
    records: Sequence[DatasetSampleRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplits:
    """Split records strictly by `session_id` to prevent adjacent-frame leakage.

    Requires at least 3 distinct sessions so train, val, and test can all be non-empty.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}")

    by_session: dict[str, list[DatasetSampleRecord]] = defaultdict(list)
    for rec in records:
        by_session[rec.session_id].append(rec)

    sessions = sorted(by_session.keys())
    if len(sessions) < 3:
        raise ValueError(
            f"Need at least 3 distinct recording sessions for train/val/test split, got {len(sessions)}."
        )

    rng = random.Random(seed)
    rng.shuffle(sessions)

    # Compute session counts using deterministic rounding while ensuring >=1 per split
    n = len(sessions)
    n_val = max(1, round(n * val_ratio))
    n_test = max(1, round(n * test_ratio))
    if n_val + n_test >= n:
        n_val = 1
        n_test = 1
    n_train = n - n_val - n_test

    train_s = sessions[:n_train]
    val_s = sessions[n_train : n_train + n_val]
    test_s = sessions[n_train + n_val :]

    train = [r for s in train_s for r in by_session[s]]
    val = [r for s in val_s for r in by_session[s]]
    test = [r for s in test_s for r in by_session[s]]

    splits = DatasetSplits(train=train, val=val, test=test)
    splits.verify_no_leakage()
    return splits
