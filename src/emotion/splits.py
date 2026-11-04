"""Evaluation splits.

``loso_folds``: leave-one-session-out (IEMOCAP has 5 sessions x 2 speakers). For the fold that tests session
``s``, validation (epoch / model selection, early stopping) uses data from one *other* session -- the whole next
session (``val_mode="session"``) or one speaker of it (``val_mode="speaker"``) -- and training uses the rest. The
test session is never used for any decision.

``legacy_random_split``: the original notebooks' random 80/20 utterance split (``random.seed(42)``), kept only for
comparison with the saved notebook numbers; it is NOT speaker-independent (speakers, dialogues and scripts are
shared between train and test). A validation subset is carved out of its training part.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

VAL_MODES: tuple[str, ...] = ("session", "speaker")


@dataclass(frozen=True)
class Fold:
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    info: dict = field(default_factory=dict)

    def check(self) -> None:
        sets = {"train": set(self.train_idx.tolist()), "val": set(self.val_idx.tolist())}
        sets["test"] = set(self.test_idx.tolist())
        for name, s in sets.items():
            if not s:
                raise ValueError(f"fold {self.name}: empty {name} split")
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = sets[a] & sets[b]
            if overlap:
                raise ValueError(f"fold {self.name}: {a}/{b} overlap on {len(overlap)} utterances")


def loso_folds(sessions, speakers, val_mode: str = "session") -> list[Fold]:
    """One fold per session; validation = next session (cyclic) or one speaker of it (alternating by fold)."""
    if val_mode not in VAL_MODES:
        raise ValueError(f"val_mode must be one of {VAL_MODES}")
    sessions = np.asarray(sessions)
    speakers = np.asarray(speakers).astype(str)
    unique = sorted(np.unique(sessions).tolist())
    if len(unique) < 3:
        raise ValueError("LOSO with a held-out validation session needs at least 3 sessions")
    folds = []
    for k, test_session in enumerate(unique):
        val_session = unique[(k + 1) % len(unique)]
        test_mask = sessions == test_session
        if val_mode == "session":
            val_mask = sessions == val_session
            val_desc = f"session {val_session}"
        else:
            candidates = sorted(np.unique(speakers[sessions == val_session]).tolist())
            val_speaker = candidates[k % len(candidates)]
            val_mask = speakers == val_speaker
            val_desc = f"speaker {val_speaker}"
        train_mask = ~test_mask & ~val_mask
        speakers_test = set(speakers[test_mask].tolist())
        if speakers_test & set(speakers[train_mask | val_mask].tolist()):
            raise ValueError(f"speaker leakage in fold for session {test_session}")
        fold = Fold(
            name=f"test_session{test_session}",
            train_idx=np.flatnonzero(train_mask),
            val_idx=np.flatnonzero(val_mask),
            test_idx=np.flatnonzero(test_mask),
            info={
                "protocol": "loso",
                "test_session": test_session,
                "validation": val_desc,
                "train_sessions": sorted(set(sessions[train_mask].tolist())),
            },
        )
        fold.check()
        folds.append(fold)
    return folds


def legacy_random_split(n: int, seed: int = 42, train_fraction: float = 0.8, val_fraction: float = 0.1) -> Fold:
    """The notebooks' split: ``random.seed(42); random.sample(range(n), int(0.8 * n))`` is the train part.

    ``val_fraction`` of that train part (chosen with ``numpy.random.default_rng(seed)``) becomes validation.
    """
    train_full = random.Random(seed).sample(range(n), int(train_fraction * n))
    train_set = set(train_full)
    test_idx = np.asarray([i for i in range(n) if i not in train_set])
    order = np.random.default_rng(seed).permutation(len(train_full))
    n_val = max(1, int(round(val_fraction * len(train_full))))
    train_arr = np.asarray(train_full)
    fold = Fold(
        name="random_split",
        train_idx=np.sort(train_arr[order[n_val:]]),
        val_idx=np.sort(train_arr[order[:n_val]]),
        test_idx=test_idx,
        info={"protocol": "random", "seed": seed, "speaker_independent": False},
    )
    fold.check()
    return fold
