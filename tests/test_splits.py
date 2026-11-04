"""Leave-one-session-out folds and the legacy random split."""

import numpy as np
import pytest

from emotion.splits import Fold, legacy_random_split, loso_folds


def _iemocap_like(n_per_speaker=3):
    sessions, speakers = [], []
    for s in range(1, 6):
        for g in "FM":
            sessions += [s] * n_per_speaker
            speakers += [f"Ses{s:02d}{g}"] * n_per_speaker
    return np.array(sessions), np.array(speakers)


def test_loso_session_validation():
    sessions, speakers = _iemocap_like()
    folds = loso_folds(sessions, speakers, "session")
    assert [f.info["test_session"] for f in folds] == [1, 2, 3, 4, 5]
    assert sorted(np.concatenate([f.test_idx for f in folds]).tolist()) == list(range(len(sessions)))
    for fold in folds:
        test_s = set(sessions[fold.test_idx])
        val_s = set(sessions[fold.val_idx])
        train_s = set(sessions[fold.train_idx])
        assert len(test_s) == 1 and len(val_s) == 1
        assert not (test_s & val_s) and not (test_s & train_s) and not (val_s & train_s)
        assert len(train_s) == 3
        assert not set(speakers[fold.test_idx]) & set(speakers[np.concatenate([fold.train_idx, fold.val_idx])])


def test_loso_speaker_validation_uses_one_speaker_of_another_session():
    sessions, speakers = _iemocap_like()
    folds = loso_folds(sessions, speakers, "speaker")
    val_speakers = []
    for fold in folds:
        assert len(set(speakers[fold.val_idx])) == 1
        assert not set(sessions[fold.val_idx]) & set(sessions[fold.test_idx])
        # the other speaker of the validation session stays in training
        assert set(sessions[fold.val_idx]) <= set(sessions[fold.train_idx])
        val_speakers.append(speakers[fold.val_idx][0])
    assert {s[-1] for s in val_speakers} == {"F", "M"}  # alternates genders across folds


def test_loso_needs_three_sessions():
    with pytest.raises(ValueError):
        loso_folds([1, 1, 2, 2], ["a", "b", "c", "d"])


def test_fold_check_detects_overlap():
    fold = Fold("bad", np.array([0, 1]), np.array([2]), np.array([1, 3]))
    with pytest.raises(ValueError, match="train/test overlap"):
        fold.check()


def test_legacy_random_split_reproduces_the_notebook_indices():
    """nb2 cell 20 output starts with train_indices [5238, 912, 204, 2253, 2006, ...] for 5,520 utterances."""
    fold = legacy_random_split(5520)
    assert len(fold.test_idx) == 1104
    assert len(fold.train_idx) + len(fold.val_idx) == 4416
    import random

    assert random.Random(42).sample(range(5520), 4416)[:5] == [5238, 912, 204, 2253, 2006]
    # nb2 cell 20 output: the test indices end with ..., 5503, 5509, 5510, 5517
    assert fold.test_idx[-4:].tolist() == [5503, 5509, 5510, 5517]
