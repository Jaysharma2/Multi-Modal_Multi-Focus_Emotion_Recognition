"""Training-loop unit tests."""

import pytest
import torch
from torch.utils.data import Subset

from emotion.data import EmotionDataset, RaggedStore, load_metadata
from emotion.models import UnimodalClassifier
from emotion.splits import loso_folds
from emotion.train import TrainConfig, class_weights, fit, make_loader, run_fold, run_protocol


def _load(corpus):
    return load_metadata(corpus["metadata"]), RaggedStore(corpus["acoustic"]), RaggedStore(corpus["lexical"])


def test_fit_rejects_unbatched_subset(synthetic_corpus):
    """Regression for notebook 3 cells 54/64, which iterated the ``Subset`` instead of the ``DataLoader``."""
    table, _, lexical = _load(synthetic_corpus)
    ds = EmotionDataset(table["utt_id"], table["label"], lexical=lexical)
    subset = Subset(ds, [0, 1, 2])
    model = UnimodalClassifier(lexical.dim, hidden_dim=4, pooling="mean")
    with pytest.raises(TypeError, match="DataLoader"):
        fit(model, subset, make_loader(ds, [0, 1], 2, False, 0), TrainConfig(), torch.device("cpu"), "lexical")


def test_class_weights_from_training_labels():
    w = class_weights([0, 0, 0, 1])
    torch.testing.assert_close(w, torch.tensor([4 / 12, 1.0, 0.0, 0.0]))


def test_config_validation():
    with pytest.raises(ValueError):
        TrainConfig(model="svm").validate()
    with pytest.raises(ValueError):
        TrainConfig(select_metric="test_ua").validate()


def test_training_learns_the_synthetic_signal(synthetic_corpus):
    """Sanity check that optimisation works (synthetic data only; says nothing about IEMOCAP)."""
    table, _, lexical = _load(synthetic_corpus)
    cfg = TrainConfig(model="lexical", pooling="mean", hidden_dim=16, batch_size=8, epochs=25, patience=0, lr=1e-2)
    fold = loso_folds(table["session"], table["speaker"])[0]
    result = run_fold(table, fold, cfg, seed=0, lexical=lexical)
    assert result["test"]["ua"] > 0.5  # chance = 0.25
    assert 1 <= result["stages"]["lexical"]["best_epoch"] <= 25


@pytest.mark.filterwarnings("ignore:y_pred contains classes not in y_true")
def test_class_weighted_and_random_protocol_run(synthetic_corpus):
    table, acoustic, _ = _load(synthetic_corpus)
    cfg = TrainConfig(model="acoustic", pooling="final", hidden_dim=4, batch_size=16, epochs=1, class_weighted=True)
    run = run_protocol(table, cfg, protocol="random", acoustic=acoustic)
    assert run["summary"]["protocol"] == "random" and run["summary"]["overall"]["n_folds"] == 1
    assert run["folds"][0].info["speaker_independent"] is False


def test_same_seed_same_result(synthetic_corpus):
    table, acoustic, lexical = _load(synthetic_corpus)
    cfg = TrainConfig(model="bmm", hidden_dim=4, batch_size=16, epochs=1, pretrain_epochs=1)
    fold = loso_folds(table["session"], table["speaker"])[2]
    a = run_fold(table, fold, cfg, seed=3, acoustic=acoustic, lexical=lexical)
    b = run_fold(table, fold, cfg, seed=3, acoustic=acoustic, lexical=lexical)
    columns = ["p_ang", "p_hap", "p_neu", "p_sad"]
    assert a["predictions"][columns].equals(b["predictions"][columns])
