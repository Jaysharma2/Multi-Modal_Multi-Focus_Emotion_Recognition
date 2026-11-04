"""End-to-end LOSO smoke test on the synthetic corpus (seconds, CPU).

Checks that metrics are produced for all 5 folds and -- by logging every dataset access -- that no test-fold
utterance is read while models are trained or epochs are selected, and that acoustic normalisation statistics come
from training utterances only.
"""

import json
from collections import defaultdict

import numpy as np
import pytest
import torch

from emotion import evaluate, train
from emotion.data import EmotionDataset, RaggedStore, load_metadata


@pytest.mark.parametrize("kind", ["acoustic", "lexical", "bmm", "mmmla"])
def test_loso_pipeline_never_touches_the_test_fold_before_final_evaluation(synthetic_corpus, monkeypatch, kind):
    table = load_metadata(synthetic_corpus["metadata"])
    acoustic, lexical = RaggedStore(synthetic_corpus["acoustic"]), RaggedStore(synthetic_corpus["lexical"])
    utt_ids = table["utt_id"].tolist()

    state = {"phase": "setup", "reads": defaultdict(set), "norm_keys": []}
    checked_folds = []

    original_getitem = EmotionDataset.__getitem__

    def logged_getitem(self, index):
        state["reads"][state["phase"]].add(int(index))
        return original_getitem(self, index)

    original_fit = train.fit

    def logged_fit(*args, **kwargs):
        state["phase"] = "fit"
        try:
            return original_fit(*args, **kwargs)
        finally:
            state["phase"] = "after_fit"

    original_norm = train.compute_norm_stats

    def logged_norm(store, keys):
        state["norm_keys"].append(list(keys))
        return original_norm(store, keys)

    original_run_fold = train.run_fold

    def checked_run_fold(table_, fold, *args, **kwargs):
        state.update(phase="setup", reads=defaultdict(set), norm_keys=[])
        result = original_run_fold(table_, fold, *args, **kwargs)
        test, train_val = set(fold.test_idx.tolist()), set(fold.train_idx.tolist()) | set(fold.val_idx.tolist())
        assert state["reads"]["fit"], "training read no data"
        assert not state["reads"]["fit"] & test, "test-fold utterances were read during training/selection"
        assert state["reads"]["fit"] <= train_val
        assert set(fold.val_idx.tolist()) <= state["reads"]["fit"], "validation split not used for selection"
        assert state["reads"]["after_fit"] == test, "final evaluation must read exactly the test fold"
        assert not state["reads"]["setup"]
        if kind != "lexical":
            assert state["norm_keys"] == [[utt_ids[i] for i in fold.train_idx]]
        checked_folds.append(fold.name)
        return result

    monkeypatch.setattr(EmotionDataset, "__getitem__", logged_getitem)
    monkeypatch.setattr(train, "fit", logged_fit)
    monkeypatch.setattr(train, "compute_norm_stats", logged_norm)
    monkeypatch.setattr(train, "run_fold", checked_run_fold)

    cfg = train.TrainConfig(
        model=kind, pooling="attention", hidden_dim=8, attention_dim=4, gmu_dim=4, batch_size=8,
        epochs=2, pretrain_epochs=1, lr=5e-3,
    )  # fmt: skip
    run = train.run_protocol(table, cfg, "loso", seeds=(0,), acoustic=acoustic, lexical=lexical)

    assert checked_folds == [f"test_session{s}" for s in range(1, 6)]
    summary = run["summary"]
    assert summary["protocol"] == "loso" and summary["overall"]["n_folds"] == 5
    for key in ("wa", "ua", "macro_f1"):
        stats = summary["overall"][key]
        assert 0.0 <= stats["mean"] <= 1.0 and np.isfinite(stats["std"]) and len(stats["values"]) == 5
    assert np.asarray(summary["overall"]["confusion_matrix_sum"]).sum() == len(table)
    for result in run["results"]:
        assert result["sizes"]["test"] == 12 and result["info"]["validation"].startswith("session")
        assert len(result["predictions"]) == 12
    if kind == "mmmla":
        assert 0.0 <= summary["gmu_gate"]["mean"] <= 1.0


def test_train_and_evaluate_cli_on_synthetic_corpus(synthetic_corpus, tmp_path, capsys):
    run_dir = tmp_path / "run"
    argv = [
        "--metadata", str(synthetic_corpus["metadata"]),
        "--acoustic", str(synthetic_corpus["acoustic"]),
        "--lexical", str(synthetic_corpus["lexical"]),
        "--model", "mmmla", "--protocol", "loso", "--val-mode", "speaker", "--seeds", "0", "1",
        "--epochs", "1", "--pretrain-epochs", "1", "--hidden-dim", "4", "--attention-dim", "4", "--gmu-dim", "4",
        "--batch-size", "16", "--device", "cpu", "--save-checkpoints", "--out", str(run_dir),
    ]  # fmt: skip
    assert train.main(argv) == 0
    printed = capsys.readouterr().out
    assert "Leave-one-session-out" in printed and "mean ± std" in printed

    files = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file())
    assert "summary.json" in files and "summary.md" in files and "config.json" in files
    assert sum(f.endswith("predictions.csv") for f in files) == 10  # 2 seeds x 5 folds
    assert sum(f.endswith("model.pt") for f in files) == 10
    saved = torch.load(run_dir / "seed0" / "test_session1" / "model.pt", weights_only=False)
    assert "fc_mm.weight" in saved["state_dict"] and len(saved["norm"]["mean"]) == 12

    written = json.loads((run_dir / "summary.json").read_text())
    recomputed = evaluate.summarize_run(run_dir, write=False)
    assert recomputed["overall"]["ua"]["mean"] == pytest.approx(written["overall"]["ua"]["mean"])
    assert set(recomputed["per_seed"]) == {"0", "1"}
    result = json.loads((run_dir / "seed1" / "test_session3" / "result.json").read_text())
    assert result["info"]["validation"].startswith("speaker Ses04")
    assert result["stages"]["fusion"]["select_metric"] == "ua"

    assert evaluate.main(["--run-dir", str(run_dir), "--no-write"]) == 0
    assert "Confusion matrix" in capsys.readouterr().out
