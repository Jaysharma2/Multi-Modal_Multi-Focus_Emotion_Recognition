"""IEMOCAP parsing, label mapping, ragged store, normalisation statistics, dataset/collate."""

import numpy as np
import pandas as pd
import pytest
import torch

from emotion.data import (
    EmotionDataset,
    RaggedStore,
    RaggedWriter,
    build_metadata,
    collate,
    compute_norm_stats,
    parse_utterance_id,
    read_emo_evaluation,
    read_wdseg,
    refine_labels,
    write_store,
)
from emotion.labels import CLASSES, DROPPED_LABELS, map_label

# The sample shown in notebooks_original/1_DataProcessing.ipynb cell 24 (Ses01F_impro01_F000).
WDSEG = """     SFrm  EFrm    SegAScr Word
\t    0     7     287440 <s>
\t    8    44    1846090 <sil>
\t   45    79     186607 EXCUSE(8)
\t   80   105     646000 ME(2)
\t  106   178    3573065 <sil>

\t  179   192     918530 </s>
 Total score:     7457732
"""


def test_read_wdseg_matches_notebook_output(tmp_path):
    path = tmp_path / "Ses01F_impro01_F000.wdseg"
    path.write_text(WDSEG)
    # notebook 1 cell 25 output: words : <s> <sil> EXCUSE ME <sil> </s>, start time : 0 8 45 80 106 179
    assert read_wdseg(path) == ("<s> <sil> EXCUSE ME <sil> </s>", "0 8 45 80 106 179")


@pytest.mark.parametrize(
    "utt_id, session, speaker, method",
    [
        ("Ses01F_impro01_F000", 1, "Ses01F", "impro"),
        ("Ses01F_impro01_M013", 1, "Ses01M", "impro"),
        ("Ses05M_script01_1b_F003", 5, "Ses05F", "script"),
        ("Ses03M_script02_2_M041", 3, "Ses03M", "script"),
    ],
)
def test_parse_utterance_id_uses_the_speaker_letter(utt_id, session, speaker, method):
    info = parse_utterance_id(utt_id)
    assert (info["session"], info["speaker"], info["method"]) == (session, speaker, method)


def test_parse_utterance_id_rejects_garbage():
    with pytest.raises(ValueError):
        parse_utterance_id("not_an_id")


def test_label_mapping():
    assert CLASSES == ("ang", "hap", "neu", "sad")
    assert map_label("exc") == "hap" and map_label("hap") == "hap" and map_label("NEU") == "neu"
    assert all(map_label(lbl) is None for lbl in DROPPED_LABELS)
    assert set(DROPPED_LABELS) == {"xxx", "dis", "oth", "fea", "sur", "fru"}
    with pytest.raises(ValueError):
        map_label("bored")


def test_refine_labels_drops_merges_and_removes_nonverbal_only():
    raw = ["neu", "exc", "hap", "fru", "xxx", "ang", "sad", "sur", "neu", "ang"]
    transcripts = ["<s> HI </s>"] * 8 + ["<s> ++GARBAGE++ </s>", "<s> ++BREATHING++ </s>"]
    table = pd.DataFrame(
        {
            "utt_id": [f"Ses01F_impro01_F{i:03d}" for i in range(10)],
            "session": 1,
            "speaker": "Ses01F",
            "gender": "F",
            "method": "impro",
            "raw_emotion": raw,
            "transcript": transcripts,
            "start_frames": "0",
            "audio_path": "",
            "transcript_path": "",
        }
    )
    kept, report = refine_labels(table)
    assert kept["emotion"].tolist() == ["neu", "hap", "hap", "ang", "sad"]
    assert kept["label"].tolist() == [2, 1, 1, 0, 3]
    assert report["n_after_label_mapping"] == 7
    assert report["dropped_nonverbal_only"] == ["Ses01F_impro01_F008", "Ses01F_impro01_F009"]
    assert report["final_label_counts"] == {"hap": 2, "neu": 1, "ang": 1, "sad": 1}


def _fake_release(root):
    """Minimal IEMOCAP-like tree: EmoEvaluation label file + wdseg transcripts (one transcript missing)."""
    emo = root / "Session1" / "dialog" / "EmoEvaluation"
    emo.mkdir(parents=True)
    lines = [
        "% [START_TIME - END_TIME] TURN_NAME EMOTION [V, A, D]",
        "",
        "[6.2901 - 8.2357]\tSes01F_impro01_F000\tneu\t[2.5000, 2.5000, 2.5000]",
        "C-E2:\tNeutral;\t()",
        "[10.0100 - 11.3925]\tSes01F_impro01_M000\texc\t[3.0000, 3.0000, 3.0000]",
        "[12.0 - 13.0]\tSes01F_impro01_F001\tfru\t[2.0, 3.5, 3.5]",
        "[14.0 - 15.0]  Ses01F_impro01_M001  ang  [2.0, 3.5, 3.5]",  # space-separated variant
    ]
    (emo / "Ses01F_impro01.txt").write_text("\n".join(lines) + "\n")
    fa = root / "Session1" / "sentences" / "ForcedAlignment" / "Ses01F_impro01"
    fa.mkdir(parents=True)
    for utt in ("Ses01F_impro01_F000", "Ses01F_impro01_M000", "Ses01F_impro01_F001"):
        (fa / f"{utt}.wdseg").write_text(WDSEG)
    return root


def test_read_emo_evaluation(tmp_path):
    root = _fake_release(tmp_path)
    labels = read_emo_evaluation(root / "Session1/dialog/EmoEvaluation/Ses01F_impro01.txt")
    assert labels == {
        "Ses01F_impro01_F000": "neu",
        "Ses01F_impro01_M000": "exc",
        "Ses01F_impro01_F001": "fru",
        "Ses01F_impro01_M001": "ang",
    }


def test_build_metadata_from_release_tree(tmp_path):
    table, report = build_metadata(_fake_release(tmp_path))
    assert table["utt_id"].tolist() == ["Ses01F_impro01_F000", "Ses01F_impro01_M000"]
    assert table["emotion"].tolist() == ["neu", "hap"]
    assert table["speaker"].tolist() == ["Ses01F", "Ses01M"]
    assert report["dropped_missing_transcript"] == ["Ses01F_impro01_M001"]
    assert table.loc[0, "audio_path"] == "Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav"
    assert table.loc[0, "transcript"] == "<s> <sil> EXCUSE ME <sil> </s>"


def test_build_metadata_from_notebook_csv_keeps_csv_order(tmp_path):
    root = _fake_release(tmp_path)
    csv = tmp_path / "iemocap_full_dataset.csv"
    pd.DataFrame(
        {
            "path": [
                "Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_M000.wav",
                "Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav",
            ],
            "emotion": ["exc", "neu"],
        }
    ).to_csv(csv, index=False)
    table, _ = build_metadata(root, labels_csv=csv)
    assert table["utt_id"].tolist() == ["Ses01F_impro01_M000", "Ses01F_impro01_F000"]


def test_ragged_store_roundtrip(tmp_path):
    arrays = {"a": np.arange(6, dtype=np.float32).reshape(3, 2), "b": np.ones((1, 2), np.float32)}
    store = write_store(tmp_path / "s", arrays.items(), dim=2, meta={"note": "x"})
    assert len(store) == 2 and store.dim == 2 and store.meta["note"] == "x"
    np.testing.assert_array_equal(store["a"], arrays["a"])
    assert store.length("b") == 1 and "c" not in store
    reopened = RaggedStore(tmp_path / "s")
    np.testing.assert_array_equal(reopened["b"], arrays["b"])


@pytest.mark.parametrize("bad", [np.zeros((0, 2)), np.zeros((3, 4)), np.array([[np.nan, 0.0]]), np.zeros(2)], ids=str)
def test_ragged_writer_rejects_bad_arrays(tmp_path, bad):
    with RaggedWriter(tmp_path / "s", dim=2) as writer:
        with pytest.raises(ValueError):
            writer.add("x", bad)


def test_ragged_writer_rejects_duplicates(tmp_path):
    with RaggedWriter(tmp_path / "s", dim=2) as writer:
        writer.add("x", np.zeros((1, 2)))
        with pytest.raises(ValueError):
            writer.add("x", np.zeros((1, 2)))


def test_norm_stats_use_only_given_keys_and_guard_constant_features(tmp_path):
    rng = np.random.default_rng(0)
    arrays = {k: rng.normal(size=(n, 3)).astype(np.float32) for k, n in (("a", 5), ("b", 2), ("c", 7))}
    arrays["a"][:, 2] = 4.0
    arrays["b"][:, 2] = 4.0
    store = write_store(tmp_path / "s", arrays.items(), dim=3)
    mean, std = compute_norm_stats(store, ["a", "b"])
    frames = np.concatenate([arrays["a"], arrays["b"]]).astype(np.float64)
    np.testing.assert_allclose(mean, frames.mean(0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(std[:2], frames.std(0)[:2], rtol=1e-5)
    assert std[2] == 1.0  # constant feature -> no division by zero


def test_dataset_and_collate(tmp_path):
    rng = np.random.default_rng(0)
    ac = write_store(tmp_path / "a", [("u1", rng.normal(size=(4, 3))), ("u2", rng.normal(size=(7, 3)))], dim=3)
    lx = write_store(tmp_path / "l", [("u1", rng.normal(size=(2, 5))), ("u2", rng.normal(size=(3, 5)))], dim=5)
    mean, std = np.full(3, 1.0, np.float32), np.full(3, 2.0, np.float32)
    ds = EmotionDataset(["u1", "u2"], [0, 3], ac, lx, mean, std)
    item = ds[1]
    np.testing.assert_allclose(item["acoustic"].numpy(), (np.asarray(ac["u2"]) - 1.0) / 2.0, rtol=1e-6)
    batch = collate([ds[0], ds[1]])
    assert batch["acoustic"].shape == (2, 7, 3) and batch["lexical"].shape == (2, 3, 5)
    assert batch["acoustic_lengths"].tolist() == [4, 7] and batch["lexical_lengths"].tolist() == [2, 3]
    assert batch["index"].tolist() == [0, 1] and batch["label"].tolist() == [0, 3]
    assert batch["acoustic_lengths"].device == torch.device("cpu")
    with pytest.raises(KeyError):
        EmotionDataset(["u1", "missing"], [0, 1], ac)
