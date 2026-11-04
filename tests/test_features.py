"""Feature CLIs on a fake IEMOCAP-like directory tree (synthetic WAVs, made-up transcripts, a tiny random BERT).

Runs metadata -> openSMILE LLD cache -> frozen-BERT cache -> LOSO training -> evaluation through the command-line
entry points. No IEMOCAP data and no model download are involved. Skipped when the optional feature-extraction
dependencies (``pip install -e ".[features]"``) are missing.
"""

import json
import wave

import numpy as np
import pytest

opensmile = pytest.importorskip("opensmile")
transformers = pytest.importorskip("transformers")
pytest.importorskip("contractions")

from emotion import evaluate, features, train  # noqa: E402
from emotion.data import RaggedStore, load_metadata  # noqa: E402

WORDS = {"ang": "I HATE THIS", "hap": "THAT'S GREAT NEWS", "neu": "IT IS TUESDAY", "sad": "I MISS HER"}
RAW_LABELS = ["ang", "exc", "neu", "sad", "fru"]  # exc -> hap, fru dropped
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "i", "hate", "this", "that", "is", "great", "news", "it"]
VOCAB += ["tuesday", "miss", "her"]


def _write_wav(path, seconds, freq, seed):
    sr = 16000
    t = np.arange(int(sr * seconds)) / sr
    signal = 0.3 * np.sin(2 * np.pi * freq * t) + 0.02 * np.random.default_rng(seed).standard_normal(t.size)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((signal * 32767).astype("<i2").tobytes())


def _fake_iemocap(root, n_sessions=3):
    k = 0
    for s in range(1, n_sessions + 1):
        dialog = f"Ses{s:02d}F_impro01"
        lines = []
        for gender in "FM":
            for j, raw in enumerate(RAW_LABELS):
                utt = f"{dialog}_{gender}{j:03d}"
                lines.append(f"[{j}.0 - {j}.5]\t{utt}\t{raw}\t[2.5, 2.5, 2.5]")
                text = WORDS.get("hap" if raw == "exc" else raw, "NO")
                tokens = ["<s>", "<sil>", *text.split(), "</s>"]
                rows = [f"{10 * i:6d} {10 * i + 9:6d} 100 {w}" for i, w in enumerate(tokens)]
                fa = root / f"Session{s}/sentences/ForcedAlignment/{dialog}/{utt}.wdseg"
                fa.parent.mkdir(parents=True, exist_ok=True)
                fa.write_text("SFrm EFrm SegAScr Word\n" + "\n".join(rows) + "\n Total score: 1\n")
                _write_wav(root / f"Session{s}/sentences/wav/{dialog}/{utt}.wav", 0.3 + 0.05 * j, 150 + 40 * j, k)
                k += 1
        emo = root / f"Session{s}/dialog/EmoEvaluation"
        emo.mkdir(parents=True, exist_ok=True)
        (emo / f"{dialog}.txt").write_text("\n".join(lines) + "\n")


def _tiny_bert(path):
    vocab = path / "vocab.txt"
    path.mkdir()
    vocab.write_text("\n".join(VOCAB) + "\n")
    transformers.BertTokenizer(str(vocab), do_lower_case=True).save_pretrained(path)
    config = transformers.BertConfig(
        vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=32,
    )  # fmt: skip
    transformers.BertModel(config).save_pretrained(path)


def test_feature_clis_end_to_end(tmp_path, capsys):
    root, data = tmp_path / "IEMOCAP", tmp_path / "data"
    _fake_iemocap(root)
    _tiny_bert(tmp_path / "bert")

    assert features.main(["metadata", "--iemocap-root", str(root), "--out", str(data / "metadata.csv")]) == 0
    table = load_metadata(data / "metadata.csv")
    assert len(table) == 24  # 3 sessions x 2 speakers x 4 kept labels (fru dropped)
    assert set(table["emotion"]) == {"ang", "hap", "neu", "sad"}
    report = json.loads((data / "metadata.report.json").read_text())
    assert report["raw_label_counts"]["fru"] == 6 and report["n_final"] == 24

    args = ["acoustic", "--iemocap-root", str(root), "--metadata", str(data / "metadata.csv")]
    assert features.main([*args, "--out", str(data / "acoustic")]) == 0
    acoustic = RaggedStore(data / "acoustic")
    assert acoustic.dim == 65 and len(acoustic) == 24
    assert acoustic.meta["feature_names"][0] == "F0final_sma"
    first = table.iloc[0]
    assert 20 <= acoustic.length(first["utt_id"]) <= 40  # 0.3 s at a 10 ms hop

    args = ["lexical", "--metadata", str(data / "metadata.csv"), "--out", str(data / "bert")]
    assert features.main([*args, "--bert", str(tmp_path / "bert"), "--max-len", "4"]) == 0
    lexical = RaggedStore(data / "bert")
    tokens = json.loads((data / "bert" / "tokens.json").read_text())
    assert lexical.dim == 16
    for utt in table["utt_id"]:
        assert lexical.length(utt) == len(tokens[utt]) <= 4  # truncated before the length is recorded
    assert tokens[first["utt_id"]][:2] == ["[CLS]", "<sil>"]  # special tokens survive tokenisation

    # Same inputs + seed -> identical cache (added-token embeddings are seeded).
    assert features.main([*args[:-1], str(data / "bert2"), "--bert", str(tmp_path / "bert"), "--max-len", "4"]) == 0
    np.testing.assert_array_equal(np.asarray(RaggedStore(data / "bert2").data), np.asarray(lexical.data))

    run = tmp_path / "run"
    argv = [
        "--metadata", str(data / "metadata.csv"), "--acoustic", str(data / "acoustic"), "--lexical", str(data / "bert"),
        "--model", "mmmla", "--epochs", "1", "--pretrain-epochs", "1", "--hidden-dim", "4", "--attention-dim", "4",
        "--gmu-dim", "4", "--batch-size", "8", "--device", "cpu", "--out", str(run),
    ]  # fmt: skip
    assert train.main(argv) == 0
    summary = evaluate.summarize_run(run, write=False)
    assert summary["overall"]["n_folds"] == 3
    capsys.readouterr()
