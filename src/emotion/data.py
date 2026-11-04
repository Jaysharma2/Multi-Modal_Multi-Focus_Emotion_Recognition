"""Metadata, on-disk feature cache, dataset and collate function.

The original notebooks kept one pandas DataFrame per utterance inside a 672 MB pickle and ran BERT inside
``__getitem__``. Here features are extracted once (``python -m emotion.features``) into *ragged stores*: one
contiguous ``(total_steps, dim)`` matrix (``data.bin``, memory-mapped on load) plus offsets and utterance ids.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .labels import CLASS_TO_INDEX, NONVERBAL_ONLY_TRANSCRIPTS, map_label

METADATA_COLUMNS = (
    "utt_id",
    "session",
    "speaker",
    "gender",
    "method",
    "raw_emotion",
    "emotion",
    "label",
    "transcript",
    "start_frames",
    "audio_path",
    "transcript_path",
)

# e.g. Ses01F_impro01_F000, Ses01F_script02_1_M013, Ses05M_script01_1b_F003
# e.g. "[6.2901 - 8.2357]\tSes01F_impro01_F000\tneu\t[2.5000, 2.5000, 2.5000]" (tab- or space-separated)
_EMO_LINE_RE = re.compile(r"^\[[^\]]*\]\s+(?P<utt>Ses\w+)\s+(?P<label>[a-z]{3})\s+\[")
_UTT_RE = re.compile(r"^Ses(?P<session>\d{2})(?P<dialog_gender>[FM])_(?P<dialog_rest>.+)_(?P<gender>[FM])\w+$")


# ----------------------------------------------------------------------------------------------- IEMOCAP files
def read_wdseg(path: str | Path) -> tuple[str, str]:
    """Parse a forced-alignment ``.wdseg`` file into (words, start frames), both space-joined.

    Same logic as ``1_DataProcessing.ipynb`` cell 23 (pronunciation-variant ids such as ``EXCUSE(8)`` are
    stripped; header ``SFrm ...`` and footer ``Total score`` lines are skipped). Blank lines are now skipped too
    (the original raised ``IndexError`` on them).
    """
    words: list[str] = []
    starts: list[str] = []
    for line in Path(path).read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("SFrm", "Total")):
            continue
        parts = stripped.split()
        words.append(re.sub(r"\(\d+\)", "", parts[-1]))
        starts.append(parts[0])
    return " ".join(words), " ".join(starts)


def parse_utterance_id(utt_id: str) -> dict[str, object]:
    """Session, speaker and elicitation method from an IEMOCAP utterance id.

    The speaker is the gender letter right before the utterance number (``Ses01F_impro01_M000`` is spoken by the
    *male* actor of session 1); the letter after ``SesNN`` only says who wore the motion-capture markers.
    """
    m = _UTT_RE.match(utt_id)
    if m is None:
        raise ValueError(f"not an IEMOCAP utterance id: {utt_id!r}")
    session = int(m.group("session"))
    gender = m.group("gender")
    return {
        "session": session,
        "gender": gender,
        "speaker": f"Ses{session:02d}{gender}",
        "method": "script" if "script" in m.group("dialog_rest") else "impro",
        "dialog": utt_id.rsplit("_", 1)[0],
    }


def read_emo_evaluation(path: str | Path) -> dict[str, str]:
    """Categorical (majority) labels from an official ``dialog/EmoEvaluation/<dialog>.txt`` file."""
    labels: dict[str, str] = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        match = _EMO_LINE_RE.match(line.strip())
        if match:
            labels[match.group("utt")] = match.group("label")
    return labels


def _labels_from_release(root: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for session in range(1, 6):
        for txt in sorted((root / f"Session{session}" / "dialog" / "EmoEvaluation").glob("*.txt")):
            labels.update(read_emo_evaluation(txt))
    if not labels:
        raise FileNotFoundError(f"no Session*/dialog/EmoEvaluation/*.txt label files found under {root}")
    return labels


def _labels_from_csv(csv_path: Path) -> dict[str, str]:
    """Labels from the ``iemocap_full_dataset.csv`` table used by the original notebooks (columns path, emotion)."""
    table = pd.read_csv(csv_path)
    missing = {"path", "emotion"} - set(table.columns)
    if missing:
        raise ValueError(f"{csv_path} lacks columns {sorted(missing)}")
    return {Path(p).stem: str(e) for p, e in zip(table["path"], table["emotion"], strict=True)}


def build_metadata(iemocap_root: str | Path, labels_csv: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Build the utterance table (one row per kept utterance) and a report of what was dropped and why.

    Labels come from the official ``EmoEvaluation`` files, or from ``labels_csv`` (the table the notebooks used).
    Row order follows the label source (CSV order when ``labels_csv`` is given, otherwise sorted utterance ids).
    """
    root = Path(iemocap_root)
    labels = _labels_from_csv(Path(labels_csv)) if labels_csv else _labels_from_release(root)
    if not labels_csv:
        labels = dict(sorted(labels.items()))

    rows = []
    missing_transcript: list[str] = []
    for utt_id, raw in labels.items():
        info = parse_utterance_id(utt_id)
        session_dir = f"Session{info['session']}"
        audio_rel = f"{session_dir}/sentences/wav/{info['dialog']}/{utt_id}.wav"
        wdseg_rel = f"{session_dir}/sentences/ForcedAlignment/{info['dialog']}/{utt_id}.wdseg"
        if not (root / wdseg_rel).exists():
            missing_transcript.append(utt_id)
            continue
        words, starts = read_wdseg(root / wdseg_rel)
        rows.append(
            {
                "utt_id": utt_id,
                "session": info["session"],
                "speaker": info["speaker"],
                "gender": info["gender"],
                "method": info["method"],
                "raw_emotion": raw,
                "transcript": words,
                "start_frames": starts,
                "audio_path": audio_rel,
                "transcript_path": wdseg_rel,
            }
        )
    table = pd.DataFrame(rows)
    table, report = refine_labels(table)
    report = {"n_labelled": len(labels), "dropped_missing_transcript": missing_transcript, **report}
    return table, report


def refine_labels(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the 4-class mapping and drop non-verbal-only transcripts (see :mod:`emotion.labels`)."""
    raw_counts = Counter(table["raw_emotion"].str.strip().str.lower())
    mapped = table["raw_emotion"].map(map_label)
    kept = table[mapped.notna()].copy()
    kept["emotion"] = mapped[mapped.notna()]
    n_after_mapping = len(kept)
    nonverbal = kept["transcript"].isin(NONVERBAL_ONLY_TRANSCRIPTS)
    dropped_nonverbal = kept.loc[nonverbal, "utt_id"].tolist()
    kept = kept[~nonverbal].reset_index(drop=True)
    kept["label"] = kept["emotion"].map(CLASS_TO_INDEX).astype(int)
    report = {
        "raw_label_counts": dict(raw_counts.most_common()),
        "n_after_label_mapping": n_after_mapping,
        "dropped_nonverbal_only": dropped_nonverbal,
        "final_label_counts": dict(Counter(kept["emotion"]).most_common()),
        "n_final": len(kept),
    }
    return kept[list(METADATA_COLUMNS)], report


def load_metadata(path: str | Path) -> pd.DataFrame:
    table = pd.read_csv(path, keep_default_na=False, dtype={"utt_id": str, "speaker": str})
    missing = {"utt_id", "session", "speaker", "label"} - set(table.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    return table.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- ragged store
_DTYPES = {"float32": "<f4", "float16": "<f2"}


class RaggedWriter:
    """Append variable-length ``(T_i, dim)`` arrays to a ragged store directory."""

    def __init__(self, path: str | Path, dim: int, dtype: str = "float32", meta: dict | None = None):
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_DTYPES)}")
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)
        self.dtype = dtype
        self.meta = dict(meta or {})
        self._file = open(self.path / "data.bin", "wb")  # closed in close() / __exit__
        self._offsets = [0]
        self._ids: list[str] = []
        self._seen: set[str] = set()

    def add(self, key: str, array: np.ndarray) -> None:
        arr = np.asarray(array, dtype=_DTYPES[self.dtype])
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"{key}: expected shape (T, {self.dim}), got {arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError(f"{key}: empty sequence")
        if not np.isfinite(arr).all():
            raise ValueError(f"{key}: non-finite values")
        if key in self._seen:
            raise ValueError(f"duplicate key {key!r}")
        self._file.write(np.ascontiguousarray(arr).tobytes())
        self._offsets.append(self._offsets[-1] + arr.shape[0])
        self._ids.append(key)
        self._seen.add(key)

    def close(self) -> None:
        if self._file.closed:
            return
        self._file.close()
        np.save(self.path / "offsets.npy", np.asarray(self._offsets, dtype=np.int64))
        (self.path / "ids.json").write_text(json.dumps(self._ids))
        meta = {"dim": self.dim, "dtype": self.dtype, "count": len(self._ids), **self.meta}
        (self.path / "meta.json").write_text(json.dumps(meta, indent=2))

    def __enter__(self) -> RaggedWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:  # leave no half-written store that looks valid
            self._file.close()


class RaggedStore:
    """Read-only, memory-mapped ragged store written by :class:`RaggedWriter`."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.ids: list[str] = json.loads((self.path / "ids.json").read_text())
        self.offsets = np.load(self.path / "offsets.npy")
        self.dim = int(self.meta["dim"])
        total = int(self.offsets[-1])
        dtype = _DTYPES[self.meta["dtype"]]
        if total:
            self.data = np.memmap(self.path / "data.bin", dtype=dtype, mode="r", shape=(total, self.dim))
        else:
            self.data = np.zeros((0, self.dim), dtype=dtype)
        self._pos = {k: i for i, k in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, key: object) -> bool:
        return key in self._pos

    def __getitem__(self, key: str) -> np.ndarray:
        i = self._pos[key]
        return self.data[self.offsets[i] : self.offsets[i + 1]]

    def length(self, key: str) -> int:
        i = self._pos[key]
        return int(self.offsets[i + 1] - self.offsets[i])


def write_store(path: str | Path, items: Iterable[tuple[str, np.ndarray]], dim: int, **kwargs) -> RaggedStore:
    with RaggedWriter(path, dim, **kwargs) as writer:
        for key, arr in items:
            writer.add(key, arr)
    return RaggedStore(path)


# ----------------------------------------------------------------------------------------------- normalisation
def compute_norm_stats(store: RaggedStore, keys: Sequence[str], eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and (population) std over all *valid* frames of ``keys`` (pass training keys only).

    Accumulates in float64; features with std < ``eps`` get std 1 so normalisation never divides by zero.
    """
    if len(keys) == 0:
        raise ValueError("compute_norm_stats needs at least one utterance")
    total = np.zeros(store.dim, dtype=np.float64)
    total_sq = np.zeros(store.dim, dtype=np.float64)
    count = 0
    for key in keys:
        frames = np.asarray(store[key], dtype=np.float64)
        total += frames.sum(axis=0)
        total_sq += np.square(frames).sum(axis=0)
        count += frames.shape[0]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))
    std[std < eps] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


# ----------------------------------------------------------------------------------------------- dataset
class EmotionDataset(Dataset):
    """Utterance dataset over cached features. Items are dicts; missing modalities are simply absent."""

    def __init__(
        self,
        utt_ids: Sequence[str],
        labels: Sequence[int],
        acoustic: RaggedStore | None = None,
        lexical: RaggedStore | None = None,
        acoustic_mean: np.ndarray | None = None,
        acoustic_std: np.ndarray | None = None,
    ):
        if acoustic is None and lexical is None:
            raise ValueError("need at least one modality")
        if len(utt_ids) != len(labels):
            raise ValueError("utt_ids and labels differ in length")
        for name, store in (("acoustic", acoustic), ("lexical", lexical)):
            if store is not None:
                missing = [u for u in utt_ids if u not in store]
                if missing:
                    raise KeyError(f"{len(missing)} utterances missing from the {name} store, e.g. {missing[:3]}")
        if (acoustic_mean is None) != (acoustic_std is None):
            raise ValueError("pass both acoustic_mean and acoustic_std, or neither")
        self.utt_ids = list(utt_ids)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.acoustic = acoustic
        self.lexical = lexical
        self.acoustic_mean = None if acoustic_mean is None else np.asarray(acoustic_mean, dtype=np.float32)
        self.acoustic_std = None if acoustic_std is None else np.asarray(acoustic_std, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.utt_ids)

    def __getitem__(self, index: int) -> dict:
        key = self.utt_ids[index]
        item: dict = {"index": int(index), "label": int(self.labels[index])}
        if self.acoustic is not None:
            frames = np.array(self.acoustic[key], dtype=np.float32)
            if self.acoustic_mean is not None:
                frames = (frames - self.acoustic_mean) / self.acoustic_std
            item["acoustic"] = torch.from_numpy(frames)
        if self.lexical is not None:
            item["lexical"] = torch.from_numpy(np.array(self.lexical[key], dtype=np.float32))
        return item


def collate(batch: list[dict]) -> dict:
    """Pad each modality and return its lengths (CPU int64), computed from the tensors actually padded.

    The batch order is preserved (``index`` maps every row back to the dataset), so predictions and attention
    maps can be attached to utterances without relying on loader settings.
    """
    out: dict = {
        "index": torch.tensor([b["index"] for b in batch], dtype=torch.long),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
    }
    for modality in ("acoustic", "lexical"):
        if modality in batch[0]:
            seqs = [b[modality] for b in batch]
            out[modality] = pad_sequence(seqs, batch_first=True)
            out[f"{modality}_lengths"] = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    return out
