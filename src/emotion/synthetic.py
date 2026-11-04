"""A tiny synthetic corpus with IEMOCAP's structure (sessions x speakers), for tests and smoke runs only.

Numbers obtained on it say nothing about emotion recognition; they only show that the pipeline runs::

    python -m emotion.synthetic --out runs/synthetic_data
    python -m emotion.train --metadata runs/synthetic_data/metadata.csv --acoustic runs/synthetic_data/acoustic \\
        --lexical runs/synthetic_data/lexical --model mmmla --protocol loso --epochs 2 --pretrain-epochs 2 \\
        --hidden-dim 16 --attention-dim 8 --gmu-dim 8 --batch-size 8 --lr 5e-3 --num-threads 1 \\
        --out runs/synthetic_mmmla
    python -m emotion.evaluate --run-dir runs/synthetic_mmmla
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import METADATA_COLUMNS, write_store
from .labels import CLASSES


def make_synthetic_corpus(
    out_dir: str | Path,
    n_sessions: int = 5,
    utts_per_speaker: int = 8,
    acoustic_dim: int = 65,
    lexical_dim: int = 32,
    acoustic_len: tuple[int, int] = (20, 60),
    lexical_len: tuple[int, int] = (4, 12),
    signal: float = 1.0,
    seed: int = 0,
) -> dict[str, Path]:
    """Write ``metadata.csv``, ``acoustic/`` and ``lexical/`` stores; class information is a weak mean shift."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, acoustic, lexical = [], [], []
    n_classes = len(CLASSES)
    for session in range(1, n_sessions + 1):
        for gender in ("F", "M"):
            speaker_offset_a = rng.normal(0.0, 0.5, size=acoustic_dim)  # speaker variability
            for k in range(utts_per_speaker):
                label = (k + session + (gender == "M")) % n_classes
                utt_id = f"Ses{session:02d}F_impro01_{gender}{k:03d}"
                frames = rng.normal(size=(int(rng.integers(*acoustic_len)), acoustic_dim)) + speaker_offset_a
                frames[:, label] += signal
                tokens = rng.normal(size=(int(rng.integers(*lexical_len)), lexical_dim))
                tokens[:, label] += signal
                acoustic.append((utt_id, frames))
                lexical.append((utt_id, tokens))
                rows.append(
                    {
                        "utt_id": utt_id,
                        "session": session,
                        "speaker": f"Ses{session:02d}{gender}",
                        "gender": gender,
                        "method": "impro",
                        "raw_emotion": CLASSES[label],
                        "emotion": CLASSES[label],
                        "label": label,
                        "transcript": "<s> synthetic </s>",
                        "start_frames": "0 10",
                        "audio_path": "",
                        "transcript_path": "",
                    }
                )
    pd.DataFrame(rows, columns=list(METADATA_COLUMNS)).to_csv(out / "metadata.csv", index=False)
    write_store(out / "acoustic", acoustic, acoustic_dim, meta={"synthetic": True})
    write_store(out / "lexical", lexical, lexical_dim, meta={"synthetic": True})
    return {"metadata": out / "metadata.csv", "acoustic": out / "acoustic", "lexical": out / "lexical"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m emotion.synthetic", description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--utts-per-speaker", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    paths = make_synthetic_corpus(args.out, utts_per_speaker=args.utts_per_speaker, seed=args.seed)
    print({k: str(v) for k, v in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
