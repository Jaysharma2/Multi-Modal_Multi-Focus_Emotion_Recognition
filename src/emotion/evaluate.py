"""Recompute and summarise metrics from the per-fold prediction files of a run directory.

Metrics are always recomputed from ``seed*/<fold>/predictions.csv`` (one row per test utterance), so the numbers in
``summary.md`` can be audited independently of the training code::

    python -m emotion.evaluate --run-dir runs/mmmla_loso
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import CLASSES
from .metrics import HEADLINE_METRICS, classification_metrics, format_mean_std, summarize

GATE_NOTE = (
    "mean over test utterances of the per-utterance average GMU gate z (weight on the acoustic branch; 1 - z on the "
    "lexical branch). z gates tanh-projected features, so it is a descriptive statistic, not a calibrated "
    "'contribution' of a modality."
)


def predictions_frame(table: pd.DataFrame, pred: dict) -> pd.DataFrame:
    """One row per predicted utterance: ids, true/predicted class index, class probabilities (+ mean gate)."""
    idx = np.asarray(pred["index"], dtype=int)
    expected = table["label"].to_numpy(dtype=int)[idx]
    if not np.array_equal(expected, np.asarray(pred["y_true"], dtype=int)):
        raise RuntimeError("prediction rows are not aligned with the metadata table")
    frame = pd.DataFrame(
        {
            "utt_id": table["utt_id"].astype(str).to_numpy()[idx],
            "session": table["session"].to_numpy()[idx],
            "speaker": table["speaker"].astype(str).to_numpy()[idx],
            "y_true": pred["y_true"],
            "y_pred": pred["y_pred"],
        }
    )
    for j, cls in enumerate(CLASSES):
        frame[f"p_{cls}"] = pred["probs"][:, j]
    if pred.get("gate") is not None:
        frame["gate_mean"] = pred["gate"].mean(axis=1)
    return frame


def summarize_predictions(frames: dict, protocol: str | None = None) -> dict:
    """``frames``: ``{(seed, fold_name): predictions DataFrame}`` -> per-fold metrics, per-seed and overall mean±std."""
    if not frames:
        raise ValueError("no prediction frames")
    per_fold, by_seed, everything = {}, defaultdict(list), []
    for (seed, fold), frame in sorted(frames.items()):
        metrics = classification_metrics(frame["y_true"], frame["y_pred"])
        per_fold[f"seed{seed}/{fold}"] = metrics
        by_seed[str(seed)].append(metrics)
        everything.append(metrics)
    summary = {
        "protocol": protocol,
        "classes": list(CLASSES),
        "per_fold": per_fold,
        "per_seed": {seed: summarize(ms) for seed, ms in by_seed.items()},
        "overall": summarize(everything),
    }
    if all("gate_mean" in f.columns for f in frames.values()):
        gates = pd.concat(list(frames.values()), ignore_index=True)
        summary["gmu_gate"] = {
            "note": GATE_NOTE,
            "mean": float(gates["gate_mean"].mean()),
            "std": float(gates["gate_mean"].std(ddof=1)) if len(gates) > 1 else 0.0,
            "by_true_class": {CLASSES[c]: float(g["gate_mean"].mean()) for c, g in gates.groupby("y_true", sort=True)},
        }
    return summary


def format_markdown(summary: dict) -> str:
    protocol = summary.get("protocol")
    title = {
        "loso": "Leave-one-session-out (speaker-independent) test results",
        "random": "Legacy random 80/20 utterance split (NOT speaker-independent) test results",
    }.get(protocol, "Test results")
    lines = [f"### {title}", "", "| fold | n | WA (%) | UA (%) | macro-F1 (%) |", "|---|---|---|---|---|"]
    for name, m in summary["per_fold"].items():
        lines.append(f"| {name} | {m['n']} | {100 * m['wa']:.2f} | {100 * m['ua']:.2f} | {100 * m['macro_f1']:.2f} |")
    overall = summary["overall"]
    cells = " | ".join(format_mean_std(overall[k]) for k in HEADLINE_METRICS)
    lines.append(f"| **mean ± std (sample std over {overall['n_folds']} fold runs)** | | {cells} |")
    if len(summary["per_seed"]) > 1:
        for seed, s in summary["per_seed"].items():
            cells = " | ".join(format_mean_std(s[k]) for k in HEADLINE_METRICS)
            lines.append(f"| seed {seed}: mean ± std over {s['n_folds']} folds | | {cells} |")
    cm = np.asarray(overall["confusion_matrix_sum"])
    lines += ["", "Confusion matrix summed over fold runs (rows = true, columns = predicted):", ""]
    lines.append("| true \\ pred | " + " | ".join(CLASSES) + " |")
    lines.append("|---" * (len(CLASSES) + 1) + "|")
    for i, cls in enumerate(CLASSES):
        lines.append(f"| {cls} | " + " | ".join(str(int(v)) for v in cm[i]) + " |")
    if "gmu_gate" in summary:
        g = summary["gmu_gate"]
        lines += ["", f"GMU gate: mean {g['mean']:.3f} (std {g['std']:.3f}) — {g['note']}"]
    return "\n".join(lines) + "\n"


def write_summary(run_dir: str | Path, summary: dict) -> None:
    run_dir = Path(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "summary.md").write_text(format_markdown(summary))


def load_run(run_dir: str | Path) -> tuple[dict, str | None]:
    run_dir = Path(run_dir)
    frames = {}
    for path in sorted(run_dir.glob("seed*/*/predictions.csv")):
        match = re.fullmatch(r"seed(-?\d+)", path.parent.parent.name)
        if match:
            frames[(int(match.group(1)), path.parent.name)] = pd.read_csv(path)
    if not frames:
        raise FileNotFoundError(f"no seed*/<fold>/predictions.csv files under {run_dir}")
    protocol = None
    if (run_dir / "config.json").exists():
        protocol = json.loads((run_dir / "config.json").read_text()).get("protocol")
    return frames, protocol


def summarize_run(run_dir: str | Path, write: bool = True) -> dict:
    frames, protocol = load_run(run_dir)
    summary = summarize_predictions(frames, protocol)
    if write:
        write_summary(run_dir, summary)
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m emotion.evaluate", description=__doc__.split("\n\n")[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--no-write", action="store_true", help="print only; do not (re)write summary.json / summary.md")
    args = p.parse_args(argv)
    print(format_markdown(summarize_run(args.run_dir, write=not args.no_write)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
