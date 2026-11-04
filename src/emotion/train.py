"""Training with validation-based epoch selection, and the LOSO / legacy-random protocols.

Per fold: acoustic normalisation statistics are computed on the training utterances only; every model is trained
on the training split and its epoch is selected on the validation split (UA by default, early stopping optional);
fusion models are initialised from unimodal models pretrained *inside the same fold*; the test split is predicted
exactly once, after all selection is finished.

CLI example (after ``python -m emotion.features ...``)::

    python -m emotion.train --metadata data/metadata.csv --acoustic data/features/acoustic \\
        --lexical data/features/bert --model mmmla --protocol loso --seeds 0 1 2 --out runs/mmmla_loso
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .data import EmotionDataset, RaggedStore, collate, compute_norm_stats, load_metadata
from .evaluate import format_markdown, predictions_frame, summarize_predictions, write_summary
from .labels import CLASSES
from .metrics import HEADLINE_METRICS, classification_metrics
from .models import POOLINGS, BaselineFusion, GMUFusion, UnimodalClassifier
from .splits import VAL_MODES, Fold, legacy_random_split, loso_folds

log = logging.getLogger("emotion")

MODEL_KINDS: tuple[str, ...] = ("acoustic", "lexical", "bmm", "mmmla")
PROTOCOLS: tuple[str, ...] = ("loso", "random")


@dataclass
class TrainConfig:
    model: str = "mmmla"  # acoustic | lexical | bmm | mmmla
    pooling: str = "attention"  # unimodal models only: final | mean | attention
    hidden_dim: int = 128
    num_layers: int = 2
    attention_dim: int = 64
    gmu_dim: int = 128
    dropout: float = 0.0
    lr: float = 1e-4
    weight_decay: float = 0.0
    batch_size: int = 32
    epochs: int = 15  # max epochs of the model being evaluated (fusion stage for bmm / mmmla)
    pretrain_epochs: int = 15  # max epochs of each unimodal pretraining stage (bmm / mmmla only)
    patience: int = 5  # early stopping on the validation metric; 0 disables it
    select_metric: str = "ua"  # ua | wa | macro_f1, measured on the validation split
    class_weighted: bool = False  # inverse-frequency class weights (from the training split) in the CE loss
    grad_clip: float = 0.0  # max grad norm; 0 disables clipping
    device: str = "cpu"
    num_workers: int = 0

    def validate(self) -> None:
        if self.model not in MODEL_KINDS:
            raise ValueError(f"model must be one of {MODEL_KINDS}")
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if self.select_metric not in HEADLINE_METRICS:
            raise ValueError(f"select_metric must be one of {HEADLINE_METRICS}")
        if self.epochs < 1 or (self.model in ("bmm", "mmmla") and self.pretrain_epochs < 1):
            raise ValueError("epochs and pretrain_epochs must be >= 1")


def modalities_for(kind: str) -> tuple[str, ...]:
    return (kind,) if kind in ("acoustic", "lexical") else ("acoustic", "lexical")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(dataset: Dataset, indices, batch_size: int, shuffle: bool, seed: int, num_workers: int = 0):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        Subset(dataset, [int(i) for i in indices]),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=generator,
        num_workers=num_workers,
    )


def class_weights(labels, num_classes: int = len(CLASSES)) -> torch.Tensor:
    """``n / (C * count_c)`` per class (0 for classes absent from ``labels``)."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(float)
    weights = np.where(counts > 0, counts.sum() / (num_classes * np.maximum(counts, 1)), 0.0)
    return torch.tensor(weights, dtype=torch.float32)


def forward_batch(model: nn.Module, batch: dict, device: torch.device, modality: str | None = None):
    """Run any of the four models on a collated batch -> (logits, extras)."""
    if isinstance(model, UnimodalClassifier):
        if modality is None:
            raise ValueError("unimodal models need the modality name")
        return model(batch[modality].to(device), batch[f"{modality}_lengths"]), {}
    args = (
        batch["acoustic"].to(device),
        batch["acoustic_lengths"],
        batch["lexical"].to(device),
        batch["lexical_lengths"],
    )
    if isinstance(model, GMUFusion):
        logits, alpha_a, alpha_l, gate = model(*args)
        return logits, {"alpha_acoustic": alpha_a, "alpha_lexical": alpha_l, "gate": gate}
    return model(*args), {}


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device, modality: str | None = None, keep_attention=False
) -> dict:
    """Predictions in eval mode. Attention maps (if kept) are trimmed to each utterance's valid length."""
    model.eval()
    out: dict = {"index": [], "y_true": [], "y_pred": [], "probs": [], "gate": []}
    attention: dict = {"alpha_acoustic": [], "alpha_lexical": []}
    loss_sum, n = 0.0, 0
    for batch in loader:
        logits, extras = forward_batch(model, batch, device, modality)
        labels = batch["label"].to(device)
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
        n += labels.numel()
        out["index"].append(batch["index"].numpy())
        out["y_true"].append(batch["label"].numpy())
        out["y_pred"].append(logits.argmax(dim=1).cpu().numpy())
        out["probs"].append(torch.softmax(logits, dim=1).cpu().numpy())
        if "gate" in extras:
            out["gate"].append(extras["gate"].cpu().numpy())
        if keep_attention:
            for key, mod in (("alpha_acoustic", "acoustic"), ("alpha_lexical", "lexical")):
                if key in extras:
                    lengths = batch[f"{mod}_lengths"].tolist()
                    alphas = extras[key].cpu().numpy()
                    attention[key].extend(alphas[i, :length].copy() for i, length in enumerate(lengths))
    result = {k: (np.concatenate(v) if v else None) for k, v in out.items()}
    result["loss"] = loss_sum / max(n, 1)
    if keep_attention:
        result.update({k: v for k, v in attention.items() if v})
    return result


def train_one_epoch(model, loader, optimizer, criterion, device, modality=None, grad_clip: float = 0.0) -> dict:
    model.train()
    loss_sum, correct, n = 0.0, 0, 0
    for batch in loader:
        logits, _ = forward_batch(model, batch, device, modality)
        labels = batch["label"].to(device)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        loss_sum += loss.item() * labels.numel()
        correct += int((logits.argmax(dim=1) == labels).sum())
        n += labels.numel()
    return {"train_loss": loss_sum / n, "train_wa": correct / n}


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    modality: str | None = None,
    epochs: int | None = None,
    weights: torch.Tensor | None = None,
    stage: str = "",
) -> dict:
    """Train and keep the epoch with the best *validation* score (``cfg.select_metric``); restores those weights.

    Only DataLoaders are accepted: iterating a ``Dataset``/``Subset`` (as notebook 3's training loops did) yields
    un-batched samples.
    """
    for name, loader in (("train_loader", train_loader), ("val_loader", val_loader)):
        if not isinstance(loader, DataLoader):
            raise TypeError(f"{name} must be a torch DataLoader, got {type(loader).__name__}")
    epochs = epochs or cfg.epochs
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_state, best_score, best_epoch, best_val = None, -np.inf, 0, None
    history, stale = [], 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        row = {
            "epoch": epoch,
            **train_one_epoch(model, train_loader, optimizer, criterion, device, modality, cfg.grad_clip),
        }
        val = predict(model, val_loader, device, modality)
        val_metrics = classification_metrics(val["y_true"], val["y_pred"])
        row.update({"val_loss": val["loss"], **{f"val_{k}": val_metrics[k] for k in HEADLINE_METRICS}})
        row["seconds"] = round(time.perf_counter() - start, 3)
        history.append(row)
        log.info(
            "%s epoch %d/%d train_loss %.4f val_loss %.4f val_wa %.4f val_ua %.4f",
            stage, epoch, epochs, row["train_loss"], row["val_loss"], row["val_wa"], row["val_ua"],
        )  # fmt: skip
        score = val_metrics[cfg.select_metric]
        if score > best_score:
            best_score, best_epoch, best_val = score, epoch, val_metrics
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if cfg.patience and stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "select_metric": cfg.select_metric, "best_val": best_val, "history": history}


def _unimodal(cfg: TrainConfig, input_dim: int, pooling: str) -> UnimodalClassifier:
    return UnimodalClassifier(
        input_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_classes=len(CLASSES),
        pooling=pooling,
        attention_dim=cfg.attention_dim,
        dropout=cfg.dropout,
    )


def run_fold(
    table: pd.DataFrame,
    fold: Fold,
    cfg: TrainConfig,
    seed: int,
    acoustic: RaggedStore | None = None,
    lexical: RaggedStore | None = None,
    keep_attention: bool = False,
) -> dict:
    cfg.validate()
    fold.check()
    mods = modalities_for(cfg.model)
    stores = {"acoustic": acoustic, "lexical": lexical}
    for mod in mods:
        if stores[mod] is None:
            raise ValueError(f"model {cfg.model!r} needs the {mod} feature store")
    device = torch.device(cfg.device)
    utt_ids = table["utt_id"].astype(str).tolist()
    labels = table["label"].to_numpy(dtype=int)

    mean = std = None
    if "acoustic" in mods:  # normalisation statistics from the training split only
        mean, std = compute_norm_stats(acoustic, [utt_ids[i] for i in fold.train_idx])
    dataset = EmotionDataset(
        utt_ids,
        labels,
        acoustic=acoustic if "acoustic" in mods else None,
        lexical=lexical if "lexical" in mods else None,
        acoustic_mean=mean,
        acoustic_std=std,
    )
    set_seed(seed)
    train_loader = make_loader(dataset, fold.train_idx, cfg.batch_size, True, seed, cfg.num_workers)
    val_loader = make_loader(dataset, fold.val_idx, cfg.batch_size, False, seed, cfg.num_workers)
    weights = class_weights(labels[fold.train_idx]) if cfg.class_weighted else None

    stages: dict = {}
    modality: str | None
    if cfg.model in ("acoustic", "lexical"):
        modality = cfg.model
        model = _unimodal(cfg, stores[modality].dim, cfg.pooling)
        stages[cfg.model] = fit(model, train_loader, val_loader, cfg, device, modality, cfg.epochs, weights, cfg.model)
    else:
        modality = None
        pooling = "mean" if cfg.model == "bmm" else "attention"
        pretrained = {}
        for mod in ("acoustic", "lexical"):
            unimodal = _unimodal(cfg, stores[mod].dim, pooling)
            stages[f"pretrain_{mod}"] = fit(
                unimodal, train_loader, val_loader, cfg, device, mod, cfg.pretrain_epochs, weights, f"pretrain_{mod}"
            )
            pretrained[mod] = unimodal.cpu()
        if cfg.model == "bmm":
            model = BaselineFusion.from_unimodal(pretrained["acoustic"], pretrained["lexical"])
        else:
            model = GMUFusion.from_unimodal(pretrained["acoustic"], pretrained["lexical"], gmu_dim=cfg.gmu_dim)
        stages["fusion"] = fit(model, train_loader, val_loader, cfg, device, None, cfg.epochs, weights, cfg.model)

    # The test split is used exactly once, after every training / selection decision above.
    test_loader = make_loader(dataset, fold.test_idx, cfg.batch_size, False, seed, cfg.num_workers)
    test = predict(model, test_loader, device, modality, keep_attention=keep_attention)
    preds = predictions_frame(table, test)
    return {
        "fold": fold.name,
        "seed": seed,
        "info": fold.info,
        "sizes": {"train": len(fold.train_idx), "val": len(fold.val_idx), "test": len(fold.test_idx)},
        "stages": stages,
        "test": classification_metrics(preds["y_true"], preds["y_pred"]),
        "test_loss": test["loss"],
        "predictions": preds,
        "attention": {k: test[k] for k in ("alpha_acoustic", "alpha_lexical") if k in test},
        "model": model,
        "norm_stats": None if mean is None else {"mean": mean.tolist(), "std": std.tolist()},
    }


def build_folds(table: pd.DataFrame, protocol: str, val_mode: str = "session") -> list[Fold]:
    if protocol == "loso":
        return loso_folds(table["session"].to_numpy(), table["speaker"].astype(str).to_numpy(), val_mode)
    if protocol == "random":
        return [legacy_random_split(len(table))]
    raise ValueError(f"protocol must be one of {PROTOCOLS}")


def run_protocol(
    table: pd.DataFrame,
    cfg: TrainConfig,
    protocol: str = "loso",
    seeds=(0,),
    acoustic: RaggedStore | None = None,
    lexical: RaggedStore | None = None,
    out_dir: str | Path | None = None,
    val_mode: str = "session",
    save_checkpoints: bool = False,
) -> dict:
    cfg.validate()
    folds = build_folds(table, protocol, val_mode)
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        run_info = {"protocol": protocol, "val_mode": val_mode, "seeds": list(seeds), "config": asdict(cfg)}
        (out / "config.json").write_text(json.dumps(run_info, indent=2))
    results, frames = [], {}
    for seed in seeds:
        for fold in folds:
            log.info("=== seed %d, %s (%s) ===", seed, fold.name, fold.info)
            result = run_fold(table, fold, cfg, seed, acoustic, lexical)
            frames[(seed, fold.name)] = result["predictions"]
            if out:
                fold_dir = out / f"seed{seed}" / fold.name
                fold_dir.mkdir(parents=True, exist_ok=True)
                result["predictions"].to_csv(fold_dir / "predictions.csv", index=False)
                record = {k: v for k, v in result.items() if k not in ("predictions", "model", "attention")}
                (fold_dir / "result.json").write_text(json.dumps(record, indent=2))
                if save_checkpoints:
                    torch.save(
                        {
                            "state_dict": result["model"].state_dict(),
                            "config": asdict(cfg),
                            "norm": result["norm_stats"],
                        },
                        fold_dir / "model.pt",
                    )
            results.append(result)
    summary = summarize_predictions(frames, protocol=protocol)
    if out:
        write_summary(out, summary)
    return {"summary": summary, "results": results, "folds": folds}


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m emotion.train", description=__doc__.split("\n\n")[0])
    p.add_argument("--metadata", required=True, help="metadata.csv from `python -m emotion.features metadata`")
    p.add_argument("--acoustic", help="acoustic feature store directory (openSMILE LLDs)")
    p.add_argument("--lexical", help="lexical feature store directory (cached BERT embeddings)")
    p.add_argument("--model", choices=MODEL_KINDS, default="mmmla")
    p.add_argument("--pooling", choices=POOLINGS, default="attention", help="unimodal models only")
    p.add_argument("--protocol", choices=PROTOCOLS, default="loso")
    p.add_argument("--val-mode", choices=VAL_MODES, default="session", help="LOSO validation: next session or speaker")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", required=True, help="run directory (per-fold predictions, results, summary)")
    defaults = TrainConfig()
    for name in ("hidden_dim", "num_layers", "attention_dim", "gmu_dim", "batch_size", "epochs", "pretrain_epochs"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    p.add_argument("--patience", type=int, default=defaults.patience, help="0 disables early stopping")
    for name in ("lr", "weight_decay", "dropout", "grad_clip"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    p.add_argument("--select-metric", choices=HEADLINE_METRICS, default=defaults.select_metric)
    p.add_argument("--class-weighted", action="store_true", help="inverse-frequency class-weighted cross-entropy")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-checkpoints", action="store_true", help="save each fold's selected model (state_dict)")
    p.add_argument("--num-threads", type=int, default=0, help="torch CPU threads (0 = PyTorch default)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    cfg = TrainConfig(
        model=args.model,
        pooling=args.pooling,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        attention_dim=args.attention_dim,
        gmu_dim=args.gmu_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        pretrain_epochs=args.pretrain_epochs,
        patience=args.patience,
        select_metric=args.select_metric,
        class_weighted=args.class_weighted,
        grad_clip=args.grad_clip,
        device=args.device,
    )
    table = load_metadata(args.metadata)
    acoustic = RaggedStore(args.acoustic) if args.acoustic else None
    lexical = RaggedStore(args.lexical) if args.lexical else None
    run = run_protocol(
        table, cfg, args.protocol, args.seeds, acoustic, lexical, args.out, args.val_mode, args.save_checkpoints
    )
    print(format_markdown(run["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
