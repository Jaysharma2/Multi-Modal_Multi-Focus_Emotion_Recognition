"""Build the metadata table and cache features to disk (run once; training reads only the caches).

Subcommands::

    python -m emotion.features metadata --iemocap-root IEMOCAP_full_release --out data/metadata.csv
    python -m emotion.features acoustic --iemocap-root IEMOCAP_full_release --metadata data/metadata.csv \\
        --out data/features/acoustic
    python -m emotion.features lexical  --metadata data/metadata.csv --out data/features/bert

``acoustic`` = openSMILE ComParE_2016 low-level descriptors (65 per 10 ms frame), as in notebook 1 cells 46-47.
``lexical`` = last hidden states of a *frozen* ``bert-base-uncased`` over the ground-truth transcripts (notebook 2
cells 39, 44, 48), computed once instead of in every ``__getitem__`` call of every epoch.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import RaggedStore, RaggedWriter, build_metadata, load_metadata
from .text import (
    EXTRA_SPECIAL_TOKENS,
    MAX_BERT_TOKENS,
    default_contraction_expander,
    embed_token_ids,
    encode_transcript,
)


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


# ----------------------------------------------------------------------------------------------- acoustic
def make_compare_lld_extractor():
    import opensmile

    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.ComParE_2016,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
    )


def extract_acoustic(
    table: pd.DataFrame, iemocap_root: str | Path, out_dir: str | Path, smile=None, dtype: str = "float32"
) -> RaggedStore:
    """openSMILE LLDs for every utterance in ``table`` (column ``audio_path`` relative to ``iemocap_root``)."""
    smile = smile if smile is not None else make_compare_lld_extractor()
    names = list(smile.feature_names)
    meta = {"features": "openSMILE ComParE_2016 LowLevelDescriptors", "feature_names": names}
    meta["opensmile_version"] = _version("opensmile")
    root = Path(iemocap_root)
    with RaggedWriter(out_dir, dim=len(names), dtype=dtype, meta=meta) as writer:
        for utt_id, rel in zip(table["utt_id"], table["audio_path"], strict=True):
            frames = smile.process_file(str(root / rel))
            writer.add(str(utt_id), np.asarray(frames, dtype=np.float32))
    return RaggedStore(out_dir)


# ----------------------------------------------------------------------------------------------- lexical
def load_frozen_bert(name_or_path: str = "bert-base-uncased", seed: int = 0, device: str = "cpu"):
    """Tokenizer + frozen BERT with the notebooks' extra special tokens.

    The embeddings of the added tokens are freshly (randomly) initialised by ``resize_token_embeddings`` and never
    trained; ``seed`` makes them reproducible for a given ``transformers`` version.
    """
    from transformers import BertModel, BertTokenizer

    tokenizer = BertTokenizer.from_pretrained(name_or_path)
    tokenizer.add_special_tokens({"additional_special_tokens": list(EXTRA_SPECIAL_TOKENS)})
    torch.manual_seed(seed)
    model = BertModel.from_pretrained(name_or_path)
    model.resize_token_embeddings(len(tokenizer))
    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return tokenizer, model


def extract_lexical(
    table: pd.DataFrame,
    out_dir: str | Path,
    tokenizer,
    model,
    max_len: int = MAX_BERT_TOKENS,
    expand_contractions: Callable[[str], str] | None = None,
    meta: dict | None = None,
) -> RaggedStore:
    """Cache ``(n_tokens, hidden)`` embeddings per utterance; also writes ``tokens.json`` (wordpieces per utterance)."""
    out_dir = Path(out_dir)
    tokens: dict[str, list[str]] = {}
    info = {"features": "frozen BERT last_hidden_state", "max_len": max_len, **(meta or {})}
    info["transformers_version"] = _version("transformers")
    with RaggedWriter(out_dir, dim=int(model.config.hidden_size), meta=info) as writer:
        for utt_id, text in zip(table["utt_id"], table["transcript"], strict=True):
            ids = encode_transcript(str(text), tokenizer, max_len, expand_contractions)
            writer.add(str(utt_id), embed_token_ids(ids, model))
            tokens[str(utt_id)] = tokenizer.convert_ids_to_tokens(ids)
    (out_dir / "tokens.json").write_text(json.dumps(tokens))
    return RaggedStore(out_dir)


# ----------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m emotion.features", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_meta = sub.add_parser("metadata", help="utterance table with labels, speakers and transcripts")
    p_meta.add_argument("--iemocap-root", required=True)
    p_meta.add_argument("--labels-csv", help="optional iemocap_full_dataset.csv (as used by the notebooks)")
    p_meta.add_argument("--out", required=True)

    p_ac = sub.add_parser("acoustic", help="openSMILE ComParE_2016 LLD cache")
    p_ac.add_argument("--iemocap-root", required=True)
    p_ac.add_argument("--metadata", required=True)
    p_ac.add_argument("--out", required=True)
    p_ac.add_argument("--dtype", choices=("float32", "float16"), default="float32")

    p_lex = sub.add_parser("lexical", help="frozen-BERT embedding cache")
    p_lex.add_argument("--metadata", required=True)
    p_lex.add_argument("--out", required=True)
    p_lex.add_argument("--bert", default="bert-base-uncased", help="model name or local directory")
    p_lex.add_argument("--max-len", type=int, default=MAX_BERT_TOKENS)
    p_lex.add_argument("--seed", type=int, default=0, help="seed for the added special-token embeddings")
    p_lex.add_argument("--device", default="cpu")
    p_lex.add_argument("--no-contractions", action="store_true", help="skip contraction expansion")

    args = parser.parse_args(argv)
    if args.command == "metadata":
        table, report = build_metadata(args.iemocap_root, args.labels_csv)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        out.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
        print(f"wrote {len(table)} utterances to {out}; label counts {report['final_label_counts']}")
    elif args.command == "acoustic":
        store = extract_acoustic(load_metadata(args.metadata), args.iemocap_root, args.out, dtype=args.dtype)
        print(f"wrote {len(store)} acoustic sequences ({store.dim} LLDs per frame) to {args.out}")
    else:
        tokenizer, model = load_frozen_bert(args.bert, seed=args.seed, device=args.device)
        expand = None if args.no_contractions else default_contraction_expander()
        meta = {"bert": args.bert, "seed": args.seed, "contractions": not args.no_contractions}
        store = extract_lexical(load_metadata(args.metadata), args.out, tokenizer, model, args.max_len, expand, meta)
        print(f"wrote {len(store)} lexical sequences ({store.dim}-d) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
