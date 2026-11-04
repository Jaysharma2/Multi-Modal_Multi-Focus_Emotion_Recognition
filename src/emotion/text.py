"""Transcript preprocessing for the frozen-BERT lexical features.

Mirrors ``preprocess_text`` in ``2_UnimodalClassifiers.ipynb`` (cell 44): lowercase, expand contractions,
``<s>``/``</s>`` -> ``[CLS]``/``[SEP]``, remove ``++garbage++``; ``<sil>``, ``++laughter++`` and ``++breathing++`` are
added to the tokenizer as extra special tokens (cell 39).

Bug fix: the notebook's ``IEMOCAP_lexical`` computed the sequence length *before* truncating to 512 tokens
(cell 48), so a long transcript would report a length that did not match its embedding matrix. Here truncation
happens first and the length is always taken from the embedding matrix that is actually stored.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch

EXTRA_SPECIAL_TOKENS: tuple[str, ...] = ("<sil>", "++laughter++", "++breathing++")
MAX_BERT_TOKENS = 512


def default_contraction_expander() -> Callable[[str], str]:
    """``contractions.fix`` (as in the notebooks); imported lazily because it is only needed for extraction."""
    try:
        import contractions
    except ImportError as err:  # pragma: no cover - exercised only without the optional dependency
        raise ImportError("lexical feature extraction needs `pip install contractions`") from err
    return contractions.fix


def normalise_transcript(text: str, expand_contractions: Callable[[str], str] | None = None) -> str:
    text = text.lower()
    if expand_contractions is not None:
        text = expand_contractions(text)
    return text.replace("<s>", "[CLS]").replace("</s>", "[SEP]").replace("++garbage++", "")


def encode_transcript(
    text: str,
    tokenizer,
    max_len: int = MAX_BERT_TOKENS,
    expand_contractions: Callable[[str], str] | None = None,
) -> list[int]:
    """Token ids, truncated to ``max_len`` (truncation happens *before* any length is computed)."""
    tokens = tokenizer.tokenize(normalise_transcript(text, expand_contractions))
    ids = list(tokenizer.convert_tokens_to_ids(tokens))
    if not ids:
        raise ValueError(f"transcript produced no tokens: {text!r}")
    return ids[:max_len]


def embed_token_ids(ids: Sequence[int], model) -> np.ndarray:
    """Last hidden states of a frozen encoder for one sequence -> ``(len(ids), hidden)`` float32 array."""
    device = next(model.parameters()).device
    with torch.inference_mode():
        out = model(torch.tensor([list(ids)], dtype=torch.long, device=device)).last_hidden_state[0]
    emb = out.float().cpu().numpy()
    if emb.shape[0] != len(ids):
        raise RuntimeError(f"encoder returned {emb.shape[0]} vectors for {len(ids)} tokens")
    return emb
