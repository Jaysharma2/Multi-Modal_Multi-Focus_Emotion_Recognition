"""Transcript normalisation and the truncation fix (notebook 2 cell 48 computed the length before truncating)."""

import numpy as np
import pytest
import torch

from emotion.text import embed_token_ids, encode_transcript, normalise_transcript


class WordTokenizer:
    """Stand-in tokenizer: one id per whitespace token."""

    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, tokens):
        return list(range(len(tokens)))


class StubEncoder(torch.nn.Module):
    def __init__(self, hidden=4):
        super().__init__()
        self.emb = torch.nn.Embedding(1000, hidden)

    def forward(self, ids):
        class Out:
            pass

        out = Out()
        out.last_hidden_state = self.emb(ids)
        return out


def test_normalise_transcript_matches_notebook_rules():
    text = "<s> <sil> THAT'S ++GARBAGE++ FINE ++LAUGHTER++ </s>"
    expand = lambda t: t.replace("that's", "that is")  # noqa: E731
    assert normalise_transcript(text, expand) == "[CLS] <sil> that is  fine ++laughter++ [SEP]"


def test_long_transcript_length_equals_embedded_rows():
    """A 600-token transcript is truncated to 512 *before* its length is taken (regression for nb2 cell 48)."""
    text = " ".join(["w"] * 600)
    ids = encode_transcript(text, WordTokenizer(), max_len=512)
    assert len(ids) == 512
    emb = embed_token_ids(ids, StubEncoder())
    assert emb.shape == (512, 4) and emb.dtype == np.float32


def test_empty_transcript_is_an_error():
    with pytest.raises(ValueError):
        encode_transcript("", WordTokenizer())
