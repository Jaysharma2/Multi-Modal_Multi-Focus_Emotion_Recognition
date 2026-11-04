import pytest
import torch

from emotion.synthetic import make_synthetic_corpus

torch.set_num_threads(1)  # tiny models: threading overhead dominates


@pytest.fixture(scope="session")
def synthetic_corpus(tmp_path_factory):
    """5 sessions x 2 speakers x 6 utterances (60 utterances, all 4 classes in every session)."""
    out = tmp_path_factory.mktemp("synthetic")
    return make_synthetic_corpus(
        out, utts_per_speaker=6, acoustic_dim=12, lexical_dim=10, acoustic_len=(8, 24), lexical_len=(3, 8), signal=1.5
    )
