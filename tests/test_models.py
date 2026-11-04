"""Masked pooling, batch invariance, fusion initialisation, GMU gate range and parameter counts."""

import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from emotion.models import (
    GMU,
    BaselineFusion,
    ContextAttention,
    GMUFusion,
    UnimodalClassifier,
    count_parameters,
    lengths_to_mask,
    masked_mean,
    run_bilstm,
)

ATOL = 1e-5


def _padded(seqs, extra_padding=0):
    """Pad a list of (T_i, D) tensors, optionally with extra all-zero steps beyond the longest sequence."""
    x = pad_sequence(seqs, batch_first=True)
    if extra_padding:
        x = torch.cat([x, torch.zeros(x.size(0), extra_padding, x.size(2))], dim=1)
    return x, torch.tensor([s.shape[0] for s in seqs])


# ------------------------------------------------------------------------------------------- masked pooling
def test_masked_mean_equals_per_sample_unpadded_mean():
    torch.manual_seed(0)
    seqs = [torch.randn(t, 6) for t in (3, 9, 1, 5)]
    x, lengths = _padded(seqs, extra_padding=4)
    pooled = masked_mean(x, lengths_to_mask(lengths, x.size(1)))
    for i, s in enumerate(seqs):
        torch.testing.assert_close(pooled[i], s.mean(dim=0), atol=ATOL, rtol=0)


def test_masked_attention_gives_zero_weight_to_padding_and_matches_unpadded():
    torch.manual_seed(0)
    att = ContextAttention(6, 4)
    seqs = [torch.randn(t, 6) for t in (2, 7, 4)]
    x, lengths = _padded(seqs, extra_padding=3)
    mask = lengths_to_mask(lengths, x.size(1))
    z, alpha = att(x, mask)
    assert torch.all(alpha[~mask] == 0)
    torch.testing.assert_close(alpha.sum(dim=1), torch.ones(len(seqs)), atol=ATOL, rtol=0)
    for i, s in enumerate(seqs):
        z_i, alpha_i = att(s.unsqueeze(0), torch.ones(1, s.shape[0], dtype=torch.bool))
        torch.testing.assert_close(z[i], z_i[0], atol=ATOL, rtol=0)
        torch.testing.assert_close(alpha[i, : s.shape[0]], alpha_i[0], atol=ATOL, rtol=0)


def test_final_pooling_is_h_n_of_each_direction():
    """``final`` = [forward state after the last valid step ; backward state after reading back to step 0]."""
    torch.manual_seed(0)
    model = UnimodalClassifier(5, hidden_dim=4, num_layers=2, pooling="final").eval()
    seqs = [torch.randn(t, 5) for t in (6, 3)]
    x, lengths = _padded(seqs, extra_padding=2)
    with torch.no_grad():
        out, final = run_bilstm(model.rnn, x, lengths)
        for i, t in enumerate(lengths.tolist()):
            torch.testing.assert_close(final[i, :4], out[i, t - 1, :4], atol=ATOL, rtol=0)
            torch.testing.assert_close(final[i, 4:], out[i, 0, 4:], atol=ATOL, rtol=0)
        # Unlike the notebook's x[:, len-1], the backward half depends on earlier frames.
        changed = x.clone()
        changed[0, :5] += 3.0
        _, final_changed = run_bilstm(model.rnn, changed, lengths)
    assert not torch.allclose(final[0, 4:], final_changed[0, 4:])


def test_padded_outputs_are_zero_and_keep_input_length():
    torch.manual_seed(0)
    rnn = UnimodalClassifier(3, hidden_dim=4, pooling="mean").rnn
    x, lengths = _padded([torch.randn(2, 3), torch.randn(5, 3)], extra_padding=3)
    out, _ = run_bilstm(rnn, x, lengths)
    assert out.shape == (2, 8, 8)
    assert torch.all(out[0, 2:] == 0)


@pytest.mark.parametrize("bad", [torch.tensor([0, 3]), torch.tensor([3, 9]), torch.tensor([3])])
def test_invalid_lengths_are_rejected(bad):
    rnn = UnimodalClassifier(3, hidden_dim=4, pooling="mean").rnn
    with pytest.raises(ValueError):
        run_bilstm(rnn, torch.randn(2, 4, 3), bad)


# ------------------------------------------------------------------------------------------- batch invariance
@pytest.mark.parametrize("pooling", ["final", "mean", "attention"])
def test_unimodal_batch_invariance(pooling):
    torch.manual_seed(0)
    model = UnimodalClassifier(7, hidden_dim=8, num_layers=2, pooling=pooling, attention_dim=5).eval()
    short, longer = torch.randn(4, 7), torch.randn(15, 7)
    with torch.no_grad():
        alone = model(short.unsqueeze(0), torch.tensor([4]))
        x, lengths = _padded([short, longer], extra_padding=2)
        in_batch = model(x, lengths)
    torch.testing.assert_close(in_batch[0], alone[0], atol=ATOL, rtol=0)


def _mm_pair(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        [torch.randn(5, 7, generator=g), torch.randn(17, 7, generator=g)],
        [torch.randn(3, 6, generator=g), torch.randn(9, 6, generator=g)],
    )


@pytest.mark.parametrize("cls", [BaselineFusion, GMUFusion])
def test_fusion_batch_invariance(cls):
    torch.manual_seed(0)
    kwargs = dict(input_dim_a=7, input_dim_l=6, hidden_dim=8, num_layers=2)
    if cls is GMUFusion:
        kwargs.update(attention_dim=5, gmu_dim=4)
    model = cls(**kwargs).eval()
    acoustic, lexical = _mm_pair()
    with torch.no_grad():
        alone = model(acoustic[0][None], torch.tensor([5]), lexical[0][None], torch.tensor([3]))
        xa, la = _padded(acoustic, extra_padding=1)
        xl, ll = _padded(lexical, extra_padding=2)
        in_batch = model(xa, la, xl, ll)
    if cls is GMUFusion:
        logits_alone, alpha_a_alone, alpha_l_alone, z_alone = alone
        logits, alpha_a, alpha_l, z = in_batch
        torch.testing.assert_close(alpha_a[0, :5], alpha_a_alone[0], atol=ATOL, rtol=0)
        torch.testing.assert_close(alpha_l[0, :3], alpha_l_alone[0], atol=ATOL, rtol=0)
        assert torch.all(alpha_a[0, 5:] == 0) and torch.all(alpha_l[0, 3:] == 0)
        torch.testing.assert_close(z[0], z_alone[0], atol=ATOL, rtol=0)
    else:
        logits_alone, logits = alone, in_batch
    torch.testing.assert_close(logits[0], logits_alone[0], atol=ATOL, rtol=0)


# ------------------------------------------------------------------------------------------- fusion init
def test_bmm_initialisation_equals_sum_of_unimodal_logits():
    torch.manual_seed(0)
    acoustic = UnimodalClassifier(7, hidden_dim=8, pooling="mean").eval()
    lexical = UnimodalClassifier(6, hidden_dim=8, pooling="mean").eval()
    fused = BaselineFusion.from_unimodal(acoustic, lexical).eval()
    (a0, a1), (l0, l1) = _mm_pair(1)
    xa, la = _padded([a0, a1])
    xl, ll = _padded([l0, l1])
    with torch.no_grad():
        expected = acoustic(xa, la) + lexical(xl, ll)
        got = fused(xa, la, xl, ll)
    torch.testing.assert_close(got, expected, atol=ATOL, rtol=0)


def test_bmm_requires_mean_pooling_models():
    with pytest.raises(ValueError, match="mean-pooling"):
        BaselineFusion.from_unimodal(UnimodalClassifier(7, pooling="attention"), UnimodalClassifier(6, pooling="mean"))


def test_gmu_fusion_copies_both_pretrained_attention_modules():
    """Regression for notebook 3 cell 58 (``LL_attention_a.load_state_dict`` without ``self.``)."""
    torch.manual_seed(0)
    acoustic = UnimodalClassifier(7, hidden_dim=8, pooling="attention", attention_dim=5)
    lexical = UnimodalClassifier(6, hidden_dim=8, pooling="attention", attention_dim=5)
    fused = GMUFusion.from_unimodal(acoustic, lexical, gmu_dim=4)
    for fused_part, source in (
        (fused.LL_attention_a, acoustic.attention),
        (fused.LL_attention_l, lexical.attention),
        (fused.blstm_acoustic, acoustic.rnn),
        (fused.blstm_lex, lexical.rnn),
    ):
        for (name, p), (_, q) in zip(fused_part.state_dict().items(), source.state_dict().items(), strict=True):
            assert torch.equal(p, q), name


def test_gmu_gate_in_unit_interval_and_output_bounded():
    torch.manual_seed(0)
    gmu = GMU(6, 5, 4)
    x_a, x_l = 10 * torch.randn(32, 6), 10 * torch.randn(32, 5)
    h, z = gmu(x_a, x_l)
    assert z.shape == (32, 4) and h.shape == (32, 4)
    assert torch.all((z >= 0) & (z <= 1))
    assert torch.all(h.abs() <= 1)
    # h is a convex combination of the two tanh branches
    h_a, h_l = torch.tanh(gmu.fc_acoustic(x_a)), torch.tanh(gmu.fc_lex(x_l))
    assert torch.all(h <= torch.maximum(h_a, h_l) + 1e-6) and torch.all(h >= torch.minimum(h_a, h_l) - 1e-6)


# ------------------------------------------------------------------------------------------- sizes
def test_parameter_counts_match_the_notebook_architectures():
    """Hand-checked counts (register 13.10): unchanged architectures, so state dicts stay comparable."""
    assert count_parameters(UnimodalClassifier(65, 128, 2, 4, pooling="attention", attention_dim=64)) == 612_484
    assert count_parameters(UnimodalClassifier(768, 128, 2, 4, pooling="attention", attention_dim=64)) == 1_332_356
    assert count_parameters(BaselineFusion(65, 768, 128, 2, 4)) == 1_911_812
    assert count_parameters(GMUFusion(65, 768, 128, 2, attention_dim=64, gmu_dim=128, num_classes=4)) == 2_074_756


def test_state_dict_keys_match_the_notebook_classes():
    keys = set(UnimodalClassifier(65, pooling="attention").state_dict())
    assert {"attention.wh.weight", "attention.wh.bias", "attention.v", "fc.weight", "fc.bias"} <= keys
    keys = set(GMUFusion().state_dict())
    assert {"LL_attention_a.v", "LL_attention_l.v", "gmu.fc_gate.weight", "fc_mm.weight"} <= keys
    assert any(k.startswith("blstm_acoustic.") for k in keys) and any(k.startswith("blstm_lex.") for k in keys)
