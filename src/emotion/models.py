"""BiLSTM encoders with length-masked pooling, and the two fusion models (B-MM, MMMLA/GMU).

Architectures and attribute names follow the original notebooks (``rnn``/``attention``/``fc`` for unimodal
models; ``blstm_acoustic``/``blstm_lex``/``LL_attention_*``/``gmu``/``fc_mm`` for fusion models), so state dicts
saved from the notebook classes have the same keys and parameter counts. Behavioural fixes:

* mean pooling divides by each utterance's own length, not by the longest utterance in the batch;
* attention scores of padded steps are set to ``-inf`` before the softmax, so padding gets exactly zero weight;
* "last block" pooling (``x[:, len-1]``, whose backward half has run a single recurrent step) is replaced by
  ``final`` pooling: the final hidden state of each direction (``h_n``), i.e. forward state after the last valid
  step and backward state after the first step;
* the GMU model copies the pretrained acoustic attention weights (the notebook line lacked ``self.``).

All poolings are therefore invariant to how much padding a batch adds (see ``tests/test_models.py``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

POOLINGS: tuple[str, ...] = ("final", "mean", "attention")


def lengths_to_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Boolean ``(B, T)`` mask, ``True`` on valid steps."""
    lengths = lengths.to(torch.long)
    total = int(lengths.max()) if max_len is None else int(max_len)
    return torch.arange(total, device=lengths.device)[None, :] < lengths[:, None]


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid steps only. ``x``: ``(B, T, D)``, ``mask``: ``(B, T)`` bool."""
    weights = mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def run_bilstm(rnn: nn.LSTM, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a (bi)LSTM on a padded batch.

    Returns the padded outputs ``(B, T, 2H)`` (zeros on padding, ``T == x.size(1)``) and the final states of the
    top layer ``(B, 2H)`` = ``[forward h_n ; backward h_n]``.
    """
    if lengths.dim() != 1 or lengths.numel() != x.size(0):
        raise ValueError(f"lengths must be 1-D with one entry per sequence, got shape {tuple(lengths.shape)}")
    lengths_cpu = lengths.detach().to("cpu", torch.long)
    if int(lengths_cpu.max()) > x.size(1) or int(lengths_cpu.min()) < 1:
        raise ValueError(f"lengths must lie in [1, {x.size(1)}], got {lengths_cpu.tolist()}")
    packed = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
    out, (h_n, _) = rnn(packed)
    out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
    final = torch.cat([h_n[-2], h_n[-1]], dim=-1) if rnn.bidirectional else h_n[-1]
    return out, final


class ContextAttention(nn.Module):
    """Additive attention with a learned context vector, masked over padding.

    ``e_t = v^T tanh(W h_t + b)``; ``alpha = softmax(e)`` over valid steps; ``z = sum_t alpha_t h_t``.
    ``v`` keeps the notebook's ``torch.rand`` initialisation.
    """

    def __init__(self, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.wh = nn.Linear(hidden_dim, attention_dim)
        self.v = nn.Parameter(torch.rand(attention_dim, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.tanh(self.wh(x)).matmul(self.v).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(scores, dim=1)
        z = torch.bmm(alpha.unsqueeze(1), x).squeeze(1)
        return z, alpha


def _bilstm(input_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> nn.LSTM:
    return nn.LSTM(
        input_size=input_dim,
        hidden_size=hidden_dim,
        num_layers=num_layers,
        batch_first=True,
        bidirectional=True,
        dropout=dropout if num_layers > 1 else 0.0,
    )


class UnimodalClassifier(nn.Module):
    """BiLSTM -> pooling (``final`` | ``mean`` | ``attention``) -> linear classifier."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 4,
        pooling: str = "attention",
        attention_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
        self.pooling = pooling
        self.rnn = _bilstm(input_dim, hidden_dim, num_layers, dropout)
        self.attention = ContextAttention(2 * hidden_dim, attention_dim) if pooling == "attention" else None
        self.fc = nn.Linear(2 * hidden_dim, num_classes)

    def pool(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        out, final = run_bilstm(self.rnn, x, lengths)
        if self.pooling == "final":
            return final, None
        mask = lengths_to_mask(lengths.to(out.device), out.size(1))
        if self.pooling == "mean":
            return masked_mean(out, mask), None
        return self.attention(out, mask)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.pool(x, lengths)
        return self.fc(pooled)


class BaselineFusion(nn.Module):
    """B-MM: concatenate the (masked-)mean-pooled BiLSTM outputs of both modalities -> linear.

    :meth:`from_unimodal` copies two pretrained mean-pooling unimodal models and initialises
    ``fc_mm = [W_a | W_l]``, ``b = b_a + b_l`` so that, before fine-tuning, the logits equal the *sum* of the two
    unimodal logits (late fusion / product of experts).
    """

    def __init__(
        self,
        input_dim_a: int = 65,
        input_dim_l: int = 768,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.blstm_acoustic = _bilstm(input_dim_a, hidden_dim, num_layers, dropout)
        self.blstm_lex = _bilstm(input_dim_l, hidden_dim, num_layers, dropout)
        self.fc_mm = nn.Linear(4 * hidden_dim, num_classes)

    @classmethod
    def from_unimodal(cls, acoustic: UnimodalClassifier, lexical: UnimodalClassifier) -> BaselineFusion:
        for name, model in (("acoustic", acoustic), ("lexical", lexical)):
            if model.pooling != "mean":
                raise ValueError(f"B-MM is initialised from mean-pooling models; {name} uses {model.pooling!r}")
        if acoustic.rnn.hidden_size != lexical.rnn.hidden_size or acoustic.rnn.num_layers != lexical.rnn.num_layers:
            raise ValueError("acoustic and lexical encoders must share hidden size and depth")
        fused = cls(
            input_dim_a=acoustic.rnn.input_size,
            input_dim_l=lexical.rnn.input_size,
            hidden_dim=acoustic.rnn.hidden_size,
            num_layers=acoustic.rnn.num_layers,
            num_classes=acoustic.fc.out_features,
            dropout=acoustic.rnn.dropout,
        )
        fused.blstm_acoustic.load_state_dict(acoustic.rnn.state_dict())
        fused.blstm_lex.load_state_dict(lexical.rnn.state_dict())
        with torch.no_grad():
            fused.fc_mm.weight.copy_(torch.cat([acoustic.fc.weight, lexical.fc.weight], dim=1))
            fused.fc_mm.bias.copy_(acoustic.fc.bias + lexical.fc.bias)
        return fused

    def forward(self, x_a: torch.Tensor, len_a: torch.Tensor, x_l: torch.Tensor, len_l: torch.Tensor) -> torch.Tensor:
        out_a, _ = run_bilstm(self.blstm_acoustic, x_a, len_a)
        out_l, _ = run_bilstm(self.blstm_lex, x_l, len_l)
        u_a = masked_mean(out_a, lengths_to_mask(len_a.to(out_a.device), out_a.size(1)))
        u_l = masked_mean(out_l, lengths_to_mask(len_l.to(out_l.device), out_l.size(1)))
        return self.fc_mm(torch.cat([u_a, u_l], dim=1))


class GMU(nn.Module):
    """Gated Multimodal Unit (Arevalo et al., 2017).

    ``h_a = tanh(W_a x_a)``, ``h_l = tanh(W_l x_l)``, ``z = sigmoid(W_z [x_a; x_l])``, ``h = z*h_a + (1-z)*h_l``.
    """

    def __init__(self, input_dim_a: int, input_dim_l: int, hidden_out_dim: int):
        super().__init__()
        self.fc_acoustic = nn.Linear(input_dim_a, hidden_out_dim)
        self.fc_lex = nn.Linear(input_dim_l, hidden_out_dim)
        self.fc_gate = nn.Linear(input_dim_a + input_dim_l, hidden_out_dim)

    def forward(self, x_a: torch.Tensor, x_l: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_a = torch.tanh(self.fc_acoustic(x_a))
        h_l = torch.tanh(self.fc_lex(x_l))
        z = torch.sigmoid(self.fc_gate(torch.cat([x_a, x_l], dim=1)))
        return z * h_a + (1 - z) * h_l, z


class GMUFusion(nn.Module):
    """MMMLA: per-modality BiLSTM + masked context attention ("low-level" attention) -> GMU -> linear.

    ``forward`` returns ``(logits, alpha_acoustic (B,T_a), alpha_lexical (B,T_l), gate z (B,gmu_dim))``.
    """

    def __init__(
        self,
        input_dim_a: int = 65,
        input_dim_l: int = 768,
        hidden_dim: int = 128,
        num_layers: int = 2,
        attention_dim: int = 64,
        gmu_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.blstm_acoustic = _bilstm(input_dim_a, hidden_dim, num_layers, dropout)
        self.blstm_lex = _bilstm(input_dim_l, hidden_dim, num_layers, dropout)
        self.LL_attention_a = ContextAttention(2 * hidden_dim, attention_dim)
        self.LL_attention_l = ContextAttention(2 * hidden_dim, attention_dim)
        self.gmu = GMU(2 * hidden_dim, 2 * hidden_dim, gmu_dim)
        self.fc_mm = nn.Linear(gmu_dim, num_classes)

    @classmethod
    def from_unimodal(cls, acoustic: UnimodalClassifier, lexical: UnimodalClassifier, gmu_dim: int = 128) -> GMUFusion:
        """Copy BiLSTMs *and* attention modules of two pretrained attention-pooling models (GMU, fc random)."""
        for name, model in (("acoustic", acoustic), ("lexical", lexical)):
            if model.pooling != "attention":
                raise ValueError(f"MMMLA is initialised from attention models; {name} uses {model.pooling!r}")
        if acoustic.rnn.hidden_size != lexical.rnn.hidden_size or acoustic.rnn.num_layers != lexical.rnn.num_layers:
            raise ValueError("acoustic and lexical encoders must share hidden size and depth")
        if acoustic.attention.wh.out_features != lexical.attention.wh.out_features:
            raise ValueError("acoustic and lexical attention dimensions differ")
        fused = cls(
            input_dim_a=acoustic.rnn.input_size,
            input_dim_l=lexical.rnn.input_size,
            hidden_dim=acoustic.rnn.hidden_size,
            num_layers=acoustic.rnn.num_layers,
            attention_dim=acoustic.attention.wh.out_features,
            gmu_dim=gmu_dim,
            num_classes=acoustic.fc.out_features,
            dropout=acoustic.rnn.dropout,
        )
        fused.blstm_acoustic.load_state_dict(acoustic.rnn.state_dict())
        fused.blstm_lex.load_state_dict(lexical.rnn.state_dict())
        fused.LL_attention_a.load_state_dict(acoustic.attention.state_dict())
        fused.LL_attention_l.load_state_dict(lexical.attention.state_dict())
        return fused

    def forward(
        self, x_a: torch.Tensor, len_a: torch.Tensor, x_l: torch.Tensor, len_l: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out_a, _ = run_bilstm(self.blstm_acoustic, x_a, len_a)
        out_l, _ = run_bilstm(self.blstm_lex, x_l, len_l)
        u_a, alpha_a = self.LL_attention_a(out_a, lengths_to_mask(len_a.to(out_a.device), out_a.size(1)))
        u_l, alpha_l = self.LL_attention_l(out_l, lengths_to_mask(len_l.to(out_l.device), out_l.size(1)))
        h, z = self.gmu(u_a, u_l)
        return self.fc_mm(h), alpha_a, alpha_l, z


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
