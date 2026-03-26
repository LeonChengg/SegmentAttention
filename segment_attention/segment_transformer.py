"""
Segment-level Transformer with paragraph-position RoPE.

This transformer operates over a sequence of N*K slot vectors (N paragraphs,
K slots each).  The key design choice is how RoPE positions are assigned:

    All K slots belonging to paragraph i share position i.

Rationale: slot order within a paragraph is arbitrary (the slot extractor
produces an unordered set); giving them the same position avoids introducing
false intra-paragraph order while still encoding inter-paragraph order.

Ablation: to give every slot a unique position, replace the position tensor
    [0,0,…,1,1,…,…,N-1,N-1,…]  (K times each)
with
    [0,1,2,…,N*K-1]
in SegmentTransformer.get_freqs_for_sequence().
"""

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RotaryEmbedding, RoPEOutput, apply_rotary_emb


# ── Single attention layer ───────────────────────────────────────────────────

class SegmentAttention(nn.Module):
    """
    Multi-head self-attention with RoPE applied to Q and K only.

    Args:
        hidden_dim: model width (must be divisible by num_heads)
        num_heads:  number of attention heads
        dropout:    attention weight dropout
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_out: RoPEOutput,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(x).reshape(B, S, H, Dh).transpose(1, 2)
        k = self.k_proj(x).reshape(B, S, H, Dh).transpose(1, 2)
        v = self.v_proj(x).reshape(B, S, H, Dh).transpose(1, 2)

        q, k = apply_rotary_emb(q, k, rope_out)

        scale = math.sqrt(Dh)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale

        if attn_mask is not None:
            scores = scores + attn_mask

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)

        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).reshape(B, S, D)
        out = self.out_proj(out)
        return out


# ── Single transformer block ─────────────────────────────────────────────────

class SegmentTransformerLayer(nn.Module):
    """
    Pre-norm transformer block: LayerNorm → Attention → residual →
                                LayerNorm → FFN → residual.

    Args:
        hidden_dim: model width
        num_heads:  attention heads
        ffn_dim:    FFN intermediate width
        dropout:    dropout rate applied inside FFN and attention
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = SegmentAttention(hidden_dim, num_heads, dropout)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        rope_out: RoPEOutput,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope_out, attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


# ── Full segment transformer ─────────────────────────────────────────────────

class SegmentTransformer(nn.Module):
    """
    Stack of SegmentTransformerLayers operating over paragraph slot sequences.

    The model takes a flat sequence of N*K slot vectors and runs self-attention
    with RoPE positions determined by which paragraph each slot belongs to.

    Args:
        hidden_dim:     model width
        num_heads:      attention heads
        num_layers:     number of transformer layers
        ffn_dim:        FFN intermediate width
        dropout:        dropout rate
        max_paragraphs: maximum N for RoPE buffer pre-allocation
        num_slots:      K — used to tile paragraph positions across slot dim
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        dropout: float = 0.1,
        max_paragraphs: int = 256,
        num_slots: int = 4,
        rope_theta: float = 10000.0,
        rope_style: str = "interleave",
        rope_scaling: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.head_dim = hidden_dim // num_heads

        self.layers = nn.ModuleList([
            SegmentTransformerLayer(hidden_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)

        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=max_paragraphs,
            base=rope_theta,
            style=rope_style,
            rope_scaling=rope_scaling,
        )

    def _get_rope_for_sequence(self, num_paragraphs: int) -> RoPEOutput:
        """
        Build RoPE embeddings for N paragraphs × K slots, where all K slots
        of paragraph i share position i.

        Returns:
            style="interleave": complex [N*K, head_dim//2]
            style="half":       (cos, sin) each [N*K, head_dim]
        """
        K = self.num_slots

        # Paragraph positions: [0,0,..,1,1,..,…,N-1,N-1,..] with K repeats each
        para_idx = torch.arange(num_paragraphs, device=self.rope.inv_freq.device)
        positions = para_idx.unsqueeze(1).expand(-1, K).reshape(-1)  # [N*K]

        return self.rope(positions)

    def forward(self, x: torch.Tensor, num_paragraphs: int) -> torch.Tensor:
        rope_out = self._get_rope_for_sequence(num_paragraphs)

        for layer in self.layers:
            x = layer(x, rope_out)

        return self.norm(x)
