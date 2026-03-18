"""
ChunkDependencyAttention: causal multi-head attention over paragraph representations.

Architecture
------------
This module sits on top of SegmentAttentionModel.get_paragraph_representations(),
taking [B, N, d] paragraph vectors and refining them with causal self-attention.

Key design choice — causal mask
--------------------------------
The lower-triangular mask ensures that position i can only attend to positions j ≤ i.
This gives attention weights a clear directional meaning:

    attn_weights[b, h, i, j]  for j < i
        = "how strongly does chunk i depend on (attend to) chunk j"

These weights are exposed to the caller and used by ChunkRelationHead both as
features for classification and optionally as targets for the MI proxy loss.

No RoPE is used here intentionally: the segment transformer upstream has already
injected paragraph-level positional information, and the CDA operates over a
short sequence (N ≤ 256) where absolute position information is already present
in the representations.

Shape contract
--------------
Input:  para_repr   [B, N, d]
Output: refined     [B, N, d]
        attn_weights [B, H, N, N]  (last layer; lower-triangular after softmax)
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Causal multi-head attention ───────────────────────────────────────────────

class CDAAttention(nn.Module):
    """
    Causal multi-head self-attention that also returns attention weight matrices.

    Unlike SegmentAttention (which discards weights), this module exposes
    attn_weights [B, H, N, N] so the caller can supervise them directly.

    No RoPE — paragraph order has already been encoded upstream.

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, N, d]

        Returns:
            out:          [B, N, d]
            attn_weights: [B, H, N, N]  lower-triangular (causal)
        """
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(x).reshape(B, N, H, Dh).transpose(1, 2)  # [B, H, N, Dh]
        k = self.k_proj(x).reshape(B, N, H, Dh).transpose(1, 2)  # [B, H, N, Dh]
        v = self.v_proj(x).reshape(B, N, H, Dh).transpose(1, 2)  # [B, H, N, Dh]

        # Scaled dot-product scores: [B, H, N, N]
        scale = math.sqrt(Dh)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale  # [B, H, N, N]

        # Causal mask: future positions get -inf so they become 0 after softmax.
        # triu with diagonal=1 sets the strict upper triangle to True.
        causal_mask = torch.triu(
            torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)  # [B, H, N, N]  lower-triangular
        attn_weights = self.attn_drop(attn_weights)

        out = torch.matmul(attn_weights, v)              # [B, H, N, Dh]
        out = out.transpose(1, 2).reshape(B, N, D)       # [B, N, D]
        out = self.out_proj(out)
        return out, attn_weights


# ── Single transformer block ──────────────────────────────────────────────────

class CDALayer(nn.Module):
    """
    Pre-norm transformer block using CDAAttention.

    Pre-norm design: LayerNorm → Attention → residual → LayerNorm → FFN → residual

    Returns both the updated representation and the attention weights from this layer.

    Args:
        hidden_dim: model width
        num_heads:  attention heads
        ffn_dim:    FFN intermediate width
        dropout:    dropout rate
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
        self.attn = CDAAttention(hidden_dim, num_heads, dropout)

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, N, d]

        Returns:
            x:            [B, N, d]
            attn_weights: [B, H, N, N]
        """
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


# ── Full CDA stack ────────────────────────────────────────────────────────────

class ChunkDependencyAttention(nn.Module):
    """
    Stack of CDA layers for modeling directed dependencies between chunks.

    Takes paragraph-level representations and produces:
      1. Refined representations with dependency context baked in.
      2. Attention weight matrix from the *last* layer — the most refined
         signal of which earlier chunks each chunk depends on.

    The causal design (chunk i only attends to j ≤ i) means:
        attn_weights[b, h, i, j]  for j < i
            encodes directed dependency strength from chunk i toward chunk j.

    Args:
        hidden_dim:  paragraph representation width (seg_hidden_dim from config)
        num_heads:   attention heads (config.cda_num_heads)
        num_layers:  number of CDA transformer layers (config.cda_num_layers)
        ffn_dim:     FFN intermediate width (config.cda_ffn_dim)
        dropout:     dropout rate (config.cda_dropout)
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            CDALayer(hidden_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        para_repr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            para_repr: [B, N, d]  paragraph representations from SegmentAttentionModel

        Returns:
            refined:      [B, N, d]  dependency-context-enriched representations
            attn_weights: [B, H, N, N]  causal attention weights from last layer
        """
        x = para_repr
        attn_weights = None
        for layer in self.layers:
            x, attn_weights = layer(x)
        x = self.norm(x)
        return x, attn_weights  # attn_weights from last layer
