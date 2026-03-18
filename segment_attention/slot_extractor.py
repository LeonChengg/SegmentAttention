"""
SlotExtractor: compress paragraph token hidden states into K slot vectors.

Inspired by Perceiver IO: K learnable query vectors cross-attend to the T
token hidden states, producing K fixed-size slot representations per chunk.

This avoids the "one vector per paragraph" bottleneck while still giving a
compact, fixed-length paragraph summary (K vectors instead of T tokens).

Design note: we use a single cross-attention layer + FFN. Adding more layers
or stacking iterations (Slot Attention style) is an easy ablation.
"""

import torch
import torch.nn as nn
from typing import Optional


class SlotExtractor(nn.Module):
    """
    Extract K slot vectors from token-level hidden states via cross-attention.

    Architecture::

        slot_queries  [K, slot_dim]  (learnable)
             │ cross-attn (slots query, tokens are key/value)
             ▼
        slots  [B, K, slot_dim]
             │ residual FFN
             ▼
        slots  [B, K, slot_dim]

    Args:
        input_dim:  dimension of backbone hidden states (e.g. 2048 for LLaMA-3-1B)
        slot_dim:   output dimension of each slot vector
        num_slots:  K — number of slots per paragraph
        num_heads:  attention heads for the cross-attention
        dropout:    dropout rate
    """

    def __init__(
        self,
        input_dim: int,
        slot_dim: int,
        num_slots: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim

        # Learnable query vectors: one per slot.  Shape: [K, slot_dim]
        self.slot_queries = nn.Parameter(
            torch.randn(num_slots, slot_dim) * (slot_dim ** -0.5)
        )

        # Project backbone hidden states to slot_dim if sizes differ.
        self.input_proj = (
            nn.Linear(input_dim, slot_dim, bias=False)
            if input_dim != slot_dim
            else nn.Identity()
        )

        # Layer norms applied before attention (pre-norm style).
        self.norm_queries = nn.LayerNorm(slot_dim)
        self.norm_tokens = nn.LayerNorm(slot_dim)

        # Cross-attention: slots (queries) attend to tokens (keys/values).
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=slot_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,  # expects [B, S, D]
        )

        # Small FFN after cross-attention.
        self.norm_ffn = nn.LayerNorm(slot_dim)
        self.ffn = nn.Sequential(
            nn.Linear(slot_dim, slot_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(slot_dim * 2, slot_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states:    [B, T, input_dim]  token hidden states from backbone
            key_padding_mask: [B, T] bool, True = padding position to ignore

        Returns:
            slots: [B, K, slot_dim]
        """
        B = hidden_states.shape[0]
        # B, T, input_dim

        # Project and normalise token representations.
        tokens = self.norm_tokens(self.input_proj(hidden_states))  # [B, T, slot_dim]

        # Expand slot queries for the batch dimension.
        queries = self.slot_queries.unsqueeze(0).expand(B, -1, -1)  # [B, K, slot_dim]
        queries = self.norm_queries(queries)

        # Cross-attention: slots attend to tokens.
        # attn_output: [B, K, slot_dim]
        slots, _ = self.cross_attn(
            query=queries,
            key=tokens,
            value=tokens,
            key_padding_mask=key_padding_mask,  # True = ignore
        )

        # Residual + FFN (pre-norm).
        slots = slots + self.ffn(self.norm_ffn(slots))  # [B, K, slot_dim]

        return slots
