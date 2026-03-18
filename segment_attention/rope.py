"""
Rotary Position Embeddings (RoPE) for the segment-level Transformer.

This implementation is intentionally self-contained and does NOT touch the
backbone's internal RoPE. It is only applied inside SegmentAttention on Q/K,
using paragraph-index positions (not token positions).

Reference: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
           Su et al. 2021 (https://arxiv.org/abs/2104.09864)
"""

import torch
from typing import Tuple


def precompute_freqs_cis(
    head_dim: int,
    max_seq_len: int,
    base: float = 10000.0,
) -> torch.Tensor:
    """
    Precompute RoPE frequency vectors as complex numbers.

    We use the standard formulation:
        theta_i = 1 / (base ^ (2i / head_dim))   for i in [0, head_dim/2)
        freqs_cis[t, i] = exp(j * t * theta_i)

    Args:
        head_dim:    per-head dimension (must be even)
        max_seq_len: maximum number of positions to precompute
        base:        RoPE base frequency (default 10 000)

    Returns:
        freqs_cis: complex64 tensor of shape [max_seq_len, head_dim // 2]
    """
    assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"

    # theta_i for i in [0, head_dim/2): shape [head_dim // 2]
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))

    # t: integer positions [0, max_seq_len): shape [max_seq_len]
    t = torch.arange(max_seq_len, dtype=torch.float32)

    # Outer product → [max_seq_len, head_dim // 2]
    freqs = torch.outer(t, theta)

    # Convert to unit complex numbers e^(j*freq): [max_seq_len, head_dim // 2]
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to query and key tensors.

    Rotation in complex space:
        x_complex[..., i] * freqs_cis[pos, i]
    is equivalent to the 2D rotation matrix applied to pairs
    (x[..., 2i], x[..., 2i+1]).

    Args:
        q:         [B, H, S, D_h]  query tensor
        k:         [B, H, S, D_h]  key tensor
        freqs_cis: [S, D_h // 2]   precomputed complex frequencies
                   S must match the sequence length of q and k.

    Returns:
        q_rot: [B, H, S, D_h]  rotated query (same dtype as input)
        k_rot: [B, H, S, D_h]  rotated key   (same dtype as input)
    """
    # Cast to float32 for the complex arithmetic, then cast back.
    # Reshape last dim: [..., D_h] → [..., D_h//2, 2] → complex [..., D_h//2]
    q_c = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))  # [B, H, S, D_h//2]
    k_c = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))  # [B, H, S, D_h//2]

    # Broadcast freqs_cis: [S, D_h//2] → [1, 1, S, D_h//2]
    freqs = freqs_cis.unsqueeze(0).unsqueeze(0)

    # Element-wise complex multiply (= rotation)
    q_rot = torch.view_as_real(q_c * freqs).reshape_as(q).to(q.dtype)  # [B, H, S, D_h]
    k_rot = torch.view_as_real(k_c * freqs).reshape_as(k).to(k.dtype)  # [B, H, S, D_h]

    return q_rot, k_rot
