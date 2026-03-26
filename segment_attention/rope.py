"""
Rotary Position Embeddings (RoPE) for the segment-level Transformer.

This implementation is intentionally self-contained and does NOT touch the
backbone's internal RoPE. It is only applied inside SegmentAttention on Q/K,
using paragraph-index positions (not token positions).

Supports:
  - Configurable base frequency (rope_theta)
  - Two rotation styles: "interleave" (complex-pair) and "half" (split-half)
  - Frequency scaling: default, linear, ntk, dynamic_ntk, yarn

Reference: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
           Su et al. 2021 (https://arxiv.org/abs/2104.09864)
"""

import math
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn


_SUPPORTED_SCALING_TYPES = {"default", "linear", "ntk", "dynamic_ntk", "yarn"}
_SUPPORTED_STYLES = {"interleave", "half"}

RoPEOutput = Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]


class RotaryEmbedding(nn.Module):
    """
    Modern RoPE module with configurable base, scaling, and rotation style.

    Args:
        head_dim:     per-head dimension (must be even)
        max_seq_len:  maximum positions to precompute
        base:         base frequency θ (default 10000)
        style:        "interleave" (complex-pair) or "half" (split-half)
        rope_scaling:  optional dict, e.g. {"type": "linear", "factor": 2.0}
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 256,
        base: float = 10000.0,
        style: str = "interleave",
        rope_scaling: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"
        assert style in _SUPPORTED_STYLES, f"style must be one of {_SUPPORTED_STYLES}, got {style!r}"

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.original_base = base
        self.style = style

        rope_scaling = rope_scaling or {}
        self.scaling_type = rope_scaling.get("type", "default")
        self.scaling_factor = float(rope_scaling.get("factor", 1.0))
        self._rope_scaling = rope_scaling

        assert self.scaling_type in _SUPPORTED_SCALING_TYPES, (
            f"scaling type must be one of {_SUPPORTED_SCALING_TYPES}, got {self.scaling_type!r}"
        )

        if self.scaling_type == "yarn":
            self._yarn_attention_factor = float(rope_scaling.get("attention_factor", 0.1))
            self._yarn_beta_fast = float(rope_scaling.get("beta_fast", 32.0))
            self._yarn_beta_slow = float(rope_scaling.get("beta_slow", 1.0))

        self._effective_base: float = self._compute_effective_base()

        inv_freq = self._compute_inv_freq(self._effective_base)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.inv_freq: torch.Tensor

        self._freqs_cis_cache: torch.Tensor
        self._cos_cache: torch.Tensor
        self._sin_cache: torch.Tensor

        self._cached_seq_len: int = 0
        self._build_cache(max_seq_len)

    def _compute_effective_base(self) -> float:
        if self.scaling_type == "ntk":
            return self.original_base * (
                self.scaling_factor ** (self.head_dim / (self.head_dim - 2))
            )
        return self.original_base

    def _compute_inv_freq(self, base: float) -> torch.Tensor:
        return 1.0 / (
            base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )

    def _compute_yarn_inv_freq(self, base: float) -> torch.Tensor:
        """NTK-by-parts: blend low/high frequency bands with different scaling."""
        dim = self.head_dim
        freq_extra = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        freq_inter = 1.0 / (
            (base * self.scaling_factor ** (dim / (dim - 2)))
            ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )

        low = max(math.floor(dim * math.log(1.0 / (2.0 * math.pi * self._yarn_beta_fast))
                             / (2.0 * math.log(base))), 0)
        high = min(math.ceil(dim * math.log(1.0 / (2.0 * math.pi * self._yarn_beta_slow))
                             / (2.0 * math.log(base))), dim // 2 - 1)

        mask = torch.arange(dim // 2, dtype=torch.float32)
        smooth = ((mask - low).float() / (high - low + 1e-8)).clamp(0, 1)

        inv_freq = (1.0 - smooth) * freq_extra + smooth * freq_inter
        return inv_freq

    def _build_cache(self, seq_len: int) -> None:
        if seq_len <= self._cached_seq_len:
            return

        device = self.inv_freq.device
        t = torch.arange(seq_len, dtype=torch.float32, device=device)

        if self.scaling_type == "linear":
            t = t / self.scaling_factor

        inv_freq = self.inv_freq

        if self.scaling_type == "yarn":
            inv_freq = self._compute_yarn_inv_freq(self.original_base).to(device)
            self.inv_freq = inv_freq

        freqs = torch.outer(t, inv_freq)  # [seq_len, head_dim // 2]

        if self.style == "interleave":
            freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
            self.register_buffer("_freqs_cis_cache", freqs_cis, persistent=False)

        cos_cache = torch.cat([freqs.cos(), freqs.cos()], dim=-1)  # [seq_len, head_dim]
        sin_cache = torch.cat([freqs.sin(), freqs.sin()], dim=-1)  # [seq_len, head_dim]
        self.register_buffer("_cos_cache", cos_cache, persistent=False)
        self.register_buffer("_sin_cache", sin_cache, persistent=False)

        self._cached_seq_len = seq_len

    def _dynamic_ntk_rebuild(self, seq_len: int) -> None:
        """Recompute frequencies with dynamic NTK scaling for extended sequences."""
        device = self.inv_freq.device
        factor = (self.scaling_factor * seq_len / self.max_seq_len) - (self.scaling_factor - 1)
        base = self.original_base * (factor ** (self.head_dim / (self.head_dim - 2)))

        inv_freq = self._compute_inv_freq(base).to(device)
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)

        if self.style == "interleave":
            self.register_buffer(
                "_freqs_cis_cache",
                torch.polar(torch.ones_like(freqs), freqs),
                persistent=False,
            )

        self.register_buffer("_cos_cache", torch.cat([freqs.cos(), freqs.cos()], dim=-1), persistent=False)
        self.register_buffer("_sin_cache", torch.cat([freqs.sin(), freqs.sin()], dim=-1), persistent=False)
        self._cached_seq_len = seq_len

    @torch.no_grad()
    def forward(self, positions: torch.Tensor) -> RoPEOutput:
        """
        Look up RoPE embeddings for arbitrary position indices.

        Args:
            positions: [S] integer position indices

        Returns:
            style="interleave": complex tensor [S, head_dim // 2]
            style="half":       tuple (cos, sin) each [S, head_dim]
        """
        if positions.numel() == 0:
            if self.style == "interleave":
                return self._freqs_cis_cache[:0]
            return self._cos_cache[:0], self._sin_cache[:0]

        seq_len = int(positions.max().item()) + 1

        if seq_len > self._cached_seq_len:
            if self.scaling_type == "dynamic_ntk":
                self._dynamic_ntk_rebuild(seq_len)
            else:
                self._build_cache(seq_len)

        if self.style == "interleave":
            return self._freqs_cis_cache[positions]
        return self._cos_cache[positions], self._sin_cache[positions]


# ── Apply functions ──────────────────────────────────────────────────────────

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate by swapping and negating the first half of the last dimension."""
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb_complex(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE via complex multiplication (interleaved dimension pairs).

    Args:
        q:         [B, H, S, D_h]
        k:         [B, H, S, D_h]
        freqs_cis: [S, D_h // 2]  complex64

    Returns:
        (q_rot, k_rot) each [B, H, S, D_h] in original dtype
    """
    q_c = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_c = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))

    freqs = freqs_cis.unsqueeze(0).unsqueeze(0)  # [1, 1, S, D_h//2]

    q_rot = torch.view_as_real(q_c * freqs).reshape_as(q).to(q.dtype)
    k_rot = torch.view_as_real(k_c * freqs).reshape_as(k).to(k.dtype)
    return q_rot, k_rot


def apply_rotary_emb_half(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE via split-half rotation (rotate_half style, used by Qwen2).

    Args:
        q:   [B, H, S, D_h]
        k:   [B, H, S, D_h]
        cos: [S, D_h]
        sin: [S, D_h]

    Returns:
        (q_rot, k_rot) each [B, H, S, D_h] in original dtype
    """
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, S, D_h]
    sin = sin.unsqueeze(0).unsqueeze(0)

    q_f = q.float()
    k_f = k.float()

    q_rot = (q_f * cos + _rotate_half(q_f) * sin).to(q.dtype)
    k_rot = (k_f * cos + _rotate_half(k_f) * sin).to(k.dtype)
    return q_rot, k_rot


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_out: RoPEOutput,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unified RoPE application — dispatches based on rope_out type.

    Args:
        q:        [B, H, S, D_h]
        k:        [B, H, S, D_h]
        rope_out: complex tensor (interleave) or (cos, sin) tuple (half)

    Returns:
        (q_rot, k_rot) each [B, H, S, D_h]
    """
    if isinstance(rope_out, tuple):
        cos, sin = rope_out
        return apply_rotary_emb_half(q, k, cos, sin)
    return apply_rotary_emb_complex(q, k, rope_out)


# ── Legacy API (backward compatibility) ─────────────────────────────────────

def precompute_freqs_cis(
    head_dim: int,
    max_seq_len: int,
    base: float = 10000.0,
) -> torch.Tensor:
    """
    Legacy helper — precompute complex RoPE frequencies.

    Prefer using RotaryEmbedding for new code. This function is kept for
    backward compatibility with code that manages its own position indexing.
    """
    assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, theta)
    return torch.polar(torch.ones_like(freqs), freqs)
