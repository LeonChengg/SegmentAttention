"""
SegmentAttentionModel: the full forward-pass backbone.

This module wires together:
    FrozenBackbone  →  SlotExtractor  →  SegmentTransformer

It is deliberately task-agnostic: task-specific heads (e.g. ordering) live in
segment_attention/tasks/ and receive the output of this module.

Shape conventions
-----------------
B  = batch size (documents)
N  = number of paragraphs per document
K  = number of slots per paragraph  (config.num_slots)
T  = max tokens per paragraph chunk  (config.max_chunk_tokens)
D  = backbone hidden size  (e.g. 2048 for LLaMA-3-1B)
d  = segment transformer hidden size  (config.seg_hidden_dim)
"""

import torch
import torch.nn as nn

from .backbone import FrozenBackbone
from .config import ModelConfig
from .segment_transformer import SegmentTransformer
from .slot_extractor import SlotExtractor


class SegmentAttentionModel(nn.Module):
    """
    Paragraph-level attention model built on top of a frozen LLM backbone.

    Args:
        config: ModelConfig containing all hyperparameters
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # ── 1. Frozen backbone ───────────────────────────────────────────────
        self.backbone = FrozenBackbone(
            model_name=config.backbone_model,
            layer_idx=config.backbone_layer,
        )
        backbone_dim: int = self.backbone.hidden_size  # e.g. 2048

        # ── 2. Slot extractor ────────────────────────────────────────────────
        # Extracts K slot vectors per paragraph from its T token hidden states.
        self.slot_extractor = SlotExtractor(
            input_dim=backbone_dim,
            slot_dim=config.seg_hidden_dim,
            num_slots=config.num_slots,
            num_heads=config.slot_attn_heads,
            dropout=config.seg_dropout,
        )

        # ── 3. Segment-level transformer ─────────────────────────────────────
        # Refines the flat [N*K] slot sequence with RoPE-equipped self-attention.
        self.segment_transformer = SegmentTransformer(
            hidden_dim=config.seg_hidden_dim,
            num_heads=config.seg_num_heads,
            num_layers=config.seg_num_layers,
            ffn_dim=config.seg_ffn_dim,
            dropout=config.seg_dropout,
            max_paragraphs=config.seg_max_paragraphs,
            num_slots=config.num_slots,
            rope_theta=config.rope_theta,
            rope_style=config.rope_style,
            rope_scaling=config.rope_scaling,
        )

    # ── Subcomponent helpers ─────────────────────────────────────────────────

    def encode_paragraphs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Run backbone + slot extractor on a flat batch of paragraphs.

        Args:
            input_ids:      [B*N, T]  tokenised paragraphs
            attention_mask: [B*N, T]  1 = real token, 0 = padding

        Returns:
            slots: [B*N, K, d]
        """
        # Backbone (frozen): [B*N, T, D]
        hidden_states = self.backbone(input_ids, attention_mask)

        # Cast to slot extractor dtype (backbone may output bfloat16 while
        # the trainable layers are float32).
        hidden_states = hidden_states.to(
            dtype=next(self.slot_extractor.parameters()).dtype
        )

        # Convert HF attention mask (1/0) to key_padding_mask (True = padding).
        key_padding_mask = attention_mask == 0  # [B*N, T]

        # Slot extraction: [B*N, K, d]
        slots = self.slot_extractor(hidden_states, key_padding_mask)
        return slots

    def get_paragraph_representations(
        self,
        segment_output: torch.Tensor,
        num_paragraphs: int,
    ) -> torch.Tensor:
        """
        Pool K slots per paragraph → one vector per paragraph.

        Simple mean-pool over the slot dimension. Ablation: replace with
        learned weighted sum or take only the first slot.

        Args:
            segment_output: [B, N*K, d]
            num_paragraphs: N

        Returns:
            para_repr: [B, N, d]
        """
        B = segment_output.shape[0]
        K = self.config.num_slots
        # [B, N*K, d] → [B, N, K, d] → mean over K → [B, N, d]
        x = segment_output.reshape(B, num_paragraphs, K, -1)
        return x.mean(dim=2)

    # ── Full forward pass ────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_paragraphs: int,
    ) -> torch.Tensor:
        """
        End-to-end forward pass.

        Args:
            input_ids:      [B*N, T]  — all paragraphs stacked in the batch dim
            attention_mask: [B*N, T]
            num_paragraphs: N  — paragraphs per document (must divide B*N evenly)

        Returns:
            segment_output: [B, N*K, d]  — refined slot sequence
        """
        BN = input_ids.shape[0]
        B = BN // num_paragraphs
        K = self.config.num_slots

        # Encode every paragraph independently: [B*N, K, d]
        slots = self.encode_paragraphs(input_ids, attention_mask)

        # Reshape: [B*N, K, d] → [B, N, K, d] → [B, N*K, d]
        slots = slots.reshape(B, num_paragraphs, K, -1)
        slots = slots.reshape(B, num_paragraphs * K, -1)

        # Segment transformer: [B, N*K, d]
        output = self.segment_transformer(slots, num_paragraphs)
        return output

    # ── Utility ──────────────────────────────────────────────────────────────

    def parameter_summary(self) -> None:
        """Print trainable vs total parameter counts per sub-module."""
        modules = {
            "backbone":             self.backbone,
            "slot_extractor":       self.slot_extractor,
            "segment_transformer":  self.segment_transformer,
        }
        for name, mod in modules.items():
            total = sum(p.numel() for p in mod.parameters())
            trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            print(f"  {name:<22} trainable {trainable:>12,} / total {total:>12,}")
        total_all = sum(p.numel() for p in self.parameters())
        train_all = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  {'TOTAL':<22} trainable {train_all:>12,} / total {total_all:>12,}")
