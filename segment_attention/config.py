"""
ModelConfig: central hyperparameter container.

All tuneable knobs live here so experiments can be run by swapping configs
rather than touching model code.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class ModelConfig:
    # ── Backbone ────────────────────────────────────────────────────────────
    backbone_model: str = "/mnt/raid0hdd1/liang/models/Llama-3.2-1B-Instruct"
    # Which hidden layer to extract: -1 = last_hidden_state (after final norm)
    # Set to an integer 0..n_layers to pull an intermediate layer instead.
    backbone_layer: int = -1
    freeze_backbone: bool = True

    # ── Chunking ────────────────────────────────────────────────────────────
    max_chunk_tokens: int = 512

    # ── Slot extraction ─────────────────────────────────────────────────────
    # K: number of slot vectors extracted per paragraph/chunk
    num_slots: int = 4
    slot_attn_heads: int = 4

    # ── Segment-level Transformer ───────────────────────────────────────────
    # Can differ from backbone hidden size; a projection is inserted if needed.
    seg_hidden_dim: int = 512
    seg_num_heads: int = 8
    seg_num_layers: int = 4
    seg_ffn_dim: int = 2048
    seg_dropout: float = 0.1
    # Used for RoPE buffer precomputation; set > max expected paragraphs.
    seg_max_paragraphs: int = 256

    # ── RoPE configuration ───────────────────────────────────────────────────
    # Base frequency for rotary position embeddings.
    rope_theta: float = 10000.0
    # Rotation style: "interleave" (complex-pair, used by LLaMA/DeepSeek V2)
    # or "half" (split-half rotate_half, used by Qwen2/DeepSeek V3 default).
    rope_style: str = "interleave"
    # Optional scaling dict for long-context extrapolation. Supported keys:
    #   {"type": "linear",      "factor": 2.0}
    #   {"type": "ntk",         "factor": 2.0}        — static NTK-aware
    #   {"type": "dynamic_ntk", "factor": 2.0}        — dynamic NTK (recomputes on overflow)
    #   {"type": "yarn",        "factor": 2.0,
    #    "attention_factor": 0.1,
    #    "beta_fast": 32, "beta_slow": 1}              — YaRN (NTK-by-parts + attn scaling)
    # None means no scaling (default).
    rope_scaling: Optional[Dict[str, Any]] = None

    # ── Task ────────────────────────────────────────────────────────────────
    num_paragraphs: int = 8  # N paragraphs per document in training

    # ── Chunk Dependency Attention (CDA) ─────────────────────────────────────
    # Causal multi-head attention module placed on top of paragraph representations
    # to model directed dependencies between chunks.
    cda_num_heads: int = 4
    cda_num_layers: int = 2
    cda_ffn_dim: int = 2048       # FFN width inside CDA; defaults match seg_ffn_dim
    cda_dropout: float = 0.1

    # ── Chunk Relation Head ───────────────────────────────────────────────────
    # 3-class label: 0=independent, 1=entail, 2=prerequisite
    num_relation_classes: int = 3

    # ── Training loss weights ─────────────────────────────────────────────────
    kl_weight: float = 0.0    # weight on KL divergence from soft teacher labels (0=off)
    mi_weight: float = 0.0    # weight on mutual-information proxy loss (0=off)

    # ── DAG subgraph selection ────────────────────────────────────────────────
    dag_budget_ratio: float = 0.5  # fraction of paragraphs to keep
    dag_lambda: float = 0.1  # edge coherence weight
    dag_budget_weight: float = 1.0  # budget penalty weight
    dag_gumbel_tau_start: float = 1.0
    dag_gumbel_tau_end: float = 0.1
    dag_task_mode: str = "qa"  # qa, nli, summarization
