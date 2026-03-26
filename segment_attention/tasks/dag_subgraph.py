"""
DAG-based subgraph selection and multi-task training model.

This module adds a differentiable node-selection layer on top of
ChunkDependencyAttention.  Paragraph nodes are selected with a binary
Gumbel-Softmax relaxation and regularised by:

1) Budget penalty (squared hinge):
       L_budget = max(0, Σ_i x_i L_i - B)^2
2) Structural coherence bonus:
       λ * Σ_(i,j in E) x_i x_j c_ij(q)

where c_ij(q) is derived from relation logits (entail + prerequisite
probability) and query-conditioned node relevance.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..chunk_dependency_attention import ChunkDependencyAttention
from ..config import ModelConfig
from ..model import SegmentAttentionModel
from .chunk_relation import ChunkRelationHead, directed_pairs
from .qa_supervision import QASupervisionHead


class DAGSubgraphSelector(nn.Module):
    """
    Differentiable DAG subgraph selector with Gumbel-Softmax node gates.

    Args:
        hidden_dim: paragraph representation width d
        budget_ratio: fraction of total paragraph length budget to keep
        edge_lambda: weight for the structural coherence bonus
    """

    def __init__(
        self,
        hidden_dim: int,
        budget_ratio: float = 0.5,
        edge_lambda: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.budget_ratio = budget_ratio
        self.edge_lambda = edge_lambda

        self.node_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def compute_node_relevance(
        self,
        para_repr: torch.Tensor,
        query_repr: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute query-conditioned paragraph relevance.

        r_i(q) = <proj(z_i), q> / sqrt(d)

        Args:
            para_repr:  [B, N, d]
            query_repr: [B, d]

        Returns:
            relevance_scores: [B, N]
        """
        d = para_repr.shape[-1]
        projected = self.node_proj(para_repr)  # [B, N, d]
        scores = torch.bmm(projected, query_repr.unsqueeze(-1)).squeeze(-1)  # [B, N]
        return scores / math.sqrt(d)

    def build_edge_coherence(
        self,
        relation_logits: torch.Tensor,
        pairs: List[Tuple[int, int]],
        num_paragraphs: int,
        relevance_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Build query-conditioned edge coherence matrix.

        Base edge coherence uses relation confidence:
            P(entail) + P(prerequisite)

        Optionally modulate with query relevance gates.

        Args:
            relation_logits:   [B, P, 3]
            pairs:             list[(i, j)] in directed_pairs order
            num_paragraphs:    N
            relevance_scores:  [B, N] (optional)

        Returns:
            coherence: [B, N, N]
        """
        B = relation_logits.shape[0]
        probs = torch.softmax(relation_logits, dim=-1)  # [B, P, 3]
        dep_prob = probs[..., 1] + probs[..., 2]        # [B, P]

        coherence = relation_logits.new_zeros(B, num_paragraphs, num_paragraphs)
        for k, (i, j) in enumerate(pairs):
            coherence[:, i, j] = dep_prob[:, k]

        if relevance_scores is not None:
            # Query gate: high when both endpoints are query-relevant.
            gate = torch.sigmoid(
                0.5 * (relevance_scores.unsqueeze(1) + relevance_scores.unsqueeze(2))
            )  # [B, N, N]
            coherence = coherence * gate

        return coherence

    def forward(
        self,
        para_repr: torch.Tensor,
        query_repr: torch.Tensor,
        relation_logits: torch.Tensor,
        pairs: List[Tuple[int, int]],
        paragraph_lengths: Optional[torch.Tensor] = None,
        tau: float = 1.0,
        hard: bool = False,
        budget_ratio: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Select a soft/hard paragraph subgraph.

        Args:
            para_repr:          [B, N, d]
            query_repr:         [B, d]
            relation_logits:    [B, P, 3]
            pairs:              list[(i, j)] in directed_pairs(N) order
            paragraph_lengths:  [B, N] length weights L_i (defaults to ones)
            tau:                Gumbel-Softmax temperature
            hard:               hard=True uses straight-through one-hot gates
            budget_ratio:       override default keep ratio

        Returns:
            dict with:
                'selected_mask'    [B, N]
                'pruned_repr'      [B, N, d]
                'relevance_scores' [B, N]
                'edge_coherence'   [B, N, N]
                'budget_loss'      scalar
                'coherence_bonus'  scalar
        """
        B, N, _ = para_repr.shape
        keep_ratio = self.budget_ratio if budget_ratio is None else budget_ratio

        if paragraph_lengths is None:
            paragraph_lengths = para_repr.new_ones(B, N)  # [B, N]

        # ── Node relevance r_i(q) ───────────────────────────────────────────
        relevance_scores = self.compute_node_relevance(para_repr, query_repr)  # [B, N]

        # Binary gate logits [keep, drop] per node, then Gumbel-Softmax.
        keep_logits = relevance_scores
        drop_logits = keep_logits.new_zeros(keep_logits.shape)
        gate_logits = torch.stack([keep_logits, drop_logits], dim=-1)  # [B, N, 2]
        gates = F.gumbel_softmax(gate_logits, tau=tau, hard=hard, dim=-1)  # [B, N, 2]
        selected_mask = gates[..., 0]  # [B, N]

        # ── Budget penalty ───────────────────────────────────────────────────
        # L_budget = max(0, Σ x_i L_i - B)^2
        total_length = paragraph_lengths.sum(dim=-1)             # [B]
        budget_limit = keep_ratio * total_length                 # [B]
        used_length = (selected_mask * paragraph_lengths).sum(dim=-1)  # [B]
        budget_loss = torch.relu(used_length - budget_limit).pow(2).mean()

        # ── Structural coherence bonus ───────────────────────────────────────
        edge_coherence = self.build_edge_coherence(
            relation_logits=relation_logits,
            pairs=pairs,
            num_paragraphs=N,
            relevance_scores=relevance_scores,
        )  # [B, N, N]
        pair_select = selected_mask.unsqueeze(2) * selected_mask.unsqueeze(1)  # [B, N, N]
        coherence_bonus = self.edge_lambda * (pair_select * edge_coherence).sum(dim=(1, 2)).mean()

        # Apply mask to paragraph representations.
        pruned_repr = para_repr * selected_mask.unsqueeze(-1)  # [B, N, d]

        return {
            "selected_mask": selected_mask,
            "pruned_repr": pruned_repr,
            "relevance_scores": relevance_scores,
            "edge_coherence": edge_coherence,
            "budget_loss": budget_loss,
            "coherence_bonus": coherence_bonus,
        }


class NLITransferHead(nn.Module):
    """Simple document-hypothesis classifier for transfer NLI."""

    def __init__(self, hidden_dim: int, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        doc_repr: torch.Tensor,
        hyp_repr: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            doc_repr: [B, d]
            hyp_repr: [B, d]
            labels:   [B] long (optional)
        """
        feat = torch.cat([doc_repr, hyp_repr, doc_repr - hyp_repr], dim=-1)  # [B, 3d]
        logits = self.classifier(feat)  # [B, C]
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits, labels)
        return out


class SummarizationProxyHead(nn.Module):
    """
    Lightweight summarization proxy head.

    Predicts chunk salience scores against a summary/query vector and supports
    BCE supervision with binary summary_targets [B, N].
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        chunk_repr: torch.Tensor,
        query_repr: torch.Tensor,
        summary_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            chunk_repr:      [B, N, d]
            query_repr:      [B, d]
            summary_targets: [B, N] binary (optional)
        """
        d = chunk_repr.shape[-1]
        scores = torch.bmm(self.proj(chunk_repr), query_repr.unsqueeze(-1)).squeeze(-1)
        scores = scores / math.sqrt(d)  # [B, N]
        out: Dict[str, torch.Tensor] = {"salience_scores": scores}
        if summary_targets is not None:
            out["loss"] = F.binary_cross_entropy_with_logits(scores, summary_targets.float())
        return out


class DAGTrainingModel(nn.Module):
    """
    Full DAG-based training model for QA / NLI / summarization transfer.

    Pipeline:
        SegmentAttentionModel
          → paragraph mean-pool [B, N, d]
          → ChunkDependencyAttention
          → ChunkRelationHead
          → DAGSubgraphSelector
          → task-specific head

    Total loss:
        L = L_task + α·L_budget + β·L_evidence + γ·L_relation - coherence_bonus
    """

    def __init__(
        self,
        config: ModelConfig,
        base_model: Optional[SegmentAttentionModel] = None,
        head_dropout: float = 0.1,
    ):
        super().__init__()
        self.config = config
        self.base_model = base_model if base_model is not None else SegmentAttentionModel(config)

        d = config.seg_hidden_dim
        self.chunk_dep_attn = ChunkDependencyAttention(
            hidden_dim=d,
            num_heads=config.cda_num_heads,
            num_layers=config.cda_num_layers,
            ffn_dim=config.cda_ffn_dim,
            dropout=config.cda_dropout,
        )
        self.relation_head = ChunkRelationHead(
            hidden_dim=d,
            num_classes=config.num_relation_classes,
            dropout=head_dropout,
        )
        self.selector = DAGSubgraphSelector(
            hidden_dim=d,
            budget_ratio=config.dag_budget_ratio,
            edge_lambda=config.dag_lambda,
        )

        self.qa_head = QASupervisionHead(hidden_dim=d, dropout=head_dropout)
        self.nli_head = NLITransferHead(hidden_dim=d, num_classes=3, dropout=head_dropout)
        self.summary_head = SummarizationProxyHead(hidden_dim=d)

    def _encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode text rows via shared backbone+slot pipeline.

        Args:
            input_ids:      [M, T]
            attention_mask: [M, T]

        Returns:
            repr: [M, d]
        """
        seg_out = self.base_model(input_ids, attention_mask, num_paragraphs=1)  # [M, K, d]
        repr_ = self.base_model.get_paragraph_representations(seg_out, num_paragraphs=1)  # [M, 1, d]
        return repr_.squeeze(1)  # [M, d]

    def _paragraph_lengths(
        self,
        attention_mask: torch.Tensor,
        num_paragraphs: int,
    ) -> torch.Tensor:
        """Convert flat [B*N, T] masks to paragraph length weights [B, N]."""
        BN, T = attention_mask.shape
        B = BN // num_paragraphs
        return attention_mask.reshape(B, num_paragraphs, T).sum(dim=-1).float()  # [B, N]

    def _select_random(
        self,
        para_repr: torch.Tensor,
        paragraph_lengths: torch.Tensor,
        budget_ratio: float,
    ) -> torch.Tensor:
        """Random hard pruning baseline to a token budget."""
        B, N, _ = para_repr.shape
        mask = para_repr.new_zeros(B, N)
        for b in range(B):
            total_len = paragraph_lengths[b].sum().item()
            budget = budget_ratio * total_len
            perm = torch.randperm(N, device=para_repr.device)
            used = 0.0
            for idx in perm.tolist():
                li = paragraph_lengths[b, idx].item()
                if used + li <= budget or used == 0.0:
                    mask[b, idx] = 1.0
                    used += li
        return mask

    def _select_topk(
        self,
        para_repr: torch.Tensor,
        query_repr: torch.Tensor,
        paragraph_lengths: torch.Tensor,
        budget_ratio: float,
    ) -> torch.Tensor:
        """Top-k independent pruning baseline (ignores edge coherence)."""
        B, N, _ = para_repr.shape
        scores = self.selector.compute_node_relevance(para_repr, query_repr)  # [B, N]
        mask = para_repr.new_zeros(B, N)
        for b in range(B):
            total_len = paragraph_lengths[b].sum().item()
            budget = budget_ratio * total_len
            order = torch.argsort(scores[b], descending=True)
            used = 0.0
            for idx in order.tolist():
                li = paragraph_lengths[b, idx].item()
                if used + li <= budget or used == 0.0:
                    mask[b, idx] = 1.0
                    used += li
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_paragraphs: int,
        # Query / task inputs
        question_ids: Optional[torch.Tensor] = None,
        question_mask: Optional[torch.Tensor] = None,
        option_ids: Optional[torch.Tensor] = None,
        option_mask: Optional[torch.Tensor] = None,
        hypothesis_ids: Optional[torch.Tensor] = None,
        hypothesis_mask: Optional[torch.Tensor] = None,
        summary_ids: Optional[torch.Tensor] = None,
        summary_mask: Optional[torch.Tensor] = None,
        # Labels
        answer: Optional[torch.Tensor] = None,
        evidence_mask: Optional[torch.Tensor] = None,
        relation_labels: Optional[torch.Tensor] = None,
        nli_labels: Optional[torch.Tensor] = None,
        summary_targets: Optional[torch.Tensor] = None,
        # Selection / loss controls
        tau: float = 1.0,
        hard_selection: Optional[bool] = None,
        task_mode: Optional[str] = None,
        selection_strategy: str = "dag",  # dag|full|random|topk
        evidence_weight: float = 1.0,
        relation_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Multi-task forward pass.

        Args:
            input_ids:      [B*N, T]
            attention_mask: [B*N, T]
            num_paragraphs: N

        Returns:
            dict including logits, masks, and loss components.
        """
        mode = (task_mode or self.config.dag_task_mode).lower()

        # ── Shared backbone / dependency encoder ─────────────────────────────
        segment_output = self.base_model(input_ids, attention_mask, num_paragraphs)   # [B, N*K, d]
        para_repr = self.base_model.get_paragraph_representations(segment_output, num_paragraphs)  # [B, N, d]
        refined, attn_weights = self.chunk_dep_attn(para_repr)  # [B, N, d], [B, H, N, N]
        relation_logits, pairs = self.relation_head(refined)    # [B, P, 3]

        zero = refined.new_zeros(1).squeeze()
        relation_loss = zero
        if relation_labels is not None:
            B, P, C = relation_logits.shape
            relation_loss = F.cross_entropy(
                relation_logits.reshape(B * P, C),
                relation_labels.reshape(B * P),
            )

        # ── Query representation for selector ────────────────────────────────
        if mode == "qa":
            if question_ids is None or question_mask is None:
                raise ValueError("task_mode='qa' requires question_ids/question_mask")
            query_repr = self._encode_text(question_ids, question_mask)  # [B, d]
        elif mode == "nli":
            if hypothesis_ids is None or hypothesis_mask is None:
                raise ValueError("task_mode='nli' requires hypothesis_ids/hypothesis_mask")
            query_repr = self._encode_text(hypothesis_ids, hypothesis_mask)  # [B, d]
        elif mode == "summarization":
            if summary_ids is not None and summary_mask is not None:
                query_repr = self._encode_text(summary_ids, summary_mask)  # [B, d]
            elif question_ids is not None and question_mask is not None:
                query_repr = self._encode_text(question_ids, question_mask)  # [B, d]
            else:
                raise ValueError(
                    "task_mode='summarization' requires summary_ids/summary_mask or question_ids/question_mask"
                )
        else:
            raise ValueError(f"Unsupported task mode: {mode}")

        paragraph_lengths = self._paragraph_lengths(attention_mask, num_paragraphs)  # [B, N]
        hard = (not self.training) if hard_selection is None else hard_selection

        budget_loss = zero
        coherence_bonus = zero
        selector_scores = self.selector.compute_node_relevance(refined, query_repr)

        if selection_strategy == "full":
            selected_mask = refined.new_ones(refined.shape[0], refined.shape[1])
            pruned_repr = refined
        elif selection_strategy == "random":
            selected_mask = self._select_random(
                para_repr=refined,
                paragraph_lengths=paragraph_lengths,
                budget_ratio=self.config.dag_budget_ratio,
            )
            pruned_repr = refined * selected_mask.unsqueeze(-1)
        elif selection_strategy == "topk":
            selected_mask = self._select_topk(
                para_repr=refined,
                query_repr=query_repr,
                paragraph_lengths=paragraph_lengths,
                budget_ratio=self.config.dag_budget_ratio,
            )
            pruned_repr = refined * selected_mask.unsqueeze(-1)
        else:
            sel = self.selector(
                para_repr=refined,
                query_repr=query_repr,
                relation_logits=relation_logits,
                pairs=pairs,
                paragraph_lengths=paragraph_lengths,
                tau=tau,
                hard=hard,
            )
            selected_mask = sel["selected_mask"]
            pruned_repr = sel["pruned_repr"]
            budget_loss = sel["budget_loss"]
            coherence_bonus = sel["coherence_bonus"]

        # ── Task heads ────────────────────────────────────────────────────────
        task_loss = zero
        evidence_loss = zero

        out: Dict[str, torch.Tensor] = {
            "attn_weights": attn_weights,
            "relation_logits": relation_logits,
            "pairs": pairs,
            "selected_mask": selected_mask,
            "pruned_repr": pruned_repr,
            "selector_scores": selector_scores,
        }

        if mode == "qa":
            if option_ids is None or option_mask is None:
                raise ValueError("task_mode='qa' requires option_ids/option_mask")
            batch_size = pruned_repr.shape[0]
            opt_ids_flat = option_ids.reshape(batch_size * 4, option_ids.shape[-1])        # [B*4, T_opt]
            opt_mask_flat = option_mask.reshape(batch_size * 4, option_mask.shape[-1])      # [B*4, T_opt]
            opt_repr = self._encode_text(opt_ids_flat, opt_mask_flat).reshape(batch_size, 4, -1)  # [B, 4, d]

            qa_out = self.qa_head(
                chunk_repr=pruned_repr,
                q_repr=query_repr,
                opt_repr=opt_repr,
                evidence_mask=None,
                answer=answer,
                evidence_weight=0.0,
                answer_weight=1.0,
            )
            out["relevance_scores"] = qa_out["relevance_scores"]  # [B, N]
            out["answer_logits"] = qa_out["answer_logits"]        # [B, 4]

            if answer is not None:
                task_loss = F.cross_entropy(qa_out["answer_logits"], answer)
            if evidence_mask is not None:
                evidence_loss = F.binary_cross_entropy_with_logits(
                    qa_out["relevance_scores"], evidence_mask.float()
                )

        elif mode == "nli":
            doc_repr = pruned_repr.sum(dim=1)
            denom = selected_mask.sum(dim=1, keepdim=True).clamp_min(1e-6)
            doc_repr = doc_repr / denom  # [B, d]
            nli_out = self.nli_head(doc_repr=doc_repr, hyp_repr=query_repr, labels=nli_labels)
            out["nli_logits"] = nli_out["logits"]
            task_loss = nli_out.get("loss", zero)

        elif mode == "summarization":
            sum_out = self.summary_head(
                chunk_repr=pruned_repr,
                query_repr=query_repr,
                summary_targets=summary_targets,
            )
            out["salience_scores"] = sum_out["salience_scores"]
            task_loss = sum_out.get("loss", zero)

        # L = L_task + α·L_budget + β·L_evidence + γ·L_relation - coherence_bonus
        total_loss = (
            task_loss
            + self.config.dag_budget_weight * budget_loss
            + evidence_weight * evidence_loss
            + relation_weight * relation_loss
            - coherence_bonus
        )

        out.update({
            "loss": total_loss,
            "loss_task": task_loss,
            "loss_budget": budget_loss,
            "loss_evidence": evidence_loss,
            "loss_relation": relation_loss,
            "coherence_bonus": coherence_bonus,
        })
        return out
