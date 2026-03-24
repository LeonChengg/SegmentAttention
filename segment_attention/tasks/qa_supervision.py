"""
QA supervision head for post-training the ChunkDependencyModel on NovelQA.

Architecture
------------
After ChunkDependencyModel produces dependency-refined chunk representations
[B, N, d], the QA head provides two training signals:

1. Evidence retrieval  (always active)
   Compare question repr [B, d] with each chunk repr [B, N, d] via dot-product
   → relevance scores [B, N] → BCE loss against evidence_mask [B, N].

   This directly trains CDA attention weights to focus on chunks that are
   relevant for answering questions — a natural signal for dependency learning.

2. Multiple-choice answer prediction  (always active)
   Compute context vector by attending over chunks with question relevance weights
   → [B, d].  Concatenate with each option representation [B, 4, d].
   → CE loss against correct answer index [B].

Loss
----
    loss_qa = evidence_weight * BCE(relevance_scores, evidence_mask)
            + answer_weight   * CE(answer_logits, correct_answer_idx)

The question and each answer option are encoded through the same frozen
backbone + slot extractor as the novel chunks, so no new parameters are
added to the backbone — only the QA head (relevance projector + answer MLP)
is trainable.

Shape contract
--------------
    chunk_repr       [B, N, d]      — from ChunkDependencyModel.forward()
    q_repr           [B, d]         — question (backbone + slot extractor + mean-pool)
    opt_repr         [B, 4, d]      — each option (backbone + slot extractor + mean-pool)
    relevance_scores [B, N]         — dot(q_proj(chunk), q_repr) / sqrt(d)
    context          [B, d]         — softmax(scores) weighted sum of chunks
    answer_logits    [B, 4]         — dot(context, each opt_repr)
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import SegmentAttentionModel


# ── QA supervision head ───────────────────────────────────────────────────────

class QASupervisionHead(nn.Module):
    """
    Evidence retrieval + multiple-choice answer prediction head.

    The question and option representations are expected to be pre-computed
    by the caller (using the shared backbone + slot extractor).

    Args:
        hidden_dim:  d — chunk/question representation width
        dropout:     dropout for the answer MLP
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Projects chunk repr before relevance scoring (avoids entanglement
        # with the chunk representation used for relation classification)
        self.relevance_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Answer prediction: context + option → scalar score
        # Feature: [context | option | context - option]
        self.answer_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        chunk_repr: torch.Tensor,
        q_repr: torch.Tensor,
        opt_repr: torch.Tensor,
        evidence_mask: Optional[torch.Tensor] = None,
        answer: Optional[torch.Tensor] = None,
        evidence_weight: float = 1.0,
        answer_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            chunk_repr:     [B, N, d]   dependency-refined chunk representations
            q_repr:         [B, d]      question representation
            opt_repr:       [B, 4, d]   option representations (A/B/C/D)
            evidence_mask:  [B, N]      long, 1 = evidence chunk, 0 = non-evidence
            answer:         [B]         long, correct option index in {0,1,2,3}
            evidence_weight: weight for evidence retrieval loss
            answer_weight:   weight for answer prediction loss

        Returns:
            dict with:
                'relevance_scores'  [B, N]   raw relevance logits per chunk
                'answer_logits'     [B, 4]   logits for each answer option
                'context'           [B, d]   retrieved context vector
                'loss'              scalar   (only if evidence_mask or answer given)
        """
        B, N, d = chunk_repr.shape

        # ── Evidence retrieval ────────────────────────────────────────────────
        # Project chunk representations, then score against question vector
        projected = self.relevance_proj(chunk_repr)              # [B, N, d]
        # [B, N, d] × [B, d, 1] → [B, N, 1] → [B, N]
        scale = d ** 0.5
        relevance_scores = torch.bmm(projected, q_repr.unsqueeze(-1)).squeeze(-1) / scale

        # Soft attention over chunks for context retrieval
        attn = torch.softmax(relevance_scores, dim=-1)  # [B, N]
        context = torch.bmm(attn.unsqueeze(1), chunk_repr).squeeze(1)  # [B, d]

        # ── Multiple-choice answer prediction ─────────────────────────────────
        # For each option k: score = MLP([context | opt_k | context - opt_k])
        # opt_repr: [B, 4, d]  → expand context to [B, 4, d]
        ctx_expanded = context.unsqueeze(1).expand_as(opt_repr)   # [B, 4, d]
        feat = torch.cat(
            [ctx_expanded, opt_repr, ctx_expanded - opt_repr], dim=-1
        )  # [B, 4, 3d]
        answer_logits = self.answer_mlp(feat).squeeze(-1)          # [B, 4]

        result: Dict = {
            "relevance_scores": relevance_scores,
            "answer_logits":    answer_logits,
            "context":          context,
        }

        # ── Losses ────────────────────────────────────────────────────────────
        if evidence_mask is not None or answer is not None:
            loss = relevance_scores.new_zeros(1).squeeze()

            if evidence_mask is not None and evidence_weight > 0:
                # BCE over all N chunks: encourage high score for evidence chunks
                ev_loss = F.binary_cross_entropy_with_logits(
                    relevance_scores,
                    evidence_mask.float(),
                    reduction="mean",
                )
                loss = loss + evidence_weight * ev_loss

            if answer is not None and answer_weight > 0:
                ans_loss = F.cross_entropy(answer_logits, answer)
                loss = loss + answer_weight * ans_loss

            result["loss"] = loss

        return result


# ── Full QA-supervised dependency model ──────────────────────────────────────

class QASupervisedDependencyModel(nn.Module):
    """
    Extends ChunkDependencyModel with a QA supervision head for NovelQA post-training.

    Pipeline:
        SegmentAttentionModel (base)
          → get_paragraph_representations()         →  chunk_repr [B, N, d]
          → ChunkDependencyAttention                →  refined [B, N, d] + weights
          → ChunkRelationHead (optional)            →  relation logits [B, P, 3]
          → QASupervisionHead                       →  relevance [B, N] + answer [B, 4]

    The question and options are encoded via the same frozen backbone + slot extractor,
    then mean-pooled over slots to get fixed-size vectors.

    Training can alternate between:
      - Relation training: uses ChunkRelationHead with teacher/pseudo labels
      - QA training:       uses QASupervisionHead with evidence + answer labels

    Args:
        dep_model:        pre-trained ChunkDependencyModel
        evidence_weight:  loss weight for evidence retrieval (default 1.0)
        answer_weight:    loss weight for answer prediction (default 1.0)
        head_dropout:     dropout for QASupervisionHead
    """

    def __init__(
        self,
        dep_model,
        evidence_weight: float = 1.0,
        answer_weight: float = 1.0,
        head_dropout: float = 0.1,
    ):
        super().__init__()
        self.dep_model = dep_model
        self.evidence_weight = evidence_weight
        self.answer_weight = answer_weight
        d = dep_model.config.seg_hidden_dim

        self.qa_head = QASupervisionHead(hidden_dim=d, dropout=head_dropout)

    def _encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode a batch of texts through the frozen backbone + slot extractor,
        then mean-pool slots → single vector per text.

        Args:
            input_ids:      [M, T]   M = number of texts
            attention_mask: [M, T]

        Returns:
            repr: [M, d]
        """
        # backbone (frozen) + slot extractor — num_paragraphs=1 treats each row as one chunk
        base = self.dep_model.base_model
        seg_out = base(input_ids, attention_mask, num_paragraphs=1)
        slots = base.get_paragraph_representations(seg_out, num_paragraphs=1)
        # slots: [M, 1, d] → [M, d]
        return slots.squeeze(1)

    def forward(
        self,
        # Novel chunks (same format as ChunkDependencyModel)
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_paragraphs: int,
        # QA inputs
        question_ids: torch.Tensor,
        question_mask: torch.Tensor,
        option_ids: torch.Tensor,
        option_mask: torch.Tensor,
        answer: Optional[torch.Tensor] = None,
        evidence_mask: Optional[torch.Tensor] = None,
        # Optional relation supervision (from teacher labels or pseudo-labels)
        relation_labels: Optional[torch.Tensor] = None,
        soft_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids:       [B*N, T]    tokenised novel chunks
            attention_mask:  [B*N, T]
            num_paragraphs:  N
            question_ids:    [B, Q]      tokenised question
            question_mask:   [B, Q]
            option_ids:      [B, 4, T_opt]  tokenised answer options
            option_mask:     [B, 4, T_opt]
            answer:          [B]         long, correct option index
            evidence_mask:   [B, N]      long, 1 = evidence chunk
            relation_labels: [B, P]      optional relation labels (CE loss)
            soft_labels:     [B, P, 3]   optional soft relation labels (KL loss)

        Returns:
            dict with keys:
                'chunk_repr'        [B, N, d]
                'attn_weights'      [B, H, N, N]
                'relation_logits'   [B, P, 3]        (if relation head used)
                'relevance_scores'  [B, N]
                'answer_logits'     [B, 4]
                'loss'              scalar total loss
                'loss_relation'     scalar  (component)
                'loss_qa'           scalar  (component)
        """
        B = input_ids.shape[0] // num_paragraphs

        # ── Run dependency model — backbone executes exactly once here ────────
        dep_out = self.dep_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_paragraphs=num_paragraphs,
            relation_labels=relation_labels,
            soft_labels=soft_labels,
        )
        refined      = dep_out["refined"]       # [B, N, d]  CDA-refined representations
        attn_weights = dep_out["attn_weights"]  # [B, H, N, N]

        # ── Encode question ───────────────────────────────────────────────────
        q_repr = self._encode_text(question_ids, question_mask)  # [B, d]

        # ── Encode options ────────────────────────────────────────────────────
        # Flatten [B, 4, T] → [B*4, T], encode, reshape to [B, 4, d]
        opt_ids_flat  = option_ids.reshape(B * 4, option_ids.shape[2])
        opt_mask_flat = option_mask.reshape(B * 4, option_mask.shape[2])
        opt_repr = self._encode_text(opt_ids_flat, opt_mask_flat).reshape(B, 4, -1)

        # ── QA head ───────────────────────────────────────────────────────────
        qa_out = self.qa_head(
            chunk_repr=refined,
            q_repr=q_repr,
            opt_repr=opt_repr,
            evidence_mask=evidence_mask,
            answer=answer,
            evidence_weight=self.evidence_weight,
            answer_weight=self.answer_weight,
        )

        # ── Combine losses ────────────────────────────────────────────────────
        zero          = refined.new_zeros(1).squeeze()
        loss_relation = dep_out.get("loss", zero)
        loss_qa       = qa_out.get("loss",  zero)

        return {
            "refined":          refined,
            "attn_weights":     attn_weights,
            "relation_logits":  dep_out.get("logits"),
            "relevance_scores": qa_out["relevance_scores"],
            "answer_logits":    qa_out["answer_logits"],
            "loss":             loss_relation + loss_qa,
            "loss_relation":    loss_relation,
            "loss_qa":          loss_qa,
        }
