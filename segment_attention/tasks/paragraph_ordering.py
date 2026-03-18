"""
Paragraph ordering task.

Training objective
------------------
Given N shuffled paragraphs from a document, for every pair (i, j) with i < j
in the *shuffled* order, predict whether shuffled[i] originally appeared
before shuffled[j] in the document.

This is binary classification with BCE loss — simple, differentiable, and
naturally extensible to local-window reordering by restricting which pairs
are included.

PairwiseOrderingHead
--------------------
Input:  two paragraph representation vectors [B, d]
Output: scalar logit  (positive → i before j)

Feature: concat(repr_i, repr_j, repr_i - repr_j)  (common in NLI/ranking heads)

ParagraphOrderingModel
----------------------
Wraps SegmentAttentionModel with the ordering head and provides:
    forward()        → loss + logits
    predict_order()  → predicted permutation via score aggregation
"""

import itertools
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import SegmentAttentionModel


class PairwiseOrderingHead(nn.Module):
    """
    Predict which of two paragraphs comes first in the original document.

    Args:
        hidden_dim: dimension of paragraph representation vectors
        dropout:    dropout before classifier
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        # 3 * hidden_dim: [repr_i | repr_j | repr_i - repr_j]
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward_pair(
        self,
        repr_i: torch.Tensor,
        repr_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            repr_i: [B, d]  representation of paragraph i (shuffled index)
            repr_j: [B, d]  representation of paragraph j (shuffled index)

        Returns:
            logit: [B]  positive → i comes before j in original document
        """
        feat = torch.cat([repr_i, repr_j, repr_i - repr_j], dim=-1)  # [B, 3d]
        return self.classifier(feat).squeeze(-1)  # [B]

    def forward(
        self,
        para_repr: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Compute logits for all C(N, 2) pairs.

        Args:
            para_repr: [B, N, d]  paragraph representations in shuffled order

        Returns:
            logits: [B, C(N,2)]  one logit per pair
            pairs:  list of (i, j) index pairs  (same ordering used for labels)
        """
        B, N, D = para_repr.shape
        pairs = list(itertools.combinations(range(N), 2))  # C(N,2) pairs

        logits = torch.stack(
            [self.forward_pair(para_repr[:, i], para_repr[:, j]) for i, j in pairs],
            dim=1,
        )  # [B, C(N,2)]

        return logits, pairs


class ParagraphOrderingModel(nn.Module):
    """
    Full paragraph ordering model.

    Composes SegmentAttentionModel with PairwiseOrderingHead.

    Args:
        base_model: pretrained SegmentAttentionModel
        head_dropout: dropout for the ordering head
    """

    def __init__(self, base_model: SegmentAttentionModel, head_dropout: float = 0.1):
        super().__init__()
        self.base_model = base_model
        self.ordering_head = PairwiseOrderingHead(
            hidden_dim=base_model.config.seg_hidden_dim,
            dropout=head_dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_paragraphs: int,
        original_positions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for paragraph ordering.

        Args:
            input_ids:          [B*N, T]  tokenised *shuffled* paragraphs
            attention_mask:     [B*N, T]
            num_paragraphs:     N
            original_positions: [B, N]  (optional) original position of each
                                shuffled paragraph; e.g. [3, 0, 2, 1] means
                                shuffled[0] was originally at position 3 in
                                the document.

        Returns:
            dict with keys:
                'logits' [B, C(N,2)]  — pairwise logits
                'pairs'  list[(i,j)]  — pair index list matching logit columns
                'loss'   scalar       — only present when original_positions given
        """
        # [B, N*K, d]
        segment_output = self.base_model(input_ids, attention_mask, num_paragraphs)

        # Pool slots → paragraph vectors: [B, N, d]
        para_repr = self.base_model.get_paragraph_representations(segment_output, num_paragraphs)

        # Pairwise logits: [B, C(N,2)]
        logits, pairs = self.ordering_head(para_repr)

        result: Dict = {"logits": logits, "pairs": pairs}

        if original_positions is not None:
            result["loss"] = self._ordering_loss(logits, pairs, original_positions)

        return result

    # ── Loss ─────────────────────────────────────────────────────────────────

    def _ordering_loss(
        self,
        logits: torch.Tensor,
        pairs: List[Tuple[int, int]],
        original_positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Binary cross-entropy loss over all pairwise comparisons.

        Label for pair (i, j):
            1  if original_positions[:, i] < original_positions[:, j]
            0  otherwise

        Args:
            logits:             [B, C(N,2)]
            pairs:              list of (i, j) shuffled index pairs
            original_positions: [B, N]

        Returns:
            loss: scalar tensor
        """
        labels = torch.stack(
            [
                (original_positions[:, i] < original_positions[:, j]).float()
                for i, j in pairs
            ],
            dim=1,
        )  # [B, C(N,2)]

        return F.binary_cross_entropy_with_logits(logits, labels)

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_order(
        self,
        logits: torch.Tensor,
        pairs: List[Tuple[int, int]],
        num_paragraphs: int,
    ) -> torch.Tensor:
        """
        Aggregate pairwise probabilities into a full ranking via score voting.

        Each paragraph's score = sum of P(it comes before each other paragraph).
        Higher score → earlier in document.
        Ties are broken by index.

        Args:
            logits:         [B, C(N,2)]
            pairs:          list of (i, j) pairs
            num_paragraphs: N

        Returns:
            predicted_order: [B, N]  predicted original positions (0 = earliest)
                             i.e., argsort of the score vector (descending).
        """
        B = logits.shape[0]
        probs = torch.sigmoid(logits)  # [B, C(N,2)]

        scores = torch.zeros(B, num_paragraphs, device=logits.device)
        for k, (i, j) in enumerate(pairs):
            scores[:, i] += probs[:, k]          # i before j
            scores[:, j] += 1.0 - probs[:, k]    # j before i

        # argsort descending: shuffled para with highest score = predicted rank 0
        return torch.argsort(scores, dim=-1, descending=True)  # [B, N]
