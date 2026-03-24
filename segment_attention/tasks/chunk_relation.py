"""
Chunk dependency relation task.

Goal
----
For each directed pair (i, j) with j < i (chunk j appears earlier in the document),
classify the relation from chunk i's perspective as:

    0 = independent  — chunk i and chunk j are unrelated; neither depends on the other
    1 = entail       — the content strongly overlaps; reading j implies understanding of i
    2 = prerequisite — chunk j must be understood before chunk i makes sense

Training signal
---------------
Teacher labels are generated offline by a large LLM (see labeling/teacher.py) and
loaded into ChunkDependencyDataset (see data/dependency_dataset.py).

Losses (all optional):
  - Cross-entropy on hard teacher labels (primary)
  - KL divergence from soft teacher label distributions (config.kl_weight > 0)
  - MI proxy: supervise causal attention weights to align with relation labels
               (config.mi_weight > 0) using the intuition that
               P(i|j) - P(i) is large ↔ chunks are dependent

Pair enumeration
----------------
`directed_pairs(N)` is the single source of truth for pair ordering, used by both
the model head (to stack logits) and the dataset (to index pre-computed labels).
Both must import this function to ensure consistent alignment.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..chunk_dependency_attention import ChunkDependencyAttention
from ..config import ModelConfig
from ..model import SegmentAttentionModel


# ── Pair enumeration (shared ordering contract) ───────────────────────────────

def directed_pairs(num_paragraphs: int) -> List[Tuple[int, int]]:
    """
    Enumerate all directed pairs (i, j) with j < i.

    Interpretation: chunk j is earlier; chunk i may depend on chunk j.
    For N paragraphs this yields N*(N-1)/2 pairs.

    The returned list defines the canonical column ordering used in both
    the model's logit tensor [B, N*(N-1)/2, 3] and the label tensor.

    Args:
        num_paragraphs: N

    Returns:
        pairs: list of (i, j) tuples, i > j, in row-major order
               e.g. for N=3: [(1,0), (2,0), (2,1)]
    """
    return [(i, j) for i in range(num_paragraphs) for j in range(i)]


# ── Classification head ───────────────────────────────────────────────────────

class ChunkRelationHead(nn.Module):
    """
    3-class MLP classifier for directed chunk pairs.

    For each pair (i, j) the feature vector is:
        [repr_i | repr_j | repr_i − repr_j]

    This is the same feature design as PairwiseOrderingHead but outputs
    `num_classes` logits instead of a single binary logit.

    Args:
        hidden_dim:  dimension of paragraph representation vectors
        num_classes: number of relation classes (default 3)
        dropout:     dropout before classifier
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward_pair(
        self,
        repr_i: torch.Tensor,
        repr_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            repr_i: [B, d]  representation of the *later* chunk
            repr_j: [B, d]  representation of the *earlier* chunk

        Returns:
            logits: [B, num_classes]
        """
        feat = torch.cat([repr_i, repr_j, repr_i - repr_j], dim=-1)  # [B, 3d]
        return self.classifier(feat)  # [B, num_classes]

    def forward(
        self,
        para_repr: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Compute relation logits for all directed pairs.

        Args:
            para_repr: [B, N, d]

        Returns:
            logits: [B, N*(N-1)/2, num_classes]
            pairs:  list of (i, j) in directed_pairs(N) order
        """
        B, N, D = para_repr.shape
        pairs = directed_pairs(N)

        logits = torch.stack(
            [self.forward_pair(para_repr[:, i], para_repr[:, j]) for i, j in pairs],
            dim=1,
        )  # [B, N*(N-1)/2, num_classes]

        return logits, pairs


# ── Full dependency model ─────────────────────────────────────────────────────

class ChunkDependencyModel(nn.Module):
    """
    Full chunk-level dependency model.

    Pipeline:
        SegmentAttentionModel (base_model)
          → get_paragraph_representations()  →  [B, N, d]
          → ChunkDependencyAttention          →  refined [B, N, d] + weights [B, H, N, N]
          → ChunkRelationHead                 →  logits [B, N*(N-1)/2, 3]

    Losses (controlled by config):
        CE loss:  primary cross-entropy on hard teacher labels
        KL loss:  KL divergence from soft teacher label distributions (config.kl_weight > 0)
        MI loss:  attention weights supervised to align with relation strength
                  using the mutual information proxy P(i|j) − P(i) (config.mi_weight > 0)

    Args:
        base_model:   pretrained SegmentAttentionModel
        config:       ModelConfig (reads cda_* and kl_weight / mi_weight fields)
        head_dropout: dropout for the relation head
    """

    def __init__(
        self,
        base_model: SegmentAttentionModel,
        config: ModelConfig,
        head_dropout: float = 0.1,
    ):
        super().__init__()
        self.base_model = base_model
        self.config = config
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

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_paragraphs: int,
        relation_labels: Optional[torch.Tensor] = None,
        soft_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        End-to-end forward pass.

        Args:
            input_ids:       [B*N, T]   tokenised paragraphs (shuffled order)
            attention_mask:  [B*N, T]
            num_paragraphs:  N
            relation_labels: [B, N*(N-1)/2]  long, values in {0,1,2}
                             Required for CE loss; skipped if None.
            soft_labels:     [B, N*(N-1)/2, 3]  float, valid probability distributions
                             Required for KL loss; skipped if None.

        Returns:
            dict with keys:
                'logits'       [B, N*(N-1)/2, 3]  — relation logits
                'pairs'        list[(i,j)]         — pair ordering
                'attn_weights' [B, H, N, N]        — causal dependency attention
                'mi_proxy'     [B, N*(N-1)/2]      — MI proxy scores (if mi_weight > 0)
                'loss'         scalar               — total loss (if labels given)
        """
        # Base model: [B, N*K, d]
        segment_output = self.base_model(input_ids, attention_mask, num_paragraphs)
        # Pool to paragraph vectors: [B, N, d]
        para_repr = self.base_model.get_paragraph_representations(segment_output, num_paragraphs)

        # Causal dependency attention: [B, N, d] + [B, H, N, N]
        refined, attn_weights = self.chunk_dep_attn(para_repr)

        # Relation classification: [B, P, 3] where P = N*(N-1)/2
        logits, pairs = self.relation_head(refined)

        result: Dict = {
            "logits":       logits,
            "pairs":        pairs,
            "attn_weights": attn_weights,
            "refined":      refined,   # [B, N, d]  CDA-refined chunk representations
        }

        # MI proxy (always computed when attn_weights are available)
        mi_proxy = self._compute_mi_proxy(attn_weights, pairs, num_paragraphs)
        result["mi_proxy"] = mi_proxy

        if relation_labels is not None or soft_labels is not None:
            result["loss"] = self._compute_loss(
                logits, pairs, attn_weights, mi_proxy,
                relation_labels, soft_labels,
            )

        return result

    # ── Loss ──────────────────────────────────────────────────────────────────

    def _compute_loss(
        self,
        logits: torch.Tensor,
        pairs: List[Tuple[int, int]],
        attn_weights: torch.Tensor,
        mi_proxy: torch.Tensor,
        relation_labels: Optional[torch.Tensor],
        soft_labels: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Combine CE, KL, and MI proxy losses according to config weights.

        Args:
            logits:          [B, P, 3]
            pairs:           list of (i, j)
            attn_weights:    [B, H, N, N]
            mi_proxy:        [B, P]
            relation_labels: [B, P] long or None
            soft_labels:     [B, P, 3] float or None

        Returns:
            loss: scalar tensor
        """
        B, P, C = logits.shape
        loss = logits.new_zeros(1).squeeze()

        # ── Cross-entropy on hard labels ───────────────────────────────────
        if relation_labels is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(B * P, C),
                relation_labels.reshape(B * P),
            )
            loss = loss + ce_loss

        # ── KL divergence from soft teacher labels ─────────────────────────
        if soft_labels is not None and self.config.kl_weight > 0:
            # F.kl_div expects log-probabilities as input, probabilities as target
            log_p = F.log_softmax(logits, dim=-1)  # [B, P, 3]
            kl_loss = F.kl_div(
                log_p.reshape(B * P, C),
                soft_labels.reshape(B * P, C),
                reduction="batchmean",
            )
            loss = loss + self.config.kl_weight * kl_loss

        # ── MI proxy loss ──────────────────────────────────────────────────
        # Encourage high attention weights for dependent pairs (entail/prerequisite)
        # and low for independent pairs.
        if relation_labels is not None and self.config.mi_weight > 0:
            # 1 if dependent (entail or prerequisite), 0 if independent
            dep_target = (relation_labels != 0).float()  # [B, P]
            # mi_proxy values are in [0, 1] range after sigmoid scaling
            mi_loss = F.binary_cross_entropy(
                torch.sigmoid(mi_proxy * 10.0),
                dep_target,
            )
            loss = loss + self.config.mi_weight * mi_loss

        return loss

    def _compute_mi_proxy(
        self,
        attn_weights: torch.Tensor,
        pairs: List[Tuple[int, int]],
        num_paragraphs: int,
    ) -> torch.Tensor:
        """
        Compute a mutual-information proxy for each directed pair.

        For pair (i, j) with j < i:
            MI_proxy(i, j) = attn_mean[b, i, j] − uniform_prior

        where:
            attn_mean = attn_weights.mean(dim=1)  — average over heads [B, N, N]
            uniform_prior = 1 / i  — uniform over i causal positions {0, ..., i-1}

        Large positive MI_proxy → chunk i strongly attends to chunk j →
        high dependency between the two chunks.

        Args:
            attn_weights:    [B, H, N, N]
            pairs:           list of (i, j) in directed_pairs order
            num_paragraphs:  N

        Returns:
            mi_proxy: [B, P]
        """
        attn_mean = attn_weights.mean(dim=1)  # [B, N, N]

        # Build [B, P] tensor of MI proxy values
        mi_values = []
        for (i, j) in pairs:
            # uniform prior for position i: 1/(i+1) causal positions (includes i itself)
            uniform_prior = 1.0 / (i + 1)
            mi_ij = attn_mean[:, i, j] - uniform_prior  # [B]
            mi_values.append(mi_ij)

        return torch.stack(mi_values, dim=1)  # [B, P]

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_relations(
        self,
        logits: torch.Tensor,
        pairs: List[Tuple[int, int]],
        num_paragraphs: int,
    ) -> torch.Tensor:
        """
        Get predicted relation class for each pair.

        Args:
            logits:         [B, P, 3]
            pairs:          list of (i, j)
            num_paragraphs: N

        Returns:
            predictions: [B, P] long, values in {0, 1, 2}
        """
        return torch.argmax(logits, dim=-1)  # [B, P]

    def build_dependency_adjacency(
        self,
        logits: torch.Tensor,
        pairs: List[Tuple[int, int]],
        num_paragraphs: int,
        threshold_classes: Tuple[int, ...] = (1, 2),
    ) -> torch.Tensor:
        """
        Build a directed adjacency matrix for the dependency tree.

        An edge j → i is set if the predicted relation for pair (i, j) is
        in threshold_classes (default: entail or prerequisite).

        Args:
            logits:            [B, P, 3]
            pairs:             list of (i, j)
            num_paragraphs:    N
            threshold_classes: relation labels that indicate a dependency edge

        Returns:
            adj: [B, N, N]  float, adj[b, i, j]=1 means chunk i depends on chunk j
        """
        B = logits.shape[0]
        preds = self.predict_relations(logits, pairs, num_paragraphs)  # [B, P]
        adj = torch.zeros(B, num_paragraphs, num_paragraphs, device=logits.device)

        for k, (i, j) in enumerate(pairs):
            for cls in threshold_classes:
                adj[:, i, j] += (preds[:, k] == cls).float()

        return (adj > 0).float()  # [B, N, N]
