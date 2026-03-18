"""
ChunkDependencyDataset: wraps ParagraphOrderingDataset and attaches teacher labels.

Data flow
---------
JSONL corpus  →  ParagraphOrderingDataset  (chunking + tokenisation)
Teacher labels JSONL  →  aligned to each document's directed pairs
ChunkDependencyDataset.__getitem__()  →  base fields + relation_labels [+ soft_labels]

Label alignment
---------------
The label tensor for each document is ordered by directed_pairs(N), the same
function used by ChunkRelationHead.forward().  This alignment is enforced by
importing directed_pairs here and verifying pair counts at load time.

Label file format
-----------------
Each line of the labels JSONL produced by TeacherLabeler.label_dataset():
    {
        "doc_idx": 0,
        "num_chunks": 8,
        "pairs": [[1,0],[2,0],...],   # directed_pairs order
        "labels": [0, 2, 1, ...],     # N*(N-1)/2 integers in {0,1,2}
        "soft_labels": [[...], ...]   # optional [3]-float lists
    }
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from torch.utils.data import Dataset

from ..tasks.chunk_relation import directed_pairs
from .dataset import ParagraphOrderingDataset, collate_fn


class ChunkDependencyDataset(Dataset):
    """
    Paragraph dataset augmented with pre-computed chunk relation labels.

    Wraps a ParagraphOrderingDataset and loads matching teacher labels from
    a JSONL file.  Each item returns the base tokenisation fields plus
    a `relation_labels` tensor (and optionally `soft_labels`).

    Args:
        base_dataset:  a ParagraphOrderingDataset (already built from the same corpus)
        labels_path:   path to the JSONL file produced by TeacherLabeler.label_dataset
        num_chunks:    N — must match base_dataset.num_chunks; used for pair-count check
        load_soft:     if True, also load soft_labels [N*(N-1)/2, 3] float tensors
    """

    def __init__(
        self,
        base_dataset: ParagraphOrderingDataset,
        labels_path: Union[str, Path],
        num_chunks: int,
        load_soft: bool = False,
    ):
        self.base = base_dataset
        self.load_soft = load_soft
        num_pairs = num_chunks * (num_chunks - 1) // 2

        # Load labels JSONL
        labels_path = Path(labels_path)
        if not labels_path.exists():
            raise FileNotFoundError(
                f"Labels file not found: {labels_path}\n"
                "Run label_data.py first to generate teacher labels."
            )

        self._hard_labels: List[List[int]] = []
        self._soft_labels: Optional[List[List[List[float]]]] = [] if load_soft else None

        with open(labels_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                labels = rec["labels"]

                # Verify pair count matches what ChunkRelationHead expects
                if len(labels) != num_pairs:
                    raise ValueError(
                        f"Line {line_no}: expected {num_pairs} labels "
                        f"(directed_pairs({num_chunks})), got {len(labels)}. "
                        "Re-generate labels with the same num_chunks."
                    )

                self._hard_labels.append(labels)

                if load_soft:
                    soft = rec.get("soft_labels")
                    if soft is None:
                        # Fall back to one-hot from hard label
                        soft = [[0.0, 0.0, 0.0] for _ in range(num_pairs)]
                        for k, lbl in enumerate(labels):
                            soft[k][lbl] = 1.0
                    self._soft_labels.append(soft)

        if len(self._hard_labels) != len(base_dataset):
            raise ValueError(
                f"Labels file has {len(self._hard_labels)} records but "
                f"base_dataset has {len(base_dataset)} examples. "
                "They must be built from the same document list in the same order."
            )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict:
        """
        Returns all base fields plus:
            'relation_labels': [N*(N-1)/2]  long tensor, values in {0,1,2}
            'soft_labels':     [N*(N-1)/2, 3]  float tensor (only if load_soft=True)
        """
        item = dict(self.base[idx])  # shallow copy

        item["relation_labels"] = torch.tensor(
            self._hard_labels[idx], dtype=torch.long
        )  # [N*(N-1)/2]

        if self.load_soft and self._soft_labels is not None:
            item["soft_labels"] = torch.tensor(
                self._soft_labels[idx], dtype=torch.float32
            )  # [N*(N-1)/2, 3]

        return item


def dependency_collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate a list of ChunkDependencyDataset items into a model-ready batch.

    Extends the base collate_fn by stacking the extra label tensors.

    Args:
        batch: list of dicts from ChunkDependencyDataset.__getitem__

    Returns:
        dict with all base collate_fn keys plus:
            'relation_labels': [B, N*(N-1)/2]  long
            'soft_labels':     [B, N*(N-1)/2, 3]  float  (if present in items)
    """
    # Use base collate for the common fields (input_ids, attention_mask, etc.)
    base = collate_fn(batch)

    # Stack relation labels
    base["relation_labels"] = torch.stack(
        [ex["relation_labels"] for ex in batch]
    )  # [B, N*(N-1)/2]

    # Stack soft labels if present
    if "soft_labels" in batch[0]:
        base["soft_labels"] = torch.stack(
            [ex["soft_labels"] for ex in batch]
        )  # [B, N*(N-1)/2, 3]

    return base
