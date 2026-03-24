"""
NovelQADataset: pairs novel chunks with question-answering supervision.

Data flow
---------
novelqa_docs.jsonl  →  chunk novel texts (same pipeline as ParagraphOrderingDataset)
novelqa_qa.jsonl    →  load QA pairs, match evidences to chunks

Each training item contains:
  - N tokenised novel chunks   [N, T]
  - tokenised question         [Q]
  - tokenised answer options   [4, T_opt]  (A / B / C / D)
  - correct answer index       int in {0,1,2,3}
  - evidence_mask              [N] binary — which chunks overlap with evidence passages

Evidence matching
-----------------
For each evidence string, we compute character-level overlap with each chunk text
and mark the chunk as evidence if overlap ≥ overlap_threshold (default 0.3).
This is a lightweight proxy; for higher quality use BM25 or embedding retrieval.

QA-derived relation pseudo-labels
----------------------------------
The evidence_mask also provides free pseudo-labels for the dependency head:
  - evidence–evidence pairs  → "entail"      (both support the same answer)
  - evidence–non-evidence    → "prerequisite" (evidence needed for context)
  - non-evidence–non-evidence → "independent"

These are returned as `pseudo_relation_labels` and can supplement or replace
teacher LLM labels in train_dependency.py.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from ..chunking import split_into_paragraphs, pack_paragraphs_into_chunks
from ..tasks.chunk_relation import directed_pairs


# ── Evidence matching ─────────────────────────────────────────────────────────

def _char_overlap_ratio(a: str, b: str) -> float:
    """
    Fraction of characters in `a` that appear as a contiguous substring of `b`.

    Uses a sliding window to find the longest common substring, then divides
    by len(a).  Quick-and-dirty proxy for passage-chunk overlap.
    """
    a, b = a.strip().lower(), b.strip().lower()
    if not a or not b:
        return 0.0
    if a in b:
        return 1.0
    # Check if any 30-char window of `a` appears in `b`
    window = min(len(a), 60)
    hits = sum(1 for i in range(0, len(a) - window + 1, window // 2) if a[i:i+window] in b)
    return hits / max(1, (len(a) - window) // (window // 2) + 1)


def find_evidence_chunks(
    evidence_passages: List[str],
    chunk_texts: List[str],
    overlap_threshold: float = 0.3,
) -> List[int]:
    """
    Return indices of chunks that contain at least one evidence passage.

    Args:
        evidence_passages: list of evidence strings from the QA annotation
        chunk_texts:       ordered list of chunk text strings
        overlap_threshold: minimum overlap ratio to count a chunk as evidence

    Returns:
        sorted list of chunk indices that contain evidence
    """
    evidence_set = set()
    for ev in evidence_passages:
        if not ev or not ev.strip():
            continue
        for i, chunk in enumerate(chunk_texts):
            if _char_overlap_ratio(ev, chunk) >= overlap_threshold:
                evidence_set.add(i)
    return sorted(evidence_set)


def evidence_to_pseudo_labels(
    evidence_mask: List[int],
    num_chunks: int,
) -> List[int]:
    """
    Derive relation pseudo-labels for directed_pairs(num_chunks) from evidence_mask.

    Rules:
        evidence–evidence   → 1 (entail: both chunks support the same answer)
        evidence→non-evid.  → 2 (prerequisite: evidence is needed to understand later chunk)
        non-evid→evidence   → 2 (prerequisite: evidence is needed)
        non-evidence–non-ev → 0 (independent)

    Args:
        evidence_mask: list of 0/1 per chunk position
        num_chunks:    N

    Returns:
        labels: list of int per directed_pairs(N) entry
    """
    pairs = directed_pairs(num_chunks)
    labels = []
    for (i, j) in pairs:
        ei, ej = evidence_mask[i], evidence_mask[j]
        if ei and ej:
            labels.append(1)   # both evidence → entail
        elif ei or ej:
            labels.append(2)   # one evidence → prerequisite
        else:
            labels.append(0)   # neither → independent
    return labels


# ── Dataset ───────────────────────────────────────────────────────────────────

_ANSWER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}


class NovelQADataset(Dataset):
    """
    Dataset that pairs novel chunks with NovelQA question-answering supervision.

    At construction time:
        - Novel texts are loaded from docs_path and chunked identically to
          ParagraphOrderingDataset.
        - QA pairs are loaded from qa_path and grouped by doc_id.
        - For each (novel, QA item) pair we precompute which chunks contain
          the evidence passages.

    Each __getitem__ returns one (document window, question) combination,
    randomly sampling N consecutive chunks and a random QA item from the same novel.

    Args:
        docs_path:         JSONL of novel texts from download_data.py
        qa_path:           JSONL of QA pairs from download_data.py
        tokenizer:         HuggingFace tokenizer
        num_chunks:        N — number of chunks per training example
        max_chunk_tokens:  T — token budget per chunk
        max_question_tokens: token budget for question text
        max_option_tokens: token budget per answer option
        overlap_threshold: evidence overlap required to mark a chunk
        min_chunk_chars:   drop chunks shorter than this after packing
        sample_window:     randomly sample a window of N consecutive chunks
        use_pseudo_labels: if True, include QA-derived relation pseudo-labels
    """

    def __init__(
        self,
        docs_path: Union[str, Path],
        qa_path: Union[str, Path],
        tokenizer: PreTrainedTokenizerBase,
        num_chunks: int = 8,
        max_chunk_tokens: int = 512,
        max_question_tokens: int = 128,
        max_option_tokens: int = 64,
        overlap_threshold: float = 0.3,
        min_chunk_chars: int = 40,
        sample_window: bool = True,
        use_pseudo_labels: bool = True,
    ):
        self.tokenizer = tokenizer
        self.num_chunks = num_chunks
        self.max_chunk_tokens = max_chunk_tokens
        self.max_question_tokens = max_question_tokens
        self.max_option_tokens = max_option_tokens
        self.sample_window = sample_window
        self.use_pseudo_labels = use_pseudo_labels

        # ── Load and chunk novel texts ────────────────────────────────────────
        # doc_id → ordered list of chunk texts
        doc_chunks: Dict[str, List[str]] = {}
        with open(docs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                doc_id = rec["doc_id"]
                text = rec["text"]
                paragraphs = split_into_paragraphs(text)
                chunks_with_idx = pack_paragraphs_into_chunks(
                    paragraphs, tokenizer, max_chunk_tokens
                )
                chunks = [
                    t for _, t in chunks_with_idx if len(t) >= min_chunk_chars
                ]
                if len(chunks) >= num_chunks:
                    doc_chunks[doc_id] = chunks

        # ── Load QA pairs grouped by doc_id ───────────────────────────────────
        # doc_id → list of QA dicts
        qa_by_doc: Dict[str, List[Dict]] = {}
        with open(qa_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                doc_id = item["doc_id"]
                if doc_id not in doc_chunks:
                    continue  # skip if novel text unavailable
                # Normalise answer to int index
                answer_str = str(item.get("answer", "A")).strip().upper()
                answer_idx = _ANSWER_TO_IDX.get(answer_str, 0)
                qa_by_doc.setdefault(doc_id, []).append({
                    "question":  item.get("question", ""),
                    "options":   item.get("options", {}),
                    "answer":    answer_idx,
                    "evidences": item.get("evidences", []),
                })

        # ── Build flat example list ───────────────────────────────────────────
        # Each entry: (doc_id, qa_item_index)
        self.examples: List[Tuple[str, int]] = []
        self.doc_chunks = doc_chunks
        self.qa_by_doc = qa_by_doc

        for doc_id, qa_items in qa_by_doc.items():
            for qa_idx in range(len(qa_items)):
                self.examples.append((doc_id, qa_idx))

        import logging
        logging.getLogger(__name__).info(
            f"NovelQADataset: {len(self.examples)} (doc, question) examples "
            f"from {len(qa_by_doc)} novels"
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        """
        Returns a training example containing:
            'input_ids'        [N, T]   — tokenised novel chunks
            'attention_mask'   [N, T]
            'question_ids'     [Q]      — tokenised question
            'question_mask'    [Q]
            'option_ids'       [4, T_opt]  — tokenised options (A/B/C/D)
            'option_mask'      [4, T_opt]
            'answer'           int         — correct option index (0=A … 3=D)
            'evidence_mask'    [N]         — 1 if chunk contains evidence, else 0
            'pseudo_labels'    [N*(N-1)/2] — QA-derived relation labels (if enabled)
        """
        doc_id, qa_idx = self.examples[idx]
        chunks   = self.doc_chunks[doc_id]
        qa_item  = self.qa_by_doc[doc_id][qa_idx]

        # ── Sample N consecutive chunks ───────────────────────────────────────
        if self.sample_window and len(chunks) > self.num_chunks:
            start = random.randint(0, len(chunks) - self.num_chunks)
        else:
            start = 0
        window_chunks = chunks[start: start + self.num_chunks]
        N = len(window_chunks)

        # ── Tokenise chunks ───────────────────────────────────────────────────
        enc = self.tokenizer(
            window_chunks,
            max_length=self.max_chunk_tokens,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )  # [N, T]

        # ── Tokenise question ─────────────────────────────────────────────────
        q_enc = self.tokenizer(
            qa_item["question"],
            max_length=self.max_question_tokens,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )  # [1, Q]

        # ── Tokenise answer options (pad to 4 if missing C/D) ────────────────
        options_dict = qa_item["options"]
        option_texts = [options_dict.get(k, "") for k in ["A", "B", "C", "D"]]
        opt_enc = self.tokenizer(
            option_texts,
            max_length=self.max_option_tokens,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )  # [4, T_opt]

        # ── Evidence mask ─────────────────────────────────────────────────────
        evidence_indices = find_evidence_chunks(
            qa_item["evidences"], window_chunks, overlap_threshold=0.3
        )
        evidence_mask = torch.zeros(N, dtype=torch.long)
        for i in evidence_indices:
            if i < N:
                evidence_mask[i] = 1

        item: Dict = {
            "input_ids":      enc["input_ids"],             # [N, T]
            "attention_mask": enc["attention_mask"],         # [N, T]
            "question_ids":   q_enc["input_ids"].squeeze(0),    # [Q]
            "question_mask":  q_enc["attention_mask"].squeeze(0),  # [Q]
            "option_ids":     opt_enc["input_ids"],          # [4, T_opt]
            "option_mask":    opt_enc["attention_mask"],     # [4, T_opt]
            "answer":         torch.tensor(qa_item["answer"], dtype=torch.long),
            "evidence_mask":  evidence_mask,                 # [N]
        }

        if self.use_pseudo_labels:
            mask_list = evidence_mask.tolist()
            item["pseudo_labels"] = torch.tensor(
                evidence_to_pseudo_labels(mask_list, N), dtype=torch.long
            )  # [N*(N-1)/2]

        return item


def qa_collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate a list of NovelQADataset items into a model-ready batch.

    Returns:
        'input_ids'       [B*N, T]
        'attention_mask'  [B*N, T]
        'question_ids'    [B, Q]
        'question_mask'   [B, Q]
        'option_ids'      [B, 4, T_opt]
        'option_mask'     [B, 4, T_opt]
        'answer'          [B]      long
        'evidence_mask'   [B, N]   long
        'num_paragraphs'  int      N
        'pseudo_labels'   [B, N*(N-1)/2]  long  (if present)
    """
    input_ids      = torch.stack([ex["input_ids"]      for ex in batch])  # [B, N, T]
    attention_mask = torch.stack([ex["attention_mask"] for ex in batch])  # [B, N, T]
    B, N, T = input_ids.shape

    result = {
        "input_ids":      input_ids.reshape(B * N, T),
        "attention_mask": attention_mask.reshape(B * N, T),
        "question_ids":   torch.stack([ex["question_ids"]  for ex in batch]),   # [B, Q]
        "question_mask":  torch.stack([ex["question_mask"] for ex in batch]),   # [B, Q]
        "option_ids":     torch.stack([ex["option_ids"]    for ex in batch]),   # [B, 4, T_opt]
        "option_mask":    torch.stack([ex["option_mask"]   for ex in batch]),   # [B, 4, T_opt]
        "answer":         torch.stack([ex["answer"]        for ex in batch]),   # [B]
        "evidence_mask":  torch.stack([ex["evidence_mask"] for ex in batch]),   # [B, N]
        "num_paragraphs": N,
    }

    if "pseudo_labels" in batch[0]:
        result["pseudo_labels"] = torch.stack(
            [ex["pseudo_labels"] for ex in batch]
        )  # [B, N*(N-1)/2]

    return result
