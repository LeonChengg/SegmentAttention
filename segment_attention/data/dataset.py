"""
ParagraphOrderingDataset and collate_fn.

Data flow
---------
JSONL file  →  load "text" field  →  split_into_paragraphs()
            →  pack_paragraphs_into_chunks()  →  N chunks sampled & shuffled
            →  tokenise each chunk  →  [N, T] tensors + position labels

The chunking is done at dataset construction time (once per document) using
the same chunking.py logic that would be used at inference. This means:
  - The JSONL stores raw long-context text, not pre-split paragraphs.
  - Changing max_chunk_tokens only requires rebuilding the dataset object,
    not re-downloading the corpus.

Each training example is one document window of N consecutive chunks,
shuffled randomly. The model's task is to reconstruct the original order.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from ..chunking import split_into_paragraphs, pack_paragraphs_into_chunks


class ParagraphOrderingDataset(Dataset):
    """
    Paragraph ordering dataset that chunks long documents at load time.

    At construction, each document's text is:
      1. Split into natural paragraphs via split_into_paragraphs().
      2. Packed into token-budget chunks via pack_paragraphs_into_chunks().
         Small consecutive paragraphs are merged; large ones are placed alone.

    At __getitem__, N consecutive chunks are sampled from the document,
    shuffled randomly, and tokenised.

    Args:
        texts:            list of raw document strings (long-context text)
        tokenizer:        HuggingFace tokenizer (used for token counting + encoding)
        num_chunks:       N — number of chunks per training example
        max_chunk_tokens: T — token budget per chunk (for both packing and encoding)
        min_chunk_chars:  drop chunks shorter than this after packing
        sample_window:    if True, randomly sample a consecutive window of N chunks
                          from long documents; if False, always use the first N
    """

    def __init__(
        self,
        texts: List[str],
        tokenizer: PreTrainedTokenizerBase,
        num_chunks: int = 8,
        max_chunk_tokens: int = 512,
        min_chunk_chars: int = 40,
        sample_window: bool = True,
    ):
        self.tokenizer = tokenizer
        self.num_chunks = num_chunks
        self.max_chunk_tokens = max_chunk_tokens
        self.sample_window = sample_window

        # Pre-chunk every document once at construction time.
        # self.examples[i] is a list of chunk text strings for document i.
        self.examples: List[List[str]] = []
        for text in texts:
            paragraphs = split_into_paragraphs(text)
            # pack_paragraphs_into_chunks returns [(para_indices, chunk_text), ...]
            chunks_with_idx = pack_paragraphs_into_chunks(
                paragraphs, tokenizer, max_chunk_tokens
            )
            # Keep only the chunk texts; drop chunks that are too short.
            chunk_texts = [
                chunk_text
                for _, chunk_text in chunks_with_idx
                if len(chunk_text) >= min_chunk_chars
            ]
            if len(chunk_texts) >= num_chunks:
                self.examples.append(chunk_texts)

    @classmethod
    def from_jsonl(
        cls,
        path: Union[str, Path],
        tokenizer: PreTrainedTokenizerBase,
        num_chunks: int = 8,
        max_chunk_tokens: int = 512,
        min_chunk_chars: int = 40,
        sample_window: bool = True,
    ) -> "ParagraphOrderingDataset":
        """
        Load a dataset from a JSONL file produced by download_data.py.

        Each line must be a JSON object with a "text" key containing the
        full document as a long-context string (paragraphs separated by \\n\\n).

        Args:
            path:             path to .jsonl file
            (remaining args): same as __init__

        Returns:
            ParagraphOrderingDataset instance
        """
        texts: List[str] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    doc = json.loads(line)
                    if "text" in doc:
                        texts.append(doc["text"])
                    elif "paragraphs" in doc:
                        texts.append("\n\n".join(doc["paragraphs"]))

        return cls(
            texts=texts,
            tokenizer=tokenizer,
            num_chunks=num_chunks,
            max_chunk_tokens=max_chunk_tokens,
            min_chunk_chars=min_chunk_chars,
            sample_window=sample_window,
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Sample N chunks from one document, shuffle, and tokenise.

        Returns:
            dict with:
                'input_ids':          [N, T]  tokenised shuffled chunks
                'attention_mask':     [N, T]  1 = real token, 0 = padding
                'original_positions': [N]     original chunk index of each
                                              shuffled position
                                              e.g. [2, 0, 3, 1] means
                                              shuffled[0] was originally chunk 2
        """
        chunks = self.examples[idx]  # ordered list of chunk texts

        # Sample N consecutive chunks from the document.
        if self.sample_window and len(chunks) > self.num_chunks:
            start = random.randint(0, len(chunks) - self.num_chunks)
            chunks = chunks[start : start + self.num_chunks]
        else:
            chunks = chunks[: self.num_chunks]

        N = len(chunks)

        # Create a random permutation and apply it.
        shuffled_indices = list(range(N))
        random.shuffle(shuffled_indices)
        shuffled_chunks = [chunks[i] for i in shuffled_indices]

        # original_positions[k] = original chunk index of shuffled_chunks[k].
        # Label for pair (i, j): 1 if original_positions[i] < original_positions[j].
        original_positions = shuffled_indices

        # Tokenise all N chunks in one call; each is padded/truncated to T.
        encoding = self.tokenizer(
            shuffled_chunks,
            max_length=self.max_chunk_tokens,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        # input_ids:      [N, T]
        # attention_mask: [N, T]

        return {
            "input_ids":          encoding["input_ids"],           # [N, T]
            "attention_mask":     encoding["attention_mask"],      # [N, T]
            "original_positions": torch.tensor(original_positions, dtype=torch.long),  # [N]
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate a list of dataset items into a model-ready batch.

    Reshapes per-document [N, T] tensors into [B*N, T] so the frozen backbone
    processes every chunk across all documents in a single forward pass.

    Args:
        batch: list of dicts from ParagraphOrderingDataset.__getitem__

    Returns:
        dict with:
            'input_ids':          [B*N, T]
            'attention_mask':     [B*N, T]
            'original_positions': [B, N]
            'num_paragraphs':     int  (N — same for every item in the batch)
    """
    input_ids          = torch.stack([ex["input_ids"]           for ex in batch])  # [B, N, T]
    attention_mask     = torch.stack([ex["attention_mask"]      for ex in batch])  # [B, N, T]
    original_positions = torch.stack([ex["original_positions"]  for ex in batch])  # [B, N]

    B, N, T = input_ids.shape

    return {
        "input_ids":          input_ids.reshape(B * N, T),       # [B*N, T]
        "attention_mask":     attention_mask.reshape(B * N, T),  # [B*N, T]
        "original_positions": original_positions,                 # [B, N]
        "num_paragraphs":     N,
    }
