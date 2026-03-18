"""
Text → paragraph splitting and chunk packing.

Strategy
--------
1. Split on blank lines (double newline) to get natural paragraphs.
2. Pack consecutive paragraphs into chunks that fit within max_chunk_tokens.
   If a single paragraph exceeds the limit it is placed alone (and will be
   truncated by the tokenizer later).
"""

import re
from typing import List, Tuple

from transformers import PreTrainedTokenizerBase


def split_into_paragraphs(text: str) -> List[str]:
    """
    Split a document into paragraphs by blank-line boundaries.

    Args:
        text: raw document string

    Returns:
        List of non-empty paragraph strings (whitespace-stripped)
    """
    # Split on one or more blank lines
    raw = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in raw if p.strip()]


def pack_paragraphs_into_chunks(
    paragraphs: List[str],
    tokenizer: PreTrainedTokenizerBase,
    max_chunk_tokens: int = 512,
) -> List[Tuple[List[int], str]]:
    """
    Greedily pack consecutive paragraphs into token-budget chunks.

    Each returned chunk may contain 1-or-more paragraphs whose combined
    token count (excluding special tokens) fits within max_chunk_tokens.
    A paragraph that alone exceeds the budget is placed in its own chunk
    and will be truncated at tokenisation time.

    Args:
        paragraphs:       ordered list of paragraph strings
        tokenizer:        HuggingFace tokenizer (used only for counting tokens)
        max_chunk_tokens: maximum tokens per chunk

    Returns:
        List of (paragraph_indices, chunk_text) tuples.
        paragraph_indices: which original paragraph indices are in this chunk.
        chunk_text:        the concatenated text for this chunk (double newline joined).
    """
    chunks: List[Tuple[List[int], str]] = []
    cur_indices: List[int] = []
    cur_paras: List[str] = []
    cur_tokens: int = 0

    for idx, para in enumerate(paragraphs):
        n_tok = len(tokenizer.encode(para, add_special_tokens=False))

        if n_tok > max_chunk_tokens:
            # Flush current accumulation first
            if cur_paras:
                chunks.append((cur_indices, "\n\n".join(cur_paras)))
                cur_indices, cur_paras, cur_tokens = [], [], 0
            # This paragraph goes alone (tokeniser will truncate it)
            chunks.append(([idx], para))

        elif cur_tokens + n_tok > max_chunk_tokens:
            # Flush current accumulation and start fresh
            chunks.append((cur_indices, "\n\n".join(cur_paras)))
            cur_indices, cur_paras, cur_tokens = [idx], [para], n_tok

        else:
            cur_indices.append(idx)
            cur_paras.append(para)
            cur_tokens += n_tok

    if cur_paras:
        chunks.append((cur_indices, "\n\n".join(cur_paras)))

    return chunks
