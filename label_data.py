"""
label_data.py — Generate teacher labels for chunk pairs using a large LLM.

This script reads a document corpus (JSONL with "text" field), splits each
document into chunks using the same pipeline as train.py, then queries a
large LLM (Claude) to label each directed chunk pair as:
    0 = independent
    1 = entail
    2 = prerequisite

Output is a JSONL file (one record per document) that can be loaded by
ChunkDependencyDataset during training.

Usage
-----
    # Label a real corpus:
    python label_data.py \
        --data-path data/corpus.jsonl \
        --output-path data/labels.jsonl \
        --model claude-opus-4-6 \
        --num-paragraphs 8 \
        --max-chunk-tokens 256

    # Label using soft probabilities too (for KL training):
    python label_data.py \
        --data-path data/corpus.jsonl \
        --output-path data/labels_soft.jsonl \
        --soft-labels \
        --model claude-opus-4-6

    # Use cached labels to skip already-processed pairs:
    python label_data.py \
        --data-path data/corpus.jsonl \
        --output-path data/labels.jsonl \
        --cache-path cache/api_cache.json

Notes
-----
- The ANTHROPIC_API_KEY environment variable must be set.
- The output file is written incrementally so the script can be interrupted
  and re-run (though it will re-process documents not yet written).
- Use --max-docs to process a subset of the corpus for testing.
"""

import argparse
import json
import logging
from pathlib import Path

from transformers import AutoTokenizer

from segment_attention.data.dataset import ParagraphOrderingDataset
from teacher import TeacherLabeler
from segment_attention.tasks.chunk_relation import directed_pairs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_chunk_lists(
    data_path: str,
    tokenizer,
    num_chunks: int,
    max_chunk_tokens: int,
    max_docs: int,
) -> list:
    """
    Load documents from JSONL and return chunk lists in the same order as
    ParagraphOrderingDataset would process them.

    We reuse ParagraphOrderingDataset internals so that the chunk boundaries
    match exactly what the model sees during training.
    """
    ds = ParagraphOrderingDataset.from_jsonl(
        path=data_path,
        tokenizer=tokenizer,
        num_chunks=num_chunks,
        max_chunk_tokens=max_chunk_tokens,
    )

    chunk_lists = []
    for i, example_chunks in enumerate(ds.examples):
        if max_docs > 0 and i >= max_docs:
            break
        # Use the first num_chunks chunks (no random window — labels must be stable)
        chunk_lists.append(example_chunks[:num_chunks])

    log.info(f"Loaded {len(chunk_lists)} documents from {data_path}")
    return chunk_lists


def main(args):
    # Load tokenizer for chunking
    log.info(f"Loading tokenizer: {args.backbone_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Build chunk lists using the same pipeline as training
    chunk_lists = load_chunk_lists(
        data_path=args.data_path,
        tokenizer=tokenizer,
        num_chunks=args.num_paragraphs,
        max_chunk_tokens=args.max_chunk_tokens,
        max_docs=args.max_docs,
    )

    if not chunk_lists:
        log.error("No documents loaded. Check --data-path and filtering settings.")
        return

    # Build labeler
    log.info(f"Using teacher model: {args.model}")
    labeler = TeacherLabeler(
        model=args.model,
        max_workers=args.max_workers,
        cache_path=Path(args.cache_path) if args.cache_path else None,
    )

    # Label all documents
    log.info(
        f"Labeling {len(chunk_lists)} documents "
        f"× {args.num_paragraphs*(args.num_paragraphs-1)//2} pairs each"
    )
    labeler.label_dataset(
        chunk_lists=chunk_lists,
        pairs_fn=directed_pairs,
        output_path=Path(args.output_path),
        return_soft=args.soft_labels,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate chunk relation labels using a teacher LLM"
    )

    # Data
    parser.add_argument("--data-path", required=True,
                        help="JSONL corpus (same format as train.py)")
    parser.add_argument("--output-path", required=True,
                        help="Output JSONL path for labels")
    parser.add_argument("--num-paragraphs", type=int, default=8,
                        help="N: chunks per document (must match train_dependency.py)")
    parser.add_argument("--max-chunk-tokens", type=int, default=256,
                        help="T: max tokens per chunk (must match train_dependency.py)")
    parser.add_argument("--max-docs", type=int, default=0,
                        help="Limit to first N docs (0 = all)")

    # Teacher model
    parser.add_argument("--model", default="claude-opus-4-6",
                        help="Anthropic model ID for labeling")
    parser.add_argument("--backbone-model", default="/mnt/raid0hdd1/liang/models/Llama-3.2-1B-Instruct",
                        help="HF tokenizer for chunking (must match training)")
    parser.add_argument("--soft-labels", action="store_true",
                        help="Also request soft probability labels (for KL training)")
    parser.add_argument("--max-workers", type=int, default=8,
                        help="Concurrent API calls")
    parser.add_argument("--cache-path", default=None,
                        help="JSON cache path for API results (avoids re-querying)")
    parser.add_argument("--log-every", type=int, default=10,
                        help="Log progress every N documents")

    main(parser.parse_args())
