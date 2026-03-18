"""
Download and preprocess training documents.

Sources
-------
1. NarrativeQA  (deepmind/narrativeqa)
   ~1,572 unique long documents: books from Project Gutenberg + movie scripts.
   Multiple QA pairs share a document, so we deduplicate by document.id.

2. Wikipedia    (wikimedia/wikipedia, 20231101.en)
   English Wikipedia articles. We take a random subset and filter by length.

Output format
-------------
JSON Lines (.jsonl) — one document per line, each line is a JSON object:

    {"source": "narrativeqa", "doc_id": "abc123", "text": "full cleaned document..."}

The "text" field is the complete document as a single string with natural
paragraph boundaries preserved (blank-line separated).  Chunking into
segments for model input is done at dataset load time by chunking.py,
so the chunk size can be changed without re-downloading.

Output files
------------
    data/narrativeqa.jsonl   — NarrativeQA documents
    data/wikipedia.jsonl     — Wikipedia articles
    data/combined.jsonl      — merged and shuffled

Usage
-----
# Full download:
python download_data.py --out-dir data

# Smaller test run:
python download_data.py --out-dir data --wiki-max-docs 5000 --min-paragraphs 6

# Wikipedia only:
python download_data.py --out-dir data --skip-narrativeqa --wiki-max-docs 20000
"""

import argparse
import json
import logging
import random
import re
from pathlib import Path
from typing import Dict, List

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str, min_para_chars: int = 40) -> str:
    """
    Normalise whitespace and filter noise paragraphs, returning a single string.

    Blank-line boundaries are preserved so the downstream chunking.py can
    re-split the text into paragraphs at training time.

    - Normalise line endings.
    - Collapse 3+ consecutive blank lines → 1 blank line.
    - Strip each paragraph and drop those shorter than min_para_chars.

    Args:
        text:           raw document string
        min_para_chars: minimum character length to keep a paragraph

    Returns:
        Cleaned document string with paragraphs separated by "\\n\\n".
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    paras = [p.strip() for p in text.split("\n\n")]
    paras = [p for p in paras if len(p) >= min_para_chars]
    return "\n\n".join(paras)


def count_paragraphs(text: str, min_para_chars: int = 40) -> int:
    return sum(1 for p in text.split("\n\n") if len(p.strip()) >= min_para_chars)


# ── NarrativeQA ───────────────────────────────────────────────────────────────

def download_narrativeqa(
    out_path: Path,
    min_paragraphs: int = 8,
    min_words: int = 500,
) -> int:
    """
    Download NarrativeQA, deduplicate by document ID, and write to JSONL.

    Returns number of documents written.
    """
    from datasets import load_dataset, concatenate_datasets

    log.info("Loading deepmind/narrativeqa …")
    ds = load_dataset("deepmind/narrativeqa")
    all_rows = concatenate_datasets([ds["train"], ds["validation"], ds["test"]])

    seen_ids: set = set()
    records: List[Dict] = []

    for row in all_rows:
        doc_id = row["document"]["id"]
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)

        raw_text = row["document"]["text"]
        if not raw_text or len(raw_text.split()) < min_words:
            continue

        text = clean_text(raw_text)
        if count_paragraphs(text) < min_paragraphs:
            continue

        records.append({
            "source": "narrativeqa",
            "doc_id": doc_id,
            "text":   text,
        })

    log.info(
        f"NarrativeQA: {len(records)} documents kept "
        f"(from {len(seen_ids)} unique, {len(all_rows)} total rows)"
    )
    _write_jsonl(out_path, records)
    return len(records)


# ── Wikipedia ─────────────────────────────────────────────────────────────────

def download_wikipedia(
    out_path: Path,
    max_docs: int = 50_000,
    min_paragraphs: int = 8,
    min_words: int = 200,
    seed: int = 42,
) -> int:
    """
    Download a random subset of English Wikipedia and write to JSONL.

    Uses streaming to avoid loading all 6 M articles into RAM.
    Buffers 3× max_docs articles (up to 300 k), filters, then samples max_docs.

    Returns number of articles written.
    """
    from datasets import load_dataset

    log.info(f"Loading wikimedia/wikipedia 20231101.en (streaming, capped at {max_docs:,}) …")
    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True,
    )

    BUFFER = min(max_docs * 3, 300_000)
    log.info(f"Buffering up to {BUFFER:,} articles …")

    buffer: List[Dict] = []
    for i, row in enumerate(ds):
        if i >= BUFFER:
            break

        # Prepend the title so the document has a natural opening paragraph.
        raw = row["title"].strip() + "\n\n" + row["text"]
        text = clean_text(raw)

        if len(text.split()) < min_words:
            continue
        if count_paragraphs(text) < min_paragraphs:
            continue

        buffer.append({
            "source": "wikipedia",
            "doc_id": row["id"],
            "title":  row["title"],
            "text":   text,
        })

        if (i + 1) % 10_000 == 0:
            log.info(f"  scanned {i+1:,} articles, kept {len(buffer):,} so far …")

    random.seed(seed)
    random.shuffle(buffer)
    records = buffer[:max_docs]

    log.info(
        f"Wikipedia: {len(records):,} articles selected "
        f"from {len(buffer):,} valid (scanned {BUFFER:,})"
    )
    _write_jsonl(out_path, records)
    return len(records)


# ── I/O ───────────────────────────────────────────────────────────────────────

def _write_jsonl(path: Path, records: List[Dict]) -> None:
    """Write records to a JSON Lines file, one document per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    size_mb = path.stat().st_size / 1e6
    log.info(f"Wrote {len(records):,} documents → {path}  ({size_mb:.1f} MB)")


def _load_jsonl(path: Path) -> List[Dict]:
    """Load a JSON Lines file into a list of dicts."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def combine(paths: List[Path], out_path: Path, seed: int = 42) -> None:
    """Merge multiple JSONL files, shuffle, and write to out_path."""
    all_records: List[Dict] = []
    for p in paths:
        if p.exists():
            recs = _load_jsonl(p)
            all_records.extend(recs)
            log.info(f"  loaded {len(recs):,} docs from {p.name}  (total: {len(all_records):,})")
        else:
            log.warning(f"  {p} not found, skipping")

    random.seed(seed)
    random.shuffle(all_records)
    _write_jsonl(out_path, all_records)
    log.info(f"Combined: {len(all_records):,} documents total → {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nqa_path  = out_dir / "narrativeqa.jsonl"
    wiki_path = out_dir / "wikipedia.jsonl"
    combined  = out_dir / "combined.jsonl"

    if not args.skip_narrativeqa:
        download_narrativeqa(nqa_path, min_paragraphs=args.min_paragraphs)
    else:
        log.info("Skipping NarrativeQA (--skip-narrativeqa)")

    if not args.skip_wikipedia:
        download_wikipedia(
            wiki_path,
            max_docs=args.wiki_max_docs,
            min_paragraphs=args.min_paragraphs,
            seed=args.seed,
        )
    else:
        log.info("Skipping Wikipedia (--skip-wikipedia)")

    existing = [p for p in [nqa_path, wiki_path] if p.exists()]
    if existing:
        combine(existing, combined, seed=args.seed)
        log.info(
            f"\nReady to train:\n"
            f"  python train.py --data-path {combined} --num-paragraphs {args.min_paragraphs}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download NarrativeQA + Wikipedia for training")

    parser.add_argument("--out-dir", default="data",
                        help="Output directory (default: data/)")
    parser.add_argument("--skip-narrativeqa", action="store_true")
    parser.add_argument("--skip-wikipedia", action="store_true")
    parser.add_argument("--wiki-max-docs", type=int, default=50_000,
                        help="Max Wikipedia articles to keep (default: 50 000)")
    parser.add_argument("--min-paragraphs", type=int, default=8,
                        help="Minimum paragraphs per document (default: 8)")
    parser.add_argument("--seed", type=int, default=42)

    main(parser.parse_args())
