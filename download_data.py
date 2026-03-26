"""
Download and preprocess training documents.

Sources
-------
1. NarrativeQA  (deepmind/narrativeqa)
   ~1,572 unique long documents: books from Project Gutenberg + movie scripts.
   Multiple QA pairs share a document, so we deduplicate by document.id.

2. Wikipedia    (wikimedia/wikipedia, 20231101.en)
   English Wikipedia articles. We take a random subset and filter by length.

3. NovelQA  (NovelQA/NovelQA)
   Long-range novel question answering.  1,640 QA pairs from 65 public-domain
   novels (Project Gutenberg), each novel > 50,000 words.  Each QA item has
   a question, 4 answer options (A–D), the correct answer, and evidence
   passage annotations.

   Two output files are produced:
     data/novelqa_docs.jsonl  — the novel texts for dependency pre-training
     data/novelqa_qa.jsonl    — QA pairs (question + options + evidence)
                               used by segment_attention/data/qa_dataset.py

Output format (documents)
--------------------------
JSON Lines (.jsonl) — one document per line:

    {"source": "narrativeqa", "doc_id": "abc123", "text": "full cleaned document..."}

Output format (NovelQA QA pairs)
---------------------------------
    {
        "doc_id":   "novel_title",
        "question": "Who killed ...",
        "options":  {"A": "...", "B": "...", "C": "...", "D": "..."},
        "answer":   "B",
        "evidences": ["passage from the novel...", ...]
    }

Output files
------------
    data/narrativeqa.jsonl     — NarrativeQA documents
    data/wikipedia.jsonl       — Wikipedia articles
    data/novelqa_docs.jsonl    — NovelQA novel texts (doc pre-training)
    data/novelqa_qa.jsonl      — NovelQA QA pairs (QA post-training)
    data/combined.jsonl        — narrativeqa + wikipedia + novelqa_docs merged

Usage
-----
# Full download:
python download_data.py --out-dir data

# NovelQA only:
python download_data.py --out-dir data --skip-narrativeqa --skip-wikipedia

# Smaller test run:
python download_data.py --out-dir data --wiki-max-docs 5000 --min-paragraphs 6
"""

import argparse
import json
import logging
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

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


# ── NovelQA ───────────────────────────────────────────────────────────────────

def download_novelqa(
    docs_path: Path,
    qa_path: Path,
    min_paragraphs: int = 8,
    min_words: int = 500,
) -> tuple:
    """
    Download NovelQA (NovelQA/NovelQA) via huggingface_hub file API.

    The HF datasets library cannot load this dataset (legacy loading script),
    so we download individual files directly:
      - Books/PublicDomain/*.txt  → novel texts for dependency pre-training
      - Data/PublicDomain/*.json  → QA pairs (Question, Options; Answer/Evidence
                                    only available in Demonstration/)
      - bookmeta.json             → book ID ↔ title mapping

    Returns:
        (num_docs, num_qa_pairs)
    """
    from huggingface_hub import hf_hub_download, list_repo_tree

    REPO = "NovelQA/NovelQA"
    log.info("Downloading NovelQA via huggingface_hub file API …")

    try:
        repo_files = [
            f.rfilename for f in list_repo_tree(REPO, repo_type="dataset", recursive=True)
            if hasattr(f, "rfilename")
        ]
    except Exception as exc:
        log.error(f"Failed to list NovelQA/NovelQA: {exc}")
        log.error(
            "If the dataset requires agreement to terms, visit "
            "https://huggingface.co/datasets/NovelQA/NovelQA and accept the license."
        )
        return 0, 0

    book_files = sorted(f for f in repo_files if f.startswith("Books/PublicDomain/") and f.endswith(".txt"))
    qa_files   = sorted(f for f in repo_files if f.startswith("Data/PublicDomain/") and f.endswith(".json"))
    log.info(f"NovelQA: found {len(book_files)} book files, {len(qa_files)} QA files")

    meta_path = hf_hub_download(REPO, "bookmeta.json", repo_type="dataset")
    with open(meta_path, "r", encoding="utf-8") as f:
        bookmeta = json.load(f)

    docs: Dict[str, Dict] = {}
    qa_records: List[Dict] = []

    for bf in book_files:
        bid = Path(bf).stem
        local = hf_hub_download(REPO, bf, repo_type="dataset")
        with open(local, "r", encoding="utf-8") as f:
            raw_text = f.read()

        text = clean_text(raw_text)
        if len(text.split()) < min_words or count_paragraphs(text) < min_paragraphs:
            continue

        title = bookmeta.get(bid, {}).get("title", bid)
        docs[bid] = {"source": "novelqa", "doc_id": bid, "text": text}
        log.debug(f"  {bid}: {title} ({len(text.split())} words)")

    for qf in qa_files:
        bid = Path(qf).stem
        if bid not in docs:
            continue
        local = hf_hub_download(REPO, qf, repo_type="dataset")
        with open(local, "r", encoding="utf-8") as f:
            qa_data = json.load(f)

        for qid, item in qa_data.items():
            question = item.get("Question", "")
            options  = item.get("Options", {})
            answer   = item.get("Answer", "")
            raw_ev   = item.get("Evidences", [])
            evidences = [e.get("Evidence", "") for e in raw_ev if isinstance(e, dict)] if isinstance(raw_ev, list) else []

            if question and options:
                qa_records.append({
                    "doc_id":    bid,
                    "question":  question,
                    "options":   options,
                    "answer":    str(answer),
                    "evidences": [e for e in evidences if e],
                })

    doc_records = list(docs.values())
    log.info(
        f"NovelQA: {len(doc_records)} unique novel documents, "
        f"{len(qa_records)} QA pairs"
    )

    _write_jsonl(docs_path, doc_records)
    _write_jsonl(qa_path, qa_records)
    return len(doc_records), len(qa_records)


# ── NarrativeQA QA pairs ──────────────────────────────────────────────────────

def download_narrativeqa_qa(qa_path: Path) -> int:
    """
    Extract QA pairs from NarrativeQA (docs already in narrativeqa.jsonl).
    Uses the answer texts as evidence markers for chunk retrieval training.

    Returns number of QA pairs written.
    """
    from datasets import load_dataset, concatenate_datasets

    log.info("Extracting NarrativeQA QA pairs …")
    ds = load_dataset("deepmind/narrativeqa")
    all_rows = concatenate_datasets([ds["train"], ds["validation"], ds["test"]])

    qa_records: List[Dict] = []
    for row in all_rows:
        doc_id   = row["document"]["id"]
        question = row["question"]["text"]
        answers  = [a["text"] for a in row["answers"] if a.get("text")]
        if not question or not answers:
            continue
        qa_records.append({
            "doc_id":    doc_id,
            "question":  question,
            "options":   {},          # no multiple-choice — evidence retrieval only
            "answer":    "",
            "evidences": answers,     # answer strings locate relevant chunks
        })

    log.info(f"NarrativeQA QA: {len(qa_records)} pairs")
    _write_jsonl(qa_path, qa_records)
    return len(qa_records)


# ── QuALITY ───────────────────────────────────────────────────────────────────

def download_quality(
    docs_path: Path,
    qa_path: Path,
    min_words: int = 500,
) -> tuple:
    """
    Download QuALITY (emozilla/quality): multiple-choice QA over long articles.
    4 options per question, freely available, ~5 k tokens per article.

    Returns (num_docs, num_qa_pairs).
    """
    import hashlib
    from datasets import load_dataset, concatenate_datasets

    log.info("Loading emozilla/quality …")
    ds = load_dataset("emozilla/quality")
    all_rows = concatenate_datasets(list(ds.values()))
    log.info(f"QuALITY: {len(all_rows)} rows, columns: {all_rows.column_names}")

    docs: Dict[str, Dict] = {}   # doc_id → doc record
    qa_records: List[Dict] = []
    KEYS = ["A", "B", "C", "D"]

    for row in all_rows:
        article = row.get("article", "") or ""
        if not article or len(article.split()) < min_words:
            continue

        # Stable doc_id from article content hash
        doc_id = hashlib.sha256(article[:500].encode()).hexdigest()[:16]

        if doc_id not in docs:
            docs[doc_id] = {
                "source": "quality",
                "doc_id": doc_id,
                "text":   clean_text(article),
            }

        # Question / options / answer
        question = row.get("question", "")
        options  = row.get("options", []) or []
        answer   = row.get("answer",  0)   # 0-indexed int

        if not question or len(options) < 2:
            continue

        # Strip any "A. " prefix that some versions include
        clean_opts = [re.sub(r"^[A-D][.)]\s*", "", str(o)) for o in options]
        # Pad to 4 options
        while len(clean_opts) < 4:
            clean_opts.append("")
        options_dict = {KEYS[k]: clean_opts[k] for k in range(4)}
        answer_letter = KEYS[int(answer)] if 0 <= int(answer) < 4 else "A"

        qa_records.append({
            "doc_id":    doc_id,
            "question":  question,
            "options":   options_dict,
            "answer":    answer_letter,
            "evidences": [],
        })

    doc_records = list(docs.values())
    log.info(f"QuALITY: {len(doc_records)} articles, {len(qa_records)} QA pairs")
    _write_jsonl(docs_path, doc_records)
    _write_jsonl(qa_path, qa_records)
    return len(doc_records), len(qa_records)


# ── QASPER ────────────────────────────────────────────────────────────────────

def download_qasper(
    docs_path: Path,
    qa_path: Path,
    max_docs: int = 10_000,
    min_words: int = 200,
) -> tuple:
    """
    Download HotpotQA (hotpotqa/hotpot_qa, distractor config) as a replacement
    for QASPER. HotpotQA has multi-hop questions with supporting-fact annotations
    that serve as evidence markers for chunk retrieval training.

    Each example contains:
        context:          list of (title, sentences[]) document pairs
        supporting_facts: list of (title, sent_id) pointing to evidence sentences
        question:         multi-hop question
        answer:           short answer string

    We concatenate all context documents into one long text (doc), mark supporting
    sentences as evidences, and output in the same QA format as other sources.

    Returns (num_docs, num_qa_pairs).
    """
    import hashlib
    from datasets import load_dataset, concatenate_datasets

    log.info("Loading hotpotqa/hotpot_qa (distractor) as QASPER replacement …")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    all_rows = concatenate_datasets(list(ds.values()))
    log.info(f"HotpotQA: {len(all_rows)} rows")

    docs: Dict[str, Dict] = {}
    qa_records: List[Dict] = []

    for row in all_rows:
        if len(docs) >= max_docs:
            break

        question = row.get("question", "") or ""
        answer   = row.get("answer",   "") or ""
        context  = row.get("context",  {}) or {}
        sf       = row.get("supporting_facts", {}) or {}

        titles    = context.get("title",     []) or []
        sent_lists = context.get("sentences", []) or []
        sf_titles  = sf.get("title",   []) or []
        sf_sent_ids = sf.get("sent_id", []) or []

        if not question or not titles:
            continue

        # Build full document text: title + sentences for each sub-document
        parts = []
        for title, sents in zip(titles, sent_lists):
            if title:
                parts.append(title)
            parts.extend([s for s in (sents or []) if s and s.strip()])
        full_text = clean_text("\n\n".join(parts))

        if len(full_text.split()) < min_words:
            continue

        doc_id = hashlib.sha256(full_text[:300].encode()).hexdigest()[:16]
        if doc_id not in docs:
            docs[doc_id] = {"source": "hotpotqa", "doc_id": doc_id, "text": full_text}

        # Collect supporting sentences as evidence strings
        evidences: List[str] = []
        sf_index: Dict[str, List[str]] = {}
        for title, sents in zip(titles, sent_lists):
            sf_index[title] = list(sents or [])
        for sf_title, sf_sid in zip(sf_titles, sf_sent_ids):
            sents = sf_index.get(sf_title, [])
            if sf_sid < len(sents) and sents[sf_sid].strip():
                evidences.append(sents[sf_sid].strip())

        qa_records.append({
            "doc_id":    doc_id,
            "question":  question,
            "options":   {},
            "answer":    "",
            "evidences": list(dict.fromkeys(evidences)),
        })

    doc_records = list(docs.values())
    log.info(f"HotpotQA: {len(doc_records)} docs, {len(qa_records)} QA pairs")
    _write_jsonl(docs_path, doc_records)
    _write_jsonl(qa_path, qa_records)
    return len(doc_records), len(qa_records)


# ── MuSiQue ───────────────────────────────────────────────────────────────────

def download_musique(
    docs_path: Path,
    qa_path: Path,
    max_docs: int = 20_000,
    min_words: int = 100,
) -> tuple:
    """
    Download MuSiQue from Google Drive (StonyBrookNLP/musique): multi-hop QA
    with paragraph-level supporting-fact annotations.

    Each example has a list of paragraphs, each tagged is_supporting=True/False.
    Supporting paragraphs become evidence markers — ideal for chunk retrieval
    supervision.

    Returns (num_docs, num_qa_pairs).
    """
    import hashlib
    import tempfile
    import zipfile

    try:
        import gdown
    except ImportError:
        raise ImportError("gdown is required for MuSiQue download: pip install gdown")

    GDRIVE_ID = "1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"
    log.info("Downloading MuSiQue from Google Drive (StonyBrookNLP/musique) …")

    with tempfile.TemporaryDirectory() as tmp_dir:
        zip_path = Path(tmp_dir) / "musique_v1.0.zip"
        gdown.download(id=GDRIVE_ID, output=str(zip_path), quiet=False)

        if not zip_path.exists():
            log.error("MuSiQue download failed — zip file not created.")
            return 0, 0

        log.info(f"Extracting {zip_path} …")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)

        # Find JSONL data files (train + dev)
        jsonl_files = sorted(Path(tmp_dir).rglob("musique_ans_v1.0_*.jsonl"))
        if not jsonl_files:
            # Fallback: look for any .jsonl files
            jsonl_files = sorted(Path(tmp_dir).rglob("*.jsonl"))
        if not jsonl_files:
            log.error(f"No JSONL files found after extraction in {tmp_dir}")
            return 0, 0

        all_rows: List[Dict] = []
        for jf in jsonl_files:
            log.info(f"  reading {jf.name} …")
            with open(jf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        all_rows.append(json.loads(line))

    log.info(f"MuSiQue: {len(all_rows)} rows loaded from {len(jsonl_files)} files")

    docs: Dict[str, Dict] = {}
    qa_records: List[Dict] = []

    for row in all_rows:
        if len(docs) >= max_docs:
            break
        if not row.get("answerable", True):
            continue

        question   = row.get("input", "") or row.get("question", "") or ""
        answer     = row.get("answer", "") or ""
        paragraphs = row.get("paragraphs", []) or []
        if not question or not paragraphs:
            continue

        # Build full document from all paragraphs; mark supporting ones
        para_texts: List[str] = []
        evidences:  List[str] = []
        for para in paragraphs:
            text = (para.get("paragraph_text") or "").strip()
            if not text:
                continue
            title = (para.get("title") or "").strip()
            full  = f"{title}\n{text}" if title else text
            para_texts.append(full)
            if para.get("is_supporting", False):
                evidences.append(text)

        full_text = clean_text("\n\n".join(para_texts))
        if len(full_text.split()) < min_words:
            continue

        doc_id = hashlib.sha256(full_text[:300].encode()).hexdigest()[:16]
        if doc_id not in docs:
            docs[doc_id] = {"source": "musique", "doc_id": doc_id, "text": full_text}

        qa_records.append({
            "doc_id":    doc_id,
            "question":  question,
            "options":   {},
            "answer":    answer,
            "evidences": list(dict.fromkeys(evidences)),
        })

    doc_records = list(docs.values())
    log.info(f"MuSiQue: {len(doc_records)} docs, {len(qa_records)} QA pairs")
    _write_jsonl(docs_path, doc_records)
    _write_jsonl(qa_path, qa_records)
    return len(doc_records), len(qa_records)


# ── LongBench ─────────────────────────────────────────────────────────────────

# Subtasks that are QA (not summarisation / code / classification)
_LONGBENCH_QA_TASKS = {
    "hotpotqa", "2wikimqa", "musique",          # multi-hop
    "narrativeqa",                               # long narrative
    "qasper",                                    # scientific paper QA
    "multifieldqa_en",                           # multi-field QA (English only)
}


def download_longbench(
    docs_path: Path,
    qa_path: Path,
    tasks: Optional[List[str]] = None,
) -> tuple:
    """
    Download LongBench (THUDM/LongBench) by fetching raw JSONL files directly
    from the HuggingFace Hub — bypasses the incompatible loading script.

    Each task file is a JSONL where each row has:
        input:   question string
        context: long document string
        answers: list of valid answer strings

    Used as evaluation-only (held-out test set).

    Returns (num_docs, num_qa_pairs).
    """
    import hashlib
    from huggingface_hub import hf_hub_download

    qa_tasks = list(tasks) if tasks else sorted(_LONGBENCH_QA_TASKS)
    log.info(f"Downloading LongBench raw files for tasks: {qa_tasks}")

    docs: Dict[str, Dict] = {}
    qa_records: List[Dict] = []

    for task in qa_tasks:
        filename = f"data/{task}.jsonl"
        try:
            local_path = hf_hub_download(
                repo_id="THUDM/LongBench",
                filename=filename,
                repo_type="dataset",
            )
        except Exception as exc:
            log.warning(f"  Could not download {filename}: {exc}")
            continue

        rows_loaded = 0
        with open(local_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)

                context  = (row.get("context") or "").strip()
                question = (row.get("input")   or "").strip()
                answers  = row.get("answers")  or []
                if isinstance(answers, str):
                    answers = [answers]
                if not context or not question:
                    continue

                doc_id = hashlib.sha256(context[:300].encode()).hexdigest()[:16]
                if doc_id not in docs:
                    docs[doc_id] = {
                        "source": f"longbench_{task}",
                        "doc_id": doc_id,
                        "text":   clean_text(context),
                    }

                qa_records.append({
                    "doc_id":    doc_id,
                    "question":  question,
                    "options":   {},
                    "answer":    answers[0] if answers else "",
                    "evidences": answers,
                })
                rows_loaded += 1

        log.info(f"  {task}: {rows_loaded} rows")

    doc_records = list(docs.values())
    log.info(f"LongBench: {len(doc_records)} docs, {len(qa_records)} QA pairs")
    _write_jsonl(docs_path, doc_records)
    _write_jsonl(qa_path, qa_records)
    return len(doc_records), len(qa_records)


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

    nqa_path          = out_dir / "narrativeqa.jsonl"
    wiki_path         = out_dir / "wikipedia.jsonl"
    novelqa_docs      = out_dir / "novelqa_docs.jsonl"
    novelqa_qa        = out_dir / "novelqa_qa.jsonl"
    narrativeqa_qa    = out_dir / "narrativeqa_qa.jsonl"
    quality_docs      = out_dir / "quality_docs.jsonl"
    quality_qa        = out_dir / "quality_qa.jsonl"
    qasper_docs       = out_dir / "qasper_docs.jsonl"
    qasper_qa         = out_dir / "qasper_qa.jsonl"
    musique_docs      = out_dir / "musique_docs.jsonl"
    musique_qa        = out_dir / "musique_qa.jsonl"
    longbench_docs    = out_dir / "longbench_docs.jsonl"
    longbench_qa      = out_dir / "longbench_qa.jsonl"
    combined          = out_dir / "combined.jsonl"
    combined_qa       = out_dir / "combined_qa.jsonl"

    if not args.skip_narrativeqa:
        download_narrativeqa(nqa_path, min_paragraphs=args.min_paragraphs)
    else:
        log.info("Skipping NarrativeQA docs (--skip-narrativeqa)")

    if not args.skip_wikipedia:
        download_wikipedia(
            wiki_path,
            max_docs=args.wiki_max_docs,
            min_paragraphs=args.min_paragraphs,
            seed=args.seed,
        )
    else:
        log.info("Skipping Wikipedia (--skip-wikipedia)")

    if not args.skip_novelqa:
        download_novelqa(novelqa_docs, novelqa_qa, min_paragraphs=args.min_paragraphs)
    else:
        log.info("Skipping NovelQA (--skip-novelqa)")

    if not args.skip_qa:
        if nqa_path.exists():
            download_narrativeqa_qa(narrativeqa_qa)
        download_quality(quality_docs, quality_qa)
        download_qasper(qasper_docs, qasper_qa)
        download_musique(musique_docs, musique_qa)
        download_longbench(longbench_docs, longbench_qa)
    else:
        log.info("Skipping QA datasets (--skip-qa)")

    # Combine document corpora for dependency pre-training
    doc_sources = [p for p in [
        nqa_path, wiki_path, novelqa_docs, quality_docs,
        qasper_docs, musique_docs,
    ] if p.exists()]
    if doc_sources:
        combine(doc_sources, combined, seed=args.seed)

    # Combine all QA pairs for post-training
    qa_sources = [p for p in [
        novelqa_qa, narrativeqa_qa, quality_qa, qasper_qa,
        musique_qa,
    ] if p.exists()]
    if qa_sources:
        combine(qa_sources, combined_qa, seed=args.seed)

    # LongBench is evaluation-only — report but don't mix into training
    if longbench_qa.exists():
        log.info(
            f"\nLongBench test set ready (evaluation only — do NOT use for training):\n"
            f"  python evaluate.py \\\n"
            f"      --checkpoint /mnt/raid0hdd1/liang/trained_model/dep_model_qa.pt \\\n"
            f"      --qa-path {longbench_qa} \\\n"
            f"      --qa-docs-path {longbench_docs}"
        )

    if doc_sources or qa_sources:
        log.info(
            f"\nReady to train:\n"
            f"  python train_dependency.py \\\n"
            f"      --data-path {combined} \\\n"
            f"      --qa-path {combined_qa} \\\n"
            f"      --qa-docs-path {combined} \\\n"
            f"      --num-paragraphs {args.min_paragraphs}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download NarrativeQA + Wikipedia for training")

    parser.add_argument("--out-dir", default="data",
                        help="Output directory (default: data/)")
    parser.add_argument("--skip-narrativeqa", action="store_true")
    parser.add_argument("--skip-wikipedia", action="store_true")
    parser.add_argument("--skip-novelqa", action="store_true")
    parser.add_argument("--skip-qa", action="store_true",
                        help="Skip QA datasets (NarrativeQA-QA, QuALITY, QASPER)")
    parser.add_argument("--wiki-max-docs", type=int, default=50_000,
                        help="Max Wikipedia articles to keep (default: 50 000)")
    parser.add_argument("--min-paragraphs", type=int, default=8,
                        help="Minimum paragraphs per document (default: 8)")
    parser.add_argument("--seed", type=int, default=42)

    main(parser.parse_args())
