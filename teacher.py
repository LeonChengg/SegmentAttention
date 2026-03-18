"""
TeacherLabeler: use a large LLM (Claude) to generate relation labels for chunk pairs.

Label schema
------------
For each directed pair (chunk_j, chunk_i) where j < i in document order:

    0 = independent  — the two chunks cover different topics; no dependency
    1 = entail       — the chunks strongly overlap in content; one implies the other
    2 = prerequisite — chunk j must be understood before chunk i makes sense
                       (chunk j is a prerequisite for chunk i)

Usage
-----
    from teacher import TeacherLabeler
    from segment_attention.tasks.chunk_relation import directed_pairs

    labeler = TeacherLabeler(model="claude-opus-4-6", cache_path="cache/labels.json")
    chunks = ["Intro paragraph...", "Background section...", "Methods..."]
    pairs  = directed_pairs(len(chunks))
    labels = labeler.label_document(chunks, pairs)
    # labels: list of ints, one per pair in directed_pairs order

Soft labels (for KL training)
------------------------------
When `return_soft=True`, the labeler returns a list of [3] float arrays
(probability distributions over classes) in addition to the hard label.
This is achieved by asking the model to give confidence scores.

Caching
-------
Results are persisted to a JSON file keyed by (para_i_hash, para_j_hash) so
repeated calls skip the API. The cache is updated incrementally after each call.

Concurrency
-----------
`label_document()` uses a ThreadPoolExecutor to issue multiple API calls in
parallel. Set `max_workers` according to your API rate limits.
"""

import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# Relation class names for prompts and logging
RELATION_NAMES = {0: "independent", 1: "entail", 2: "prerequisite"}


def _hash_text(text: str) -> str:
    """Stable hash for a text string used as cache key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class TeacherLabeler:
    """
    Query a large LLM (Claude via Anthropic SDK) to label chunk-pair relations.

    Args:
        model:       Anthropic model ID, e.g. "claude-opus-4-6"
        max_workers: thread-pool size for concurrent API calls
        cache_path:  optional path to a JSON file for persistent caching
        max_retries: number of retries on API errors before giving up (returns 0)
        retry_delay: seconds between retries
    """

    SYSTEM_PROMPT = (
        "You classify the dependency relation between two consecutive paragraphs "
        "from a long document.\n\n"
        "Categories:\n"
        "  0 = independent  — the paragraphs are unrelated; neither depends on the other\n"
        "  1 = entail       — the paragraphs strongly overlap; reading one implies "
        "understanding of the other\n"
        "  2 = prerequisite — PARAGRAPH A must be understood before PARAGRAPH B makes sense "
        "(A is a prerequisite for B)\n\n"
        "Respond with ONLY the digit 0, 1, or 2. Do not add any explanation."
    )

    SOFT_SYSTEM_PROMPT = (
        "You classify the dependency relation between two consecutive paragraphs "
        "from a long document.\n\n"
        "Categories:\n"
        "  0 = independent  — the paragraphs are unrelated; neither depends on the other\n"
        "  1 = entail       — the paragraphs strongly overlap; reading one implies "
        "understanding of the other\n"
        "  2 = prerequisite — PARAGRAPH A must be understood before PARAGRAPH B makes sense "
        "(A is a prerequisite for B)\n\n"
        "Respond with ONLY a JSON object with key \"probs\" and a list of three "
        "probabilities [P(independent), P(entail), P(prerequisite)] that sum to 1.0.\n"
        "Example: {\"probs\": [0.7, 0.1, 0.2]}"
    )

    def __init__(
        self,
        model: str = "claude-opus-4-6",
        max_workers: int = 8,
        cache_path: Optional[Path] = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        try:
            import anthropic
            self._client = anthropic.Anthropic()
        except ImportError as e:
            raise ImportError(
                "The 'anthropic' package is required for TeacherLabeler.\n"
                "Install it with: pip install anthropic"
            ) from e

        self.model = model
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Load persistent cache from disk (or start empty)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._cache: Dict[str, int] = {}
        self._soft_cache: Dict[str, List[float]] = {}
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, "r") as f:
                saved = json.load(f)
            self._cache = saved.get("hard", {})
            self._soft_cache = saved.get("soft", {})
            log.info(f"Loaded {len(self._cache)} cached labels from {self.cache_path}")

    # ── Low-level API calls ───────────────────────────────────────────────────

    def _build_user_message(self, para_a: str, para_b: str) -> str:
        """Construct the user turn for a single pair query."""
        return (
            f"PARAGRAPH A (earlier in document):\n{para_a.strip()}\n\n"
            f"PARAGRAPH B (later in document):\n{para_b.strip()}\n\n"
            "Relation:"
        )

    def _call_api(self, system: str, user: str) -> str:
        """Send one API request and return the raw response text."""
        import anthropic

        for attempt in range(self.max_retries):
            try:
                msg = self._client.messages.create(
                    model=self.model,
                    max_tokens=32,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                return msg.content[0].text.strip()
            except anthropic.RateLimitError:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    log.warning("Rate limit hit after retries; defaulting to 0.")
                    return "0"
            except Exception as exc:
                log.warning(f"API error (attempt {attempt+1}): {exc}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return "0"
        return "0"

    def _parse_hard(self, response: str) -> int:
        """Extract the first digit (0/1/2) from the model response."""
        match = re.search(r"[012]", response)
        if match:
            return int(match.group())
        log.warning(f"Could not parse label from response: {response!r}; defaulting to 0")
        return 0

    def _parse_soft(self, response: str) -> List[float]:
        """Parse a JSON probability distribution from the model response."""
        try:
            obj = json.loads(response)
            probs = obj.get("probs", [])
            if len(probs) == 3:
                total = sum(probs)
                if total > 0:
                    return [p / total for p in probs]
        except (json.JSONDecodeError, TypeError):
            pass
        # Try extracting three floats with regex as fallback
        nums = re.findall(r"0\.\d+", response)
        if len(nums) >= 3:
            probs = [float(n) for n in nums[:3]]
            total = sum(probs)
            if total > 0:
                return [p / total for p in probs]
        log.warning(f"Could not parse soft labels from: {response!r}; using uniform.")
        return [1 / 3, 1 / 3, 1 / 3]

    # ── Single-pair labeling ──────────────────────────────────────────────────

    def label_pair(
        self,
        para_a: str,
        para_b: str,
        return_soft: bool = False,
    ) -> int | Tuple[int, List[float]]:
        """
        Label one directed pair (para_a earlier, para_b later).

        Checks cache first; queries API on miss; updates cache.

        Args:
            para_a:      earlier chunk text
            para_b:      later chunk text
            return_soft: if True, also query for soft probability labels

        Returns:
            label: int in {0, 1, 2}
            — or —
            (label, probs): (int, [float, float, float]) when return_soft=True
        """
        cache_key = f"{_hash_text(para_a)}_{_hash_text(para_b)}"

        # Hard label
        if cache_key not in self._cache:
            user = self._build_user_message(para_a, para_b)
            response = self._call_api(self.SYSTEM_PROMPT, user)
            self._cache[cache_key] = self._parse_hard(response)
            self._save_cache()

        label = self._cache[cache_key]

        if not return_soft:
            return label

        # Soft labels
        if cache_key not in self._soft_cache:
            user = self._build_user_message(para_a, para_b)
            response = self._call_api(self.SOFT_SYSTEM_PROMPT, user)
            self._soft_cache[cache_key] = self._parse_soft(response)
            self._save_cache()

        return label, self._soft_cache[cache_key]

    # ── Document-level batching ───────────────────────────────────────────────

    def label_document(
        self,
        chunks: List[str],
        pairs: List[Tuple[int, int]],
        return_soft: bool = False,
    ) -> List[int] | Tuple[List[int], List[List[float]]]:
        """
        Label all pairs for one document using a thread pool.

        Args:
            chunks:      ordered list of chunk texts (original document order)
            pairs:       list of (i, j) from directed_pairs(N)
            return_soft: if True, also return soft label distributions

        Returns:
            labels: list of int, one per pair in the same order as `pairs`
            — or —
            (labels, soft): when return_soft=True
        """
        results: Dict[int, int] = {}
        soft_results: Dict[int, List[float]] = {}

        def _label_one(k: int, i: int, j: int):
            out = self.label_pair(chunks[j], chunks[i], return_soft=return_soft)
            if return_soft:
                return k, out[0], out[1]
            return k, out, None

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(_label_one, k, i, j): k
                for k, (i, j) in enumerate(pairs)
            }
            for future in as_completed(futures):
                k, label, soft = future.result()
                results[k] = label
                if soft is not None:
                    soft_results[k] = soft

        labels = [results[k] for k in range(len(pairs))]
        if return_soft:
            soft_labels = [soft_results[k] for k in range(len(pairs))]
            return labels, soft_labels
        return labels

    # ── Dataset-level labeling ────────────────────────────────────────────────

    def label_dataset(
        self,
        chunk_lists: List[List[str]],
        pairs_fn,
        output_path: Path,
        return_soft: bool = False,
        log_every: int = 10,
    ) -> None:
        """
        Label every document in a list of chunk lists and write to a JSONL file.

        Output JSONL format (one line per document):
            {
                "doc_idx": 0,
                "num_chunks": 8,
                "pairs": [[1,0], [2,0], ...],
                "labels": [0, 2, 1, ...],
                "soft_labels": [[0.8, 0.1, 0.1], ...]  (if return_soft)
            }

        Args:
            chunk_lists: list of ordered chunk lists, one per document
            pairs_fn:    callable that takes N and returns list[(i,j)],
                         e.g. directed_pairs from chunk_relation.py
            output_path: where to write the JSONL
            return_soft: also request soft label distributions
            log_every:   log progress every N documents
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as out_f:
            for doc_idx, chunks in enumerate(chunk_lists):
                pairs = pairs_fn(len(chunks))
                result = self.label_document(chunks, pairs, return_soft=return_soft)

                if return_soft:
                    labels, soft_labels = result
                    record = {
                        "doc_idx": doc_idx,
                        "num_chunks": len(chunks),
                        "pairs": [list(p) for p in pairs],
                        "labels": labels,
                        "soft_labels": soft_labels,
                    }
                else:
                    labels = result
                    record = {
                        "doc_idx": doc_idx,
                        "num_chunks": len(chunks),
                        "pairs": [list(p) for p in pairs],
                        "labels": labels,
                    }

                out_f.write(json.dumps(record) + "\n")
                out_f.flush()  # write incrementally in case of interruption

                if (doc_idx + 1) % log_every == 0:
                    log.info(f"Labeled {doc_idx + 1}/{len(chunk_lists)} documents")

        log.info(f"Labels saved to {output_path}")

    # ── Cache persistence ─────────────────────────────────────────────────────

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w") as f:
            json.dump({"hard": self._cache, "soft": self._soft_cache}, f)
