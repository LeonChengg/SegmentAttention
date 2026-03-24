"""
TeacherLabeler: use a large LLM to generate relation labels for chunk pairs.

Supported providers
-------------------
The provider is auto-detected from the model name:

  Model prefix      Provider    Credential
  ──────────────    ────────    ──────────────────────────────
  "gpt-"            OpenAI      OPENAI_API_KEY env var
  "claude-"         Anthropic   ANTHROPIC_API_KEY env var
  anything else     Local HF    HuggingFace model on local GPU

Examples:
    TeacherLabeler(model="claude-opus-4-6")                        # Anthropic API
    TeacherLabeler(model="gpt-5-mini")                             # OpenAI API
    TeacherLabeler(model="meta-llama/Llama-3-70B-Instruct")        # local GPU (fp16)
    TeacherLabeler(model="meta-llama/Llama-3-70B-Instruct",
                   load_in_4bit=True)                              # local GPU (4-bit)

Local model notes
-----------------
* The model is loaded once at construction and reused for all pairs.
* `device_map="auto"` distributes across all visible GPUs automatically.
* 4-bit quantization (~40 GB → ~20 GB for 70B) requires `bitsandbytes`:
      pip install bitsandbytes
* For local models, soft labels are derived from the logits of the first
  generated token (tokens "0", "1", "2") rather than by asking for JSON —
  this is more reliable and costs no extra inference pass.
* max_workers is automatically set to 1 for local models (GPU serialises
  generation; threading would cause CUDA OOM errors).

Label schema
------------
For each directed pair (chunk_j, chunk_i) where j < i in document order:

    0 = independent  — the two chunks cover different topics; no dependency
    1 = entail       — the chunks strongly overlap in content; one implies the other
    2 = prerequisite — chunk j must be understood before chunk i makes sense
                       (chunk j is a prerequisite for chunk i)

Soft labels (for KL training)
------------------------------
When `return_soft=True` the labeler also returns a probability distribution [3]
over the three classes.  For API models this is obtained by prompting for JSON;
for local models it is read directly from the first-token logits — one forward
pass yields both the hard label and the distribution.
"""

import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


def _detect_provider(model: str) -> str:
    """
    Detect provider from model name.
      "gpt-*"    → openai
      "claude-*" → anthropic
      else       → local  (HuggingFace model loaded on local GPU)
    """
    m = model.lower()
    if m.startswith("gpt-"):
        return "openai"
    if m.startswith("claude-"):
        return "anthropic"
    return "local"

# Relation class names for prompts and logging
RELATION_NAMES = {0: "independent", 1: "entail", 2: "prerequisite"}


def _hash_text(text: str) -> str:
    """Stable hash for a text string used as cache key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class TeacherLabeler:
    """
    Query a large LLM to label chunk-pair relations.

    Provider is auto-detected from the model name (see module docstring).

    Args:
        model:        Model ID — Anthropic, OpenAI, or any HuggingFace path/name.
        max_workers:  Thread-pool size for API calls.  Forced to 1 for local models.
        cache_path:   Optional JSON file for persistent result caching.
        max_retries:  API retries before defaulting to label 0.
        retry_delay:  Seconds between retries.
        load_in_4bit: Load local model in 4-bit (requires bitsandbytes).
        load_in_8bit: Load local model in 8-bit (requires bitsandbytes).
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
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
    ):
        self.model = model
        self.provider = _detect_provider(model)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._sample_print_remaining = 3   # print first 3 live API calls as samples

        # Local models run sequentially on GPU — threading gains nothing
        self.max_workers = 1 if self.provider == "local" else max_workers

        if self.provider == "openai":
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            except ImportError as e:
                raise ImportError(
                    "The 'openai' package is required for GPT models.\n"
                    "Install it with: pip install openai"
                ) from e
            log.info(f"TeacherLabeler: using OpenAI model '{model}'")

        elif self.provider == "anthropic":
            try:
                import anthropic
                self._client = anthropic.Anthropic()
            except ImportError as e:
                raise ImportError(
                    "The 'anthropic' package is required for Claude models.\n"
                    "Install it with: pip install anthropic"
                ) from e
            log.info(f"TeacherLabeler: using Anthropic model '{model}'")

        else:  # local HuggingFace model
            self._load_local_model(model, load_in_4bit, load_in_8bit)

        # Load persistent cache from disk (or start empty)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._cache: Dict[str, int] = {}
        self._soft_cache: Dict[str, List[float]] = {}
        self._cache_lock = threading.Lock()  # protects both dicts and disk writes
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, "r") as f:
                saved = json.load(f)
            self._cache = saved.get("hard", {})
            self._soft_cache = saved.get("soft", {})
            log.info(f"Loaded {len(self._cache)} cached labels from {self.cache_path}")

    # ── Low-level API calls ───────────────────────────────────────────────────

    def _maybe_print_sample(self, messages: list, response) -> None:
        with self._cache_lock:
            if self._sample_print_remaining <= 0:
                return
            if response is None:
                # First call: print input and decrement counter
                self._sample_print_remaining -= 1
                print("\n--- GPT sample input ---")
                for m in messages:
                    print(f"[{m['role']}] {m['content'][:300]}")
            else:
                # Second call: print output
                print(f"--- GPT output: {response!r}\n", flush=True)

    def _build_user_message(self, para_a: str, para_b: str) -> str:
        """Construct the user turn for a single pair query."""
        return (
            f"PARAGRAPH A (earlier in document):\n{para_a.strip()}\n\n"
            f"PARAGRAPH B (later in document):\n{para_b.strip()}\n\n"
            "Relation:"
        )

    # ── Local model setup ─────────────────────────────────────────────────────

    def _load_local_model(self, model_name: str, load_in_4bit: bool, load_in_8bit: bool):
        """Load a HuggingFace causal LM onto the local GPU(s)."""
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        except ImportError as e:
            raise ImportError(
                "transformers and torch are required for local models.\n"
                "Install with: pip install transformers torch"
            ) from e

        log.info(f"TeacherLabeler: loading local model '{model_name}' …")

        self._local_tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True
        )
        if self._local_tokenizer.pad_token is None:
            self._local_tokenizer.pad_token = self._local_tokenizer.eos_token

        # Quantization config (requires bitsandbytes)
        quant_cfg = None
        if load_in_4bit or load_in_8bit:
            try:
                quant_cfg = BitsAndBytesConfig(
                    load_in_4bit=load_in_4bit,
                    load_in_8bit=load_in_8bit,
                )
            except Exception as e:
                raise ImportError(
                    "bitsandbytes is required for 4-bit/8-bit quantization.\n"
                    "Install with: pip install bitsandbytes"
                ) from e

        self._local_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",           # spreads across all visible GPUs
            torch_dtype=torch.float16,   # ignored when quantizing
            quantization_config=quant_cfg,
        )
        self._local_model.eval()

        # Pre-compute token IDs for "0", "1", "2" (used for soft labels)
        self._class_token_ids = [
            self._local_tokenizer.encode(str(k), add_special_tokens=False)[-1]
            for k in range(3)
        ]
        bits = "4-bit" if load_in_4bit else ("8-bit" if load_in_8bit else "fp16")
        log.info(f"Local model loaded ({bits}, device_map=auto)")

    def _get_local_label_and_probs(self, para_a: str, para_b: str) -> Tuple[int, List[float]]:
        """
        Single forward pass through the local model.

        Returns both the hard label (argmax of class-token logits) and the soft
        probability distribution [P(0), P(1), P(2)] — at no extra cost compared
        to generating just the hard label.

        The soft distribution is derived from the logits of the first generated
        token, restricted to the three class tokens ("0", "1", "2") and then
        softmaxed.  This is more reliable than asking the model to output JSON.
        """
        import torch

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user",   "content": self._build_user_message(para_a, para_b)},
        ]
        prompt_ids = self._local_tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self._local_model.device)

        with torch.no_grad():
            out = self._local_model.generate(
                prompt_ids,
                max_new_tokens=4,        # "0" / "1" / "2" fits in 1-2 tokens
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self._local_tokenizer.pad_token_id,
            )

        # ── Soft label from first-token class logits ──────────────────────────
        first_token_logits = out.scores[0][0]  # [vocab_size]
        class_logits = first_token_logits[self._class_token_ids]  # [3]
        probs = torch.softmax(class_logits, dim=0).tolist()

        # ── Hard label from generated text ────────────────────────────────────
        gen_ids = out.sequences[0, prompt_ids.shape[1]:]
        gen_text = self._local_tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        match = re.search(r"[012]", gen_text)
        hard = int(match.group()) if match else int(class_logits.argmax().item())

        return hard, probs

    # ── API dispatch ──────────────────────────────────────────────────────────

    def _call_api(self, system: str, user: str, max_tokens: int = 8) -> str:
        """Dispatch to the provider-specific API call."""
        if self.provider == "openai":
            return self._call_openai(system, user, max_tokens=max_tokens)
        if self.provider == "local":
            # Should not be called directly for local — use _get_local_label_and_probs
            raise RuntimeError("Use _get_local_label_and_probs for local models.")
        return self._call_anthropic(system, user, max_tokens=max_tokens)

    def _call_anthropic(self, system: str, user: str, max_tokens: int = 8) -> str:
        import anthropic
        for attempt in range(self.max_retries):
            try:
                msg = self._client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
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
                log.warning(f"Anthropic API error (attempt {attempt+1}): {exc}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return "0"
        return "0"

    def _call_openai(self, system: str, user: str, max_tokens: int = 32) -> str:
        import openai
        for attempt in range(self.max_retries):
            try:
                # Newer models (o-series, gpt-5-*) sometimes ignore the system
                # role and return empty content.  On the first attempt use the
                # standard system+user split; on retries fall back to embedding
                # the instructions directly in the user message.
                if attempt == 0:
                    messages = [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ]
                else:
                    # Merge system into user — works on all models
                    messages = [
                        {"role": "user", "content": f"{system}\n\n{user}"},
                    ]

                self._maybe_print_sample(messages, response=None)  # print input first
                resp = self._client.chat.completions.create(
                    model=self.model,
                    max_completion_tokens=max_tokens,
                    messages=messages,
                )
                choice  = resp.choices[0]
                content = choice.message.content  # may be None for reasoning models

                if content is None:
                    refusal = getattr(choice.message, "refusal", None)
                    log.warning(
                        f"OpenAI returned None content "
                        f"(finish_reason={choice.finish_reason!r}, "
                        f"refusal={refusal!r}); retrying with merged prompt."
                    )
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay)
                        continue
                    return "0"

                content = content.strip()
                if not content:
                    raise RuntimeError(
                        f"OpenAI returned empty content "
                        f"(finish_reason={choice.finish_reason!r}). "
                        f"Check max_tokens or model availability and rerun."
                    )

                self._maybe_print_sample(messages, response=content)  # print output
                return content

            except openai.RateLimitError:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    log.warning("Rate limit hit after retries; defaulting to 0.")
                    return "0"
            except Exception as exc:
                log.warning(f"OpenAI API error (attempt {attempt+1}): {exc}")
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
            if isinstance(obj, dict):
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

        if self.provider == "local":
            # Single forward pass gives both hard label and soft probs
            with self._cache_lock:
                already_cached = cache_key in self._cache
            if not already_cached:
                hard, probs = self._get_local_label_and_probs(para_a, para_b)
                with self._cache_lock:
                    self._cache[cache_key] = hard
                    self._soft_cache[cache_key] = probs
                    self._save_cache()
            with self._cache_lock:
                label = self._cache[cache_key]
                soft  = self._soft_cache[cache_key]
            if not return_soft:
                return label
            return label, soft

        # ── API providers (Anthropic / OpenAI) ───────────────────────────────
        with self._cache_lock:
            hard_cached = cache_key in self._cache
        if not hard_cached:
            # API call outside the lock — I/O should not block other threads
            user     = self._build_user_message(para_a, para_b)
            response = self._call_api(self.SYSTEM_PROMPT, user, max_tokens=1024)
            hard_val = self._parse_hard(response)
            with self._cache_lock:
                self._cache[cache_key] = hard_val
                self._save_cache()

        with self._cache_lock:
            label = self._cache[cache_key]

        if not return_soft:
            return label

        with self._cache_lock:
            soft_cached = cache_key in self._soft_cache
        if not soft_cached:
            user     = self._build_user_message(para_a, para_b)
            response = self._call_api(self.SOFT_SYSTEM_PROMPT, user, max_tokens=1024)
            soft_val = self._parse_soft(response)
            with self._cache_lock:
                self._soft_cache[cache_key] = soft_val
                self._save_cache()

        with self._cache_lock:
            soft = self._soft_cache[cache_key]

        return label, soft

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
        """Persist cache to disk.  Must be called while holding self._cache_lock."""
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Take a shallow copy so json.dump iterates a stable snapshot
        snapshot = {"hard": dict(self._cache), "soft": dict(self._soft_cache)}
        with open(self.cache_path, "w") as f:
            json.dump(snapshot, f)
