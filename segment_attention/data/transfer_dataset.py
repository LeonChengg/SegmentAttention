"""Transfer datasets and collate utilities for cross-task evaluation."""

from __future__ import annotations

import logging
from typing import Any, cast

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from ..chunking import pack_paragraphs_into_chunks, split_into_paragraphs
from ..config import ModelConfig

log = logging.getLogger(__name__)


def token_f1(pred: str, gold: str) -> float:
    """Token-level F1 for free-form QA answers."""
    p = pred.lower().split()
    g = gold.lower().split()
    if not p or not g:
        return 0.0
    p_count: dict[str, int] = {}
    g_count: dict[str, int] = {}
    for tok in p:
        p_count[tok] = p_count.get(tok, 0) + 1
    for tok in g:
        g_count[tok] = g_count.get(tok, 0) + 1
    overlap = sum(min(p_count.get(tok, 0), g_count.get(tok, 0)) for tok in p_count)
    if overlap == 0:
        return 0.0
    precision = overlap / max(1, len(p))
    recall = overlap / max(1, len(g))
    return 2.0 * precision * recall / max(1e-8, precision + recall)


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        return "\n\n".join(_flatten_text(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return "\n\n".join(_flatten_text(v) for v in value)
    return str(value)


def _safe_load_dataset(candidates: list[tuple[str, str | None, str]]) -> Any | None:
    for path, cfg, split in candidates:
        try:
            if cfg is None:
                return load_dataset(path, split=split)
            return load_dataset(path, cfg, split=split)
        except Exception as exc:
            log.warning(f"Failed loading {path} ({cfg}, split={split}): {exc}")
    return None


class TransferDataset(Dataset[dict[str, object]]):
    """Typed dataset base with guaranteed __len__/__getitem__."""

    def __len__(self) -> int:  # pragma: no cover
        raise NotImplementedError

    def __getitem__(self, idx: int) -> dict[str, object]:  # pragma: no cover
        raise NotImplementedError


class _BaseTransferDataset(TransferDataset):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, config: ModelConfig):
        self.tokenizer = tokenizer
        self.config = config
        self.examples: list[dict[str, object]] = []

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return self.examples[idx]

    def _chunk_document(self, text: str) -> list[str]:
        paragraphs = split_into_paragraphs(text)
        if not paragraphs:
            paragraphs = [text]

        packed = pack_paragraphs_into_chunks(
            paragraphs=paragraphs,
            tokenizer=self.tokenizer,
            max_chunk_tokens=self.config.max_chunk_tokens,
        )
        chunks = [chunk_text for _, chunk_text in packed if chunk_text.strip()]
        if not chunks:
            chunks = [text[: self.config.max_chunk_tokens * 4]]

        N = self.config.num_paragraphs
        if len(chunks) < N:
            chunks = chunks + [""] * (N - len(chunks))
        else:
            chunks = chunks[:N]
        return chunks

    def _tokenize_chunks(self, chunk_texts: list[str]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            chunk_texts,
            max_length=self.config.max_chunk_tokens,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = cast(torch.Tensor, enc["input_ids"])
        attention_mask = cast(torch.Tensor, enc["attention_mask"])
        return {
            "input_ids": input_ids,           # [N, T]
            "attention_mask": attention_mask, # [N, T]
        }

    def _tokenize_single(self, text: str, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            text,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = cast(torch.Tensor, enc["input_ids"]).squeeze(0)
        attention_mask = cast(torch.Tensor, enc["attention_mask"]).squeeze(0)
        return input_ids, attention_mask


class QASPERDataset(_BaseTransferDataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        config: ModelConfig,
        split: str = "validation",
        max_samples: int | None = None,
    ):
        super().__init__(tokenizer, config)
        ds = _safe_load_dataset([
            ("allenai/qasper", None, split),
            ("qasper", None, split),
        ])
        if ds is None:
            log.warning("QASPERDataset unavailable; returning empty dataset.")
            return

        for row_any in ds:
            if not isinstance(row_any, dict):
                continue
            row = cast(dict[str, Any], row_any)

            full_text = _flatten_text(
                row.get("full_text")
                or row.get("document")
                or row.get("context")
                or row.get("article")
            )
            question = _flatten_text(row.get("question") or row.get("query"))
            answer_text = _flatten_text(
                row.get("answer")
                or row.get("answers")
                or row.get("free_form_answer")
            )
            evidence = _flatten_text(row.get("evidence") or row.get("evidences") or "")
            if not full_text.strip() or not question.strip():
                continue

            chunks = self._chunk_document(full_text)
            chunk_tok = self._tokenize_chunks(chunks)
            q_ids, q_mask = self._tokenize_single(question, max_len=128)
            opt_enc = self.tokenizer(
                ["", "", "", ""],
                max_length=64,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            evidence_mask = torch.zeros(self.config.num_paragraphs, dtype=torch.long)
            ev_tokens = [t for t in evidence.lower().split() if len(t) > 2][:12]
            if ev_tokens:
                for i, chunk in enumerate(chunks):
                    c = chunk.lower()
                    if any(tok in c for tok in ev_tokens):
                        evidence_mask[i] = 1

            self.examples.append({
                **chunk_tok,
                "question_ids": q_ids,
                "question_mask": q_mask,
                "option_ids": cast(torch.Tensor, opt_enc["input_ids"]),
                "option_mask": cast(torch.Tensor, opt_enc["attention_mask"]),
                "answer": torch.tensor(0, dtype=torch.long),
                "answer_text": answer_text,
                "evidence_mask": evidence_mask,
                "chunk_texts": chunks,
            })
            if max_samples is not None and len(self.examples) >= max_samples:
                break


class QMSumDataset(_BaseTransferDataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        config: ModelConfig,
        split: str = "validation",
        max_samples: int | None = None,
    ):
        super().__init__(tokenizer, config)
        ds = _safe_load_dataset([
            ("ioeddk/qmsum", None, split),
            ("qmsum", None, split),
        ])
        if ds is None:
            log.warning("QMSumDataset unavailable; returning empty dataset.")
            return

        for row_any in ds:
            if not isinstance(row_any, dict):
                continue
            row = cast(dict[str, Any], row_any)

            meeting_text = _flatten_text(
                row.get("meeting_text")
                or row.get("transcript")
                or row.get("document")
                or row.get("context")
            )
            query = _flatten_text(row.get("query") or row.get("question"))
            summary = _flatten_text(row.get("summary") or row.get("answer"))
            if not meeting_text.strip() or not query.strip() or not summary.strip():
                continue

            chunks = self._chunk_document(meeting_text)
            chunk_tok = self._tokenize_chunks(chunks)
            q_ids, q_mask = self._tokenize_single(query, max_len=128)
            s_ids, s_mask = self._tokenize_single(summary, max_len=128)
            self.examples.append({
                **chunk_tok,
                "question_ids": q_ids,
                "question_mask": q_mask,
                "summary_ids": s_ids,
                "summary_mask": s_mask,
                "summary_text": summary,
                "chunk_texts": chunks,
            })
            if max_samples is not None and len(self.examples) >= max_samples:
                break


class DocNLIDataset(_BaseTransferDataset):
    LABEL_MAP = {
        "entailment": 0,
        "neutral": 1,
        "contradiction": 2,
    }

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        config: ModelConfig,
        split: str = "validation",
        max_samples: int | None = None,
    ):
        super().__init__(tokenizer, config)
        ds = _safe_load_dataset([
            ("doc_nli", None, split),
            ("docnli", None, split),
            ("saattrupdan/doc-nli", None, split),
        ])
        if ds is None:
            log.warning("DocNLIDataset unavailable; returning empty dataset.")
            return

        for row_any in ds:
            if not isinstance(row_any, dict):
                continue
            row = cast(dict[str, Any], row_any)

            premise = _flatten_text(row.get("premise") or row.get("document") or row.get("context"))
            hypothesis = _flatten_text(row.get("hypothesis") or row.get("query"))
            label_val = row.get("label")
            if isinstance(label_val, str):
                label_idx = self.LABEL_MAP.get(label_val.lower(), 1)
            elif isinstance(label_val, (int, float)):
                label_idx = int(label_val)
            else:
                label_idx = 1

            if not premise.strip() or not hypothesis.strip():
                continue

            chunks = self._chunk_document(premise)
            chunk_tok = self._tokenize_chunks(chunks)
            h_ids, h_mask = self._tokenize_single(hypothesis, max_len=128)
            self.examples.append({
                **chunk_tok,
                "hypothesis_ids": h_ids,
                "hypothesis_mask": h_mask,
                "nli_labels": torch.tensor(label_idx, dtype=torch.long),
                "chunk_texts": chunks,
            })
            if max_samples is not None and len(self.examples) >= max_samples:
                break


class QuALITYDataset(_BaseTransferDataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        config: ModelConfig,
        split: str = "validation",
        max_samples: int | None = None,
    ):
        super().__init__(tokenizer, config)
        ds = _safe_load_dataset([
            ("emozilla/quality", None, split),
            ("quality", None, split),
        ])
        if ds is None:
            log.warning("QuALITYDataset unavailable; returning empty dataset.")
            return

        for row_any in ds:
            if not isinstance(row_any, dict):
                continue
            row = cast(dict[str, Any], row_any)

            article = _flatten_text(row.get("article") or row.get("document"))
            question = _flatten_text(row.get("question") or row.get("query"))
            options_any = row.get("options") or []
            options = [str(x) for x in options_any] if isinstance(options_any, list) else []
            answer_any = row.get("answer", 0)
            answer_idx = int(answer_any) if isinstance(answer_any, (int, float)) else 0
            if not (0 <= answer_idx < 4):
                answer_idx = 0

            if not article.strip() or not question.strip() or len(options) < 2:
                continue
            while len(options) < 4:
                options.append("")
            options = options[:4]

            chunks = self._chunk_document(article)
            chunk_tok = self._tokenize_chunks(chunks)
            q_ids, q_mask = self._tokenize_single(question, max_len=128)
            opt_enc = self.tokenizer(
                options,
                max_length=64,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            self.examples.append({
                **chunk_tok,
                "question_ids": q_ids,
                "question_mask": q_mask,
                "option_ids": cast(torch.Tensor, opt_enc["input_ids"]),
                "option_mask": cast(torch.Tensor, opt_enc["attention_mask"]),
                "answer": torch.tensor(answer_idx, dtype=torch.long),
                "evidence_mask": torch.zeros(self.config.num_paragraphs, dtype=torch.long),
                "chunk_texts": chunks,
            })
            if max_samples is not None and len(self.examples) >= max_samples:
                break


class EmptyTransferDataset(TransferDataset):
    def __len__(self) -> int:
        return 0

    def __getitem__(self, idx: int) -> dict[str, object]:
        raise IndexError("EmptyTransferDataset has no elements")


def transfer_collate_fn(batch: list[dict[str, object]]) -> dict[str, object]:
    if not batch:
        return {}

    input_ids = torch.stack([cast(torch.Tensor, ex["input_ids"]) for ex in batch])
    attention_mask = torch.stack([cast(torch.Tensor, ex["attention_mask"]) for ex in batch])
    B, N, T = input_ids.shape

    result: dict[str, object] = {
        "input_ids": input_ids.reshape(B * N, T),
        "attention_mask": attention_mask.reshape(B * N, T),
        "num_paragraphs": N,
    }

    tensor_keys = [
        "question_ids",
        "question_mask",
        "option_ids",
        "option_mask",
        "answer",
        "evidence_mask",
        "hypothesis_ids",
        "hypothesis_mask",
        "nli_labels",
        "summary_ids",
        "summary_mask",
    ]
    for key in tensor_keys:
        if key in batch[0]:
            result[key] = torch.stack([cast(torch.Tensor, ex[key]) for ex in batch])

    for key in ["answer_text", "summary_text", "chunk_texts"]:
        if key in batch[0]:
            result[key] = [cast(object, ex[key]) for ex in batch]

    return result


def get_transfer_dataset(
    name: str,
    tokenizer: PreTrainedTokenizerBase,
    config: ModelConfig,
    split: str = "validation",
    max_samples: int | None = None,
) -> TransferDataset:
    key = name.strip().lower()
    try:
        if key == "qasper":
            ds: TransferDataset = QASPERDataset(tokenizer, config, split, max_samples)
        elif key == "qmsum":
            ds = QMSumDataset(tokenizer, config, split, max_samples)
        elif key == "docnli":
            ds = DocNLIDataset(tokenizer, config, split, max_samples)
        elif key in ("quality", "quality_mc"):
            ds = QuALITYDataset(tokenizer, config, split, max_samples)
        else:
            log.warning(f"Unknown transfer dataset '{name}', returning empty dataset.")
            return EmptyTransferDataset()

        if len(ds) == 0:
            log.warning(f"Transfer dataset '{key}' loaded with 0 examples.")
        return ds
    except Exception as exc:
        log.warning(f"Failed creating transfer dataset '{key}': {exc}")
        return EmptyTransferDataset()


__all__ = [
    "QASPERDataset",
    "QMSumDataset",
    "DocNLIDataset",
    "QuALITYDataset",
    "EmptyTransferDataset",
    "transfer_collate_fn",
    "get_transfer_dataset",
    "token_f1",
]
