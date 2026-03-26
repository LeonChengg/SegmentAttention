"""
evaluate_transfer.py — Cross-task transfer evaluation for DAG subgraph models.

Benchmarks:
    - QASPER: evidence F1 + answer token F1
    - QMSum: ROUGE-1 / ROUGE-2 / ROUGE-L
    - DocNLI: accuracy
    - QuALITY: multiple-choice accuracy

Compared pruning strategies:
    - full: full context, no pruning
    - random: random budget-constrained pruning
    - topk: top-k relevance (independent, no edge coherence)
    - dag: DAG subgraph pruning (relation-aware)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from segment_attention.config import ModelConfig
from segment_attention.data.transfer_dataset import (
    token_f1,
    get_transfer_dataset,
    transfer_collate_fn,
)
from segment_attention.tasks.dag_subgraph import DAGTrainingModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def _rouge_n(pred: str, gold: str, n: int) -> float:
    def ngrams(tokens: List[str], k: int) -> List[Tuple[str, ...]]:
        return [tuple(tokens[i : i + k]) for i in range(max(0, len(tokens) - k + 1))]

    p = pred.lower().split()
    g = gold.lower().split()
    if len(p) < n or len(g) < n:
        return 0.0
    p_ngrams = ngrams(p, n)
    g_ngrams = ngrams(g, n)
    p_count: Dict[Tuple[str, ...], int] = {}
    g_count: Dict[Tuple[str, ...], int] = {}
    for x in p_ngrams:
        p_count[x] = p_count.get(x, 0) + 1
    for x in g_ngrams:
        g_count[x] = g_count.get(x, 0) + 1
    overlap = sum(min(p_count.get(k, 0), g_count.get(k, 0)) for k in p_count)
    if overlap == 0:
        return 0.0
    precision = overlap / max(1, len(p_ngrams))
    recall = overlap / max(1, len(g_ngrams))
    return 2 * precision * recall / max(1e-8, precision + recall)


def _rouge_l(pred: str, gold: str) -> float:
    p = pred.lower().split()
    g = gold.lower().split()
    if not p or not g:
        return 0.0

    dp = [[0] * (len(g) + 1) for _ in range(len(p) + 1)]
    for i in range(1, len(p) + 1):
        for j in range(1, len(g) + 1):
            if p[i - 1] == g[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    precision = lcs / max(1, len(p))
    recall = lcs / max(1, len(g))
    return 2 * precision * recall / max(1e-8, precision + recall)


def _prf1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def build_config(args) -> ModelConfig:
    return ModelConfig(
        backbone_model=args.model,
        num_slots=args.num_slots,
        seg_hidden_dim=args.seg_dim,
        seg_num_heads=args.seg_heads,
        seg_num_layers=args.seg_layers,
        seg_ffn_dim=args.seg_dim * 4,
        num_paragraphs=args.num_paragraphs,
        max_chunk_tokens=args.max_chunk_tokens,
        cda_num_heads=args.cda_heads,
        cda_num_layers=args.cda_layers,
        cda_ffn_dim=args.seg_dim * 4,
        dag_budget_ratio=args.dag_budget_ratio,
        dag_lambda=args.dag_lambda,
        dag_budget_weight=args.dag_budget_weight,
        dag_gumbel_tau_start=args.tau,
        dag_gumbel_tau_end=args.tau,
        dag_task_mode="qa",
    )


def load_model(args, device: torch.device) -> DAGTrainingModel:
    config = build_config(args)
    model = DAGTrainingModel(config)
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    return model


def eval_qasper(model, loader, device, strategy: str, tau: float) -> Dict[str, float]:
    ev_tp = ev_fp = ev_fn = 0
    answer_f1_sum = 0.0
    answer_n = 0

    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                num_paragraphs=batch["num_paragraphs"],
                question_ids=batch["question_ids"].to(device),
                question_mask=batch["question_mask"].to(device),
                option_ids=batch["option_ids"].to(device),
                option_mask=batch["option_mask"].to(device),
                task_mode="qa",
                selection_strategy=strategy,
                hard_selection=True,
                tau=tau,
            )

            pred_ev = (out["relevance_scores"] > 0).long().cpu()   # [B, N]
            gold_ev = batch["evidence_mask"].long()                # [B, N]
            ev_tp += (pred_ev * gold_ev).sum().item()
            ev_fp += (pred_ev * (1 - gold_ev)).sum().item()
            ev_fn += ((1 - pred_ev) * gold_ev).sum().item()

            pred_idx = out["relevance_scores"].argmax(dim=-1).cpu().tolist()
            for b, idx in enumerate(pred_idx):
                chunk_text = batch["chunk_texts"][b][idx]
                gold_answer = batch["answer_text"][b]
                answer_f1_sum += token_f1(chunk_text, gold_answer)
                answer_n += 1

    p, r, f1 = _prf1(ev_tp, ev_fp, ev_fn)
    return {
        "evidence_p": p,
        "evidence_r": r,
        "evidence_f1": f1,
        "answer_f1": answer_f1_sum / max(1, answer_n),
    }


def eval_quality(model, loader, device, strategy: str, tau: float) -> Dict[str, float]:
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                num_paragraphs=batch["num_paragraphs"],
                question_ids=batch["question_ids"].to(device),
                question_mask=batch["question_mask"].to(device),
                option_ids=batch["option_ids"].to(device),
                option_mask=batch["option_mask"].to(device),
                task_mode="qa",
                selection_strategy=strategy,
                hard_selection=True,
                tau=tau,
            )
            pred = out["answer_logits"].argmax(dim=-1).cpu()
            gold = batch["answer"].cpu()
            correct += (pred == gold).sum().item()
            total += gold.numel()
    return {"mc_accuracy": correct / max(1, total)}


def eval_docnli(model, loader, device, strategy: str, tau: float) -> Dict[str, float]:
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                num_paragraphs=batch["num_paragraphs"],
                hypothesis_ids=batch["hypothesis_ids"].to(device),
                hypothesis_mask=batch["hypothesis_mask"].to(device),
                task_mode="nli",
                selection_strategy=strategy,
                hard_selection=True,
                tau=tau,
            )
            pred = out["nli_logits"].argmax(dim=-1).cpu()
            gold = batch["nli_labels"].cpu()
            correct += (pred == gold).sum().item()
            total += gold.numel()
    return {"accuracy": correct / max(1, total)}


def eval_qmsum(model, loader, device, strategy: str, tau: float) -> Dict[str, float]:
    r1 = r2 = rl = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                num_paragraphs=batch["num_paragraphs"],
                question_ids=batch["question_ids"].to(device),
                question_mask=batch["question_mask"].to(device),
                summary_ids=batch["summary_ids"].to(device),
                summary_mask=batch["summary_mask"].to(device),
                task_mode="summarization",
                selection_strategy=strategy,
                hard_selection=True,
                tau=tau,
            )
            sal = out["salience_scores"].cpu()  # [B, N]
            top_idx = torch.topk(sal, k=min(2, sal.shape[1]), dim=-1).indices.tolist()
            for b, idxs in enumerate(top_idx):
                pred_summary = " ".join(batch["chunk_texts"][b][k] for k in idxs)
                gold_summary = batch["summary_text"][b]
                r1 += _rouge_n(pred_summary, gold_summary, 1)
                r2 += _rouge_n(pred_summary, gold_summary, 2)
                rl += _rouge_l(pred_summary, gold_summary)
                n += 1
    return {
        "rouge1": r1 / max(1, n),
        "rouge2": r2 / max(1, n),
        "rougeL": rl / max(1, n),
    }


def print_table(all_results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    print("\n" + "=" * 92)
    print("Transfer Comparison (full | random | topk | dag)")
    print("=" * 92)
    for dataset_name, by_strategy in all_results.items():
        print(f"\n[{dataset_name}]")
        metric_names = sorted({m for d in by_strategy.values() for m in d.keys()})
        for metric in metric_names:
            values = []
            for s in ["full", "random", "topk", "dag"]:
                v = by_strategy.get(s, {}).get(metric)
                values.append("-" if v is None else f"{v:.4f}")
            print(f"  {metric:<16}  {values[0]:>8}  {values[1]:>8}  {values[2]:>8}  {values[3]:>8}")
    print("=" * 92)


def main(args):
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_model(args, device)
    config = model.config

    datasets = {
        "qasper": get_transfer_dataset("qasper", tokenizer, config, split=args.split, max_samples=args.max_samples),
        "qmsum": get_transfer_dataset("qmsum", tokenizer, config, split=args.split, max_samples=args.max_samples),
        "docnli": get_transfer_dataset("docnli", tokenizer, config, split=args.split, max_samples=args.max_samples),
        "quality": get_transfer_dataset("quality", tokenizer, config, split=args.split, max_samples=args.max_samples),
    }

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    strategies = ["full", "random", "topk", "dag"]

    for name, ds in datasets.items():
        if len(ds) == 0:
            log.warning(f"Skipping {name}: dataset is empty/unavailable.")
            continue

        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=transfer_collate_fn,
            num_workers=0,
        )
        by_strategy: Dict[str, Dict[str, float]] = {}
        for strategy in strategies:
            if name == "qasper":
                by_strategy[strategy] = eval_qasper(model, loader, device, strategy, args.tau)
            elif name == "qmsum":
                by_strategy[strategy] = eval_qmsum(model, loader, device, strategy, args.tau)
            elif name == "docnli":
                by_strategy[strategy] = eval_docnli(model, loader, device, strategy, args.tau)
            elif name == "quality":
                by_strategy[strategy] = eval_quality(model, loader, device, strategy, args.tau)
        all_results[name] = by_strategy

    print_table(all_results)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"Saved transfer results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DAG transfer across tasks")
    parser.add_argument("--checkpoint", required=True, help="Path to DAG model checkpoint")
    parser.add_argument("--model", default="/mnt/raid0hdd1/liang/models/Llama-3.2-1B-Instruct")

    parser.add_argument("--num-slots", type=int, default=4)
    parser.add_argument("--seg-dim", type=int, default=512)
    parser.add_argument("--seg-heads", type=int, default=8)
    parser.add_argument("--seg-layers", type=int, default=4)
    parser.add_argument("--cda-heads", type=int, default=4)
    parser.add_argument("--cda-layers", type=int, default=2)
    parser.add_argument("--num-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-tokens", type=int, default=256)

    parser.add_argument("--dag-budget-ratio", type=float, default=0.5)
    parser.add_argument("--dag-lambda", type=float, default=0.1)
    parser.add_argument("--dag-budget-weight", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.1)

    parser.add_argument("--split", default="validation")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--out-json", default="transfer_eval_results.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
