"""
evaluate.py — Evaluate ChunkDependencyModel / QASupervisedDependencyModel.

Metrics
-------
1. Relation classification accuracy   (--labels-path)
      Overall + per-class (independent / entail / prerequisite)

2. Multiple-choice QA accuracy        (--qa-path, model has QA head)
      Answer accuracy on QuALITY-style 4-option questions
      Broken down by question source (QuALITY vs others)

3. Evidence retrieval F1              (--qa-path, evidences field non-empty)
      Per-chunk binary classification: is this chunk evidence?
      Reports precision, recall, F1

4. Attention weight visualisation     (--visualize)
      Saves CDA attention heatmaps as PNG files to --vis-out directory.
      Useful for qualitative inspection of the learned dependency structure.

Usage
-----
# Relation model on teacher labels:
    python evaluate.py \\
        --checkpoint /mnt/raid0hdd1/liang/trained_model/dep_model.pt \\
        --data-path data/narrativeqa.jsonl \\
        --labels-path data/GPT5-mini_labels.jsonl

# QA model on QuALITY:
    python evaluate.py \\
        --checkpoint /mnt/raid0hdd1/liang/trained_model/dep_model_qa.pt \\
        --qa-path data/quality_qa.jsonl \\
        --qa-docs-path data/quality_docs.jsonl

# Full evaluation + visualisation:
    python evaluate.py \\
        --checkpoint /mnt/raid0hdd1/liang/trained_model/dep_model_qa.pt \\
        --qa-path data/combined_qa.jsonl \\
        --qa-docs-path data/combined.jsonl \\
        --visualize --vis-out eval_output/
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from segment_attention.config import ModelConfig
from segment_attention.data.dataset import ParagraphOrderingDataset
from segment_attention.data.dependency_dataset import (
    ChunkDependencyDataset,
    dependency_collate_fn,
)
from segment_attention.data.qa_dataset import NovelQADataset, qa_collate_fn
from segment_attention.model import SegmentAttentionModel
from segment_attention.tasks.chunk_relation import ChunkDependencyModel, directed_pairs
from segment_attention.tasks.qa_supervision import QASupervisedDependencyModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_RELATION_NAMES = {0: "independent", 1: "entail", 2: "prerequisite"}


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, config: ModelConfig, device: torch.device):
    """
    Load a checkpoint and return (model, has_qa_head).

    Auto-detects whether the checkpoint is a ChunkDependencyModel or a
    QASupervisedDependencyModel by inspecting the state-dict keys.
    """
    log.info(f"Loading checkpoint: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu")

    has_qa_head = any(k.startswith("qa_head.") for k in state)

    base = SegmentAttentionModel(config)
    dep_model = ChunkDependencyModel(base, config)

    if has_qa_head:
        model = QASupervisedDependencyModel(dep_model)
        model.load_state_dict(state, strict=False)
        log.info("Loaded QASupervisedDependencyModel (has QA head)")
    else:
        dep_model.load_state_dict(state, strict=False)
        model = dep_model
        log.info("Loaded ChunkDependencyModel (relation head only)")

    model.eval().to(device)
    return model, has_qa_head


# ── Metric helpers ────────────────────────────────────────────────────────────

def _prf1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


# ── Relation evaluation ───────────────────────────────────────────────────────

def evaluate_relation(
    model: ChunkDependencyModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict:
    """Compute overall + per-class accuracy on relation classification."""
    model.eval()
    total = correct = 0
    per_class = defaultdict(lambda: {"correct": 0, "total": 0})

    with torch.no_grad():
        for batch in loader:
            input_ids  = batch["input_ids"].to(device)
            attn_mask  = batch["attention_mask"].to(device)
            rel_labels = batch["relation_labels"].to(device)   # [B, P]
            N = batch["num_paragraphs"]

            out = model(input_ids, attn_mask, N)
            preds = out["logits"].argmax(dim=-1)               # [B, P]

            for cls in range(3):
                mask = rel_labels == cls
                per_class[cls]["total"]   += mask.sum().item()
                per_class[cls]["correct"] += (preds[mask] == cls).sum().item()

            total   += rel_labels.numel()
            correct += (preds == rel_labels).sum().item()

    metrics = {"overall_acc": correct / total if total else 0.0}
    for cls, name in _RELATION_NAMES.items():
        d = per_class[cls]
        metrics[f"acc_{name}"] = d["correct"] / d["total"] if d["total"] else float("nan")
        metrics[f"n_{name}"]   = d["total"]
    return metrics


# ── QA evaluation ─────────────────────────────────────────────────────────────

def evaluate_qa(
    model: QASupervisedDependencyModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict:
    """
    Evaluate on QA batches.

    Returns:
        answer_acc:    multiple-choice accuracy (only for examples with options)
        evidence_p/r/f1: binary evidence chunk retrieval metrics
    """
    model.eval()
    ans_correct = ans_total = 0
    ev_tp = ev_fp = ev_fn = 0

    with torch.no_grad():
        for batch in loader:
            input_ids     = batch["input_ids"].to(device)
            attn_mask     = batch["attention_mask"].to(device)
            question_ids  = batch["question_ids"].to(device)
            question_mask = batch["question_mask"].to(device)
            option_ids    = batch["option_ids"].to(device)
            option_mask   = batch["option_mask"].to(device)
            answer        = batch["answer"].to(device)          # [B]
            evidence_mask = batch["evidence_mask"].to(device)   # [B, N]
            N = batch["num_paragraphs"]

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                num_paragraphs=N,
                question_ids=question_ids,
                question_mask=question_mask,
                option_ids=option_ids,
                option_mask=option_mask,
            )

            # ── Answer accuracy (only when options are non-trivial) ───────────
            # answer == -1 signals no multiple-choice (we set this in collate if
            # options dict is empty; fall back to checking all options non-empty)
            valid = answer >= 0  # [B]
            if valid.any():
                preds = out["answer_logits"].argmax(dim=-1)     # [B]
                ans_correct += (preds[valid] == answer[valid]).sum().item()
                ans_total   += valid.sum().item()

            # ── Evidence retrieval ────────────────────────────────────────────
            # threshold relevance scores at 0
            ev_pred = (out["relevance_scores"] > 0).long()      # [B, N]
            ev_gold = evidence_mask                              # [B, N]

            # Only evaluate examples that have at least one evidence chunk
            has_ev = ev_gold.sum(dim=-1) > 0                    # [B]
            if has_ev.any():
                p = ev_pred[has_ev]
                g = ev_gold[has_ev]
                ev_tp += (p * g).sum().item()
                ev_fp += (p * (1 - g)).sum().item()
                ev_fn += ((1 - p) * g).sum().item()

    p, r, f = _prf1(ev_tp, ev_fp, ev_fn)
    return {
        "answer_acc":  ans_correct / ans_total if ans_total else float("nan"),
        "answer_n":    ans_total,
        "evidence_p":  p,
        "evidence_r":  r,
        "evidence_f1": f,
        "evidence_n":  ev_tp + ev_fp + ev_fn,
    }


# ── Attention visualisation ───────────────────────────────────────────────────

def visualize_attention(
    model,
    loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    num_examples: int = 5,
):
    """
    Save CDA attention heatmaps for the first `num_examples` batches.
    Each head gets its own subplot; the average across heads is also shown.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        log.warning("matplotlib not installed — skipping visualisation. pip install matplotlib")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved = 0

    with torch.no_grad():
        for batch in loader:
            if saved >= num_examples:
                break

            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            N = batch["num_paragraphs"]

            # Works for both ChunkDependencyModel and QASupervisedDependencyModel
            dep = model.dep_model if hasattr(model, "dep_model") else model
            seg_out  = dep.base_model(input_ids, attn_mask, N)
            para_repr = dep.base_model.get_paragraph_representations(seg_out, N)
            _, attn_weights = dep.chunk_dep_attn(para_repr)    # [B, H, N, N]

            B, H, n, _ = attn_weights.shape
            for b in range(B):
                if saved >= num_examples:
                    break

                weights = attn_weights[b].cpu().numpy()        # [H, N, N]
                avg_w   = weights.mean(axis=0)                 # [N, N]

                fig, axes = plt.subplots(1, H + 1, figsize=(4 * (H + 1), 4))
                chunk_labels = [f"C{i}" for i in range(n)]

                for h in range(H):
                    ax = axes[h]
                    im = ax.imshow(weights[h], vmin=0, vmax=weights[h].max(), cmap="Blues")
                    ax.set_title(f"Head {h}")
                    ax.set_xticks(range(n)); ax.set_xticklabels(chunk_labels, fontsize=7)
                    ax.set_yticks(range(n)); ax.set_yticklabels(chunk_labels, fontsize=7)
                    ax.set_xlabel("Key chunk"); ax.set_ylabel("Query chunk")
                    plt.colorbar(im, ax=ax, fraction=0.046)

                ax = axes[H]
                im = ax.imshow(avg_w, vmin=0, vmax=avg_w.max(), cmap="Reds")
                ax.set_title("Average (all heads)")
                ax.set_xticks(range(n)); ax.set_xticklabels(chunk_labels, fontsize=7)
                ax.set_yticks(range(n)); ax.set_yticklabels(chunk_labels, fontsize=7)
                ax.set_xlabel("Key chunk"); ax.set_ylabel("Query chunk")
                plt.colorbar(im, ax=ax, fraction=0.046)

                fig.suptitle(f"CDA Attention Weights — example {saved}", fontsize=11)
                fig.tight_layout()
                save_path = out_dir / f"attn_{saved:03d}.png"
                fig.savefig(save_path, dpi=120)
                plt.close(fig)
                log.info(f"  saved {save_path}")
                saved += 1


# ── Pretty print ──────────────────────────────────────────────────────────────

def _print_results(title: str, metrics: Dict):
    sep = "─" * 52
    print(f"\n{sep}\n  {title}\n{sep}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<28}  {v:.4f}")
        else:
            print(f"  {k:<28}  {v}")
    print(sep)


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args):
    device = torch.device(args.device)

    log.info(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = ModelConfig(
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
    )

    model, has_qa_head = load_model(args.checkpoint, config, device)

    # ── Relation evaluation ───────────────────────────────────────────────────
    if args.labels_path:
        if not args.data_path:
            log.error("--labels-path requires --data-path. Skipping relation eval.")
        else:
            log.info("Building relation evaluation dataset …")
            base_ds = ParagraphOrderingDataset.from_jsonl(
                path=args.data_path,
                tokenizer=tokenizer,
                num_chunks=args.num_paragraphs,
                max_chunk_tokens=args.max_chunk_tokens,
            )
            rel_ds = ChunkDependencyDataset(
                base_dataset=base_ds,
                labels_path=args.labels_path,
                num_chunks=args.num_paragraphs,
            )
            rel_loader = DataLoader(
                rel_ds, batch_size=args.batch_size, shuffle=False,
                collate_fn=dependency_collate_fn, num_workers=0,
            )
            dep_model = model.dep_model if has_qa_head else model
            rel_metrics = evaluate_relation(dep_model, rel_loader, device)
            _print_results("Relation Classification", rel_metrics)

    # ── QA evaluation ─────────────────────────────────────────────────────────
    if args.qa_path:
        if not args.qa_docs_path:
            log.error("--qa-path requires --qa-docs-path. Skipping QA eval.")
        elif not has_qa_head:
            log.warning(
                "Checkpoint has no QA head. Run QA post-training first "
                "(train_dependency.py --epochs 0 --qa-path ...)."
            )
        else:
            log.info("Building QA evaluation dataset …")
            qa_ds = NovelQADataset(
                docs_path=args.qa_docs_path,
                qa_path=args.qa_path,
                tokenizer=tokenizer,
                num_chunks=args.num_paragraphs,
                max_chunk_tokens=args.max_chunk_tokens,
                use_pseudo_labels=False,
            )
            qa_loader = DataLoader(
                qa_ds, batch_size=args.batch_size, shuffle=False,
                collate_fn=qa_collate_fn, num_workers=0,
            )
            log.info(f"QA eval set: {len(qa_ds)} examples")
            qa_metrics = evaluate_qa(model, qa_loader, device)
            _print_results("QA Evaluation", qa_metrics)

    # ── Attention visualisation ───────────────────────────────────────────────
    if args.visualize:
        log.info(f"Saving attention heatmaps to {args.vis_out} …")
        # Use QA loader if available, otherwise build a minimal doc loader
        if args.qa_path and args.qa_docs_path and has_qa_head:
            vis_loader = DataLoader(
                qa_ds, batch_size=1, shuffle=False,
                collate_fn=qa_collate_fn, num_workers=0,
            )
        elif args.data_path:
            base_ds = ParagraphOrderingDataset.from_jsonl(
                path=args.data_path, tokenizer=tokenizer,
                num_chunks=args.num_paragraphs,
                max_chunk_tokens=args.max_chunk_tokens,
            )
            from segment_attention.data.dataset import collate_fn as doc_collate
            vis_loader = DataLoader(
                base_ds, batch_size=1, shuffle=False,
                collate_fn=doc_collate, num_workers=0,
            )
        else:
            log.error("--visualize requires --qa-path or --data-path.")
            return

        visualize_attention(model, vis_loader, device, Path(args.vis_out), args.vis_n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ChunkDependencyModel")

    # Checkpoint + model config (must match training)
    parser.add_argument("--checkpoint", required=True,
                        help="Path to saved .pt checkpoint")
    parser.add_argument("--model",
                        default="/mnt/raid0hdd1/liang/models/Llama-3.2-1B-Instruct")
    parser.add_argument("--num-slots",   type=int, default=4)
    parser.add_argument("--seg-dim",     type=int, default=512)
    parser.add_argument("--seg-heads",   type=int, default=8)
    parser.add_argument("--seg-layers",  type=int, default=4)
    parser.add_argument("--cda-heads",   type=int, default=4)
    parser.add_argument("--cda-layers",  type=int, default=2)
    parser.add_argument("--num-paragraphs",   type=int, default=8)
    parser.add_argument("--max-chunk-tokens", type=int, default=256)

    # Relation evaluation
    parser.add_argument("--data-path",   default=None,
                        help="JSONL corpus (for relation eval)")
    parser.add_argument("--labels-path", default=None,
                        help="Teacher labels JSONL (for relation eval)")

    # QA evaluation
    parser.add_argument("--qa-path",      default=None,
                        help="QA pairs JSONL (e.g. quality_qa.jsonl)")
    parser.add_argument("--qa-docs-path", default=None,
                        help="Document corpus matching the QA pairs")

    # Attention visualisation
    parser.add_argument("--visualize", action="store_true",
                        help="Save CDA attention heatmaps as PNG files")
    parser.add_argument("--vis-out", default="eval_output/",
                        help="Directory for heatmap PNGs (default: eval_output/)")
    parser.add_argument("--vis-n", type=int, default=5,
                        help="Number of examples to visualise (default: 5)")

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")

    main(parser.parse_args())
