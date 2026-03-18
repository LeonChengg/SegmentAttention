"""
train_dependency.py — Fine-tune the chunk dependency model with teacher labels.

This script trains ChunkDependencyModel (SegmentAttentionModel + CDA + relation head)
using teacher-labeled chunk pair relations (independent / entail / prerequisite).

Workflow
--------
1. Run train.py to pre-train the base SegmentAttentionModel on paragraph ordering.
2. Run label_data.py to generate teacher labels for your corpus.
3. Run this script to fine-tune ChunkDependencyModel using those labels.

Quick start (synthetic data, no real corpus or teacher labels needed)
---------------------------------------------------------------------
    python train_dependency.py \
        --model meta-llama/Llama-3.2-1B \
        --base-checkpoint path/to/ordering_model.pt   # optional
        # Without --labels-path: uses random labels for smoke-testing

With real data + labels
-----------------------
    python train_dependency.py \
        --model meta-llama/Llama-3.2-1B \
        --data-path data/corpus.jsonl \
        --labels-path data/labels.jsonl \
        --base-checkpoint path/to/ordering_model.pt \
        --kl-weight 0.0 \
        --mi-weight 0.1 \
        --save-path checkpoints/dep_model.pt

Loss components
---------------
  CE   (always)     cross-entropy on hard teacher relation labels
  KL   (--kl-weight > 0)  KL divergence from soft teacher distributions
  MI   (--mi-weight > 0)  attention-weight alignment via MI proxy loss
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer

from segment_attention.config import ModelConfig
from segment_attention.data.dataset import ParagraphOrderingDataset
from segment_attention.data.dependency_dataset import (
    ChunkDependencyDataset,
    dependency_collate_fn,
)
from segment_attention.model import SegmentAttentionModel
from segment_attention.tasks.chunk_relation import (
    ChunkDependencyModel,
    directed_pairs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_RELATION_NAMES = {0: "independent", 1: "entail", 2: "prerequisite"}


# ── Synthetic data ────────────────────────────────────────────────────────────

def make_synthetic_documents(num_docs=300, paragraphs_per_doc=10):
    docs = []
    for d in range(num_docs):
        paras = []
        for p in range(paragraphs_per_doc):
            paras.append(
                f"Document {d}, paragraph {p} begins here. "
                f"This section covers topic number {p * 13 + d % 7}. "
                f"The core argument of section {p} is explained in detail. "
                f"Further evidence for point {p} is presented below. "
                f"Section {p} concludes with a brief summary."
            )
        docs.append(paras)
    return docs


def make_random_labels(num_docs: int, num_paragraphs: int, num_classes: int = 3):
    """Random labels for smoke-testing without a teacher labels file."""
    P = num_paragraphs * (num_paragraphs - 1) // 2
    return [
        [torch.randint(0, num_classes, (1,)).item() for _ in range(P)]
        for _ in range(num_docs)
    ]


# ── Model factory ─────────────────────────────────────────────────────────────

def build_model(
    config: ModelConfig,
    base_checkpoint: Optional[str],
) -> ChunkDependencyModel:
    """
    Build SegmentAttentionModel, optionally load a pre-trained checkpoint,
    then wrap with ChunkDependencyModel.
    """
    base = SegmentAttentionModel(config)

    if base_checkpoint:
        log.info(f"Loading base checkpoint: {base_checkpoint}")
        # A ParagraphOrderingModel checkpoint contains base_model weights
        # under the "base_model.*" prefix.
        state = torch.load(base_checkpoint, map_location="cpu")
        # Strip "base_model." prefix if present (from ParagraphOrderingModel)
        base_state = {
            k.replace("base_model.", "", 1): v
            for k, v in state.items()
            if k.startswith("base_model.")
        }
        if base_state:
            missing, unexpected = base.load_state_dict(base_state, strict=False)
            if missing:
                log.warning(f"Missing keys in base checkpoint: {missing[:5]}…")
            log.info("Base model weights loaded from checkpoint.")
        else:
            # May be a raw SegmentAttentionModel checkpoint
            missing, unexpected = base.load_state_dict(state, strict=False)
            log.info("Loaded checkpoint directly into SegmentAttentionModel.")

    model = ChunkDependencyModel(base, config)

    # Log parameter counts
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Total parameters: {total:,}  |  Trainable: {trainable:,}")

    return model


# ── Metrics ───────────────────────────────────────────────────────────────────

def relation_accuracy(
    logits: torch.Tensor,
    relation_labels: torch.Tensor,
    num_classes: int = 3,
) -> Dict[str, float]:
    """
    Compute overall and per-class accuracy.

    Args:
        logits:          [B, P, num_classes]
        relation_labels: [B, P] long

    Returns:
        dict with keys 'overall', 'independent', 'entail', 'prerequisite'
    """
    preds = logits.argmax(dim=-1)  # [B, P]
    correct = (preds == relation_labels).float()

    metrics: Dict[str, float] = {"overall": correct.mean().item()}
    for cls in range(num_classes):
        mask = relation_labels == cls
        if mask.sum() > 0:
            metrics[_RELATION_NAMES[cls]] = correct[mask].mean().item()
        else:
            metrics[_RELATION_NAMES[cls]] = float("nan")

    return metrics


# ── Training loop ─────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, device, train: bool):
    model.train(train)
    total_loss = 0.0
    acc_sum: Dict[str, float] = {k: 0.0 for k in ["overall", "independent", "entail", "prerequisite"]}
    n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attn_mask      = batch["attention_mask"].to(device)
            rel_labels     = batch["relation_labels"].to(device)
            soft_labels    = batch.get("soft_labels")
            if soft_labels is not None:
                soft_labels = soft_labels.to(device)
            N = batch["num_paragraphs"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                num_paragraphs=N,
                relation_labels=rel_labels,
                soft_labels=soft_labels,
            )
            loss = outputs["loss"]

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()

            acc = relation_accuracy(outputs["logits"], rel_labels)
            total_loss += loss.item()
            for k, v in acc.items():
                acc_sum[k] += v if not (v != v) else 0.0  # skip NaN
            n_batches += 1

    avg_loss = total_loss / n_batches
    avg_acc = {k: v / n_batches for k, v in acc_sum.items()}
    return avg_loss, avg_acc


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args):
    device = torch.device(args.device)

    # Tokenizer
    log.info(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Config
    config = ModelConfig(
        backbone_model=args.model,
        num_slots=args.num_slots,
        seg_hidden_dim=args.seg_dim,
        seg_num_heads=args.seg_heads,
        seg_num_layers=args.seg_layers,
        seg_ffn_dim=args.seg_dim * 4,
        num_paragraphs=args.num_paragraphs,
        max_chunk_tokens=args.max_chunk_tokens,
        # CDA settings
        cda_num_heads=args.cda_heads,
        cda_num_layers=args.cda_layers,
        cda_ffn_dim=args.seg_dim * 4,
        cda_dropout=args.dropout,
        # Loss weights
        kl_weight=args.kl_weight,
        mi_weight=args.mi_weight,
    )

    # ── Data ─────────────────────────────────────────────────────────────────
    if args.data_path:
        log.info(f"Loading corpus from {args.data_path}")
        base_ds = ParagraphOrderingDataset.from_jsonl(
            path=args.data_path,
            tokenizer=tokenizer,
            num_chunks=args.num_paragraphs,
            max_chunk_tokens=args.max_chunk_tokens,
        )
    else:
        log.info("No --data-path; using synthetic documents.")
        paras_lists = make_synthetic_documents(
            num_docs=args.synthetic_docs,
            paragraphs_per_doc=args.num_paragraphs + 2,
        )
        texts = ["\n\n".join(ps) for ps in paras_lists]
        base_ds = ParagraphOrderingDataset(
            texts=texts,
            tokenizer=tokenizer,
            num_chunks=args.num_paragraphs,
            max_chunk_tokens=args.max_chunk_tokens,
        )

    log.info(f"Base dataset: {len(base_ds)} documents")

    # Attach teacher labels
    if args.labels_path:
        log.info(f"Loading teacher labels from {args.labels_path}")
        dataset = ChunkDependencyDataset(
            base_dataset=base_ds,
            labels_path=args.labels_path,
            num_chunks=args.num_paragraphs,
            load_soft=(args.kl_weight > 0),
        )
    else:
        # No labels file — inject random labels for smoke-testing
        log.warning(
            "No --labels-path provided. Injecting random labels for smoke-testing. "
            "Run label_data.py to generate real teacher labels."
        )
        random_hard = make_random_labels(len(base_ds), args.num_paragraphs)

        # Monkey-patch a fake JSONL so ChunkDependencyDataset can load it
        import tempfile, json as _json
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tmp:
            for idx, labels in enumerate(random_hard):
                pairs = directed_pairs(args.num_paragraphs)
                _json.dump({
                    "doc_idx": idx,
                    "num_chunks": args.num_paragraphs,
                    "pairs": [list(p) for p in pairs],
                    "labels": labels,
                }, tmp)
                tmp.write("\n")
            tmp_path = tmp.name

        dataset = ChunkDependencyDataset(
            base_dataset=base_ds,
            labels_path=tmp_path,
            num_chunks=args.num_paragraphs,
        )

    n_val = max(1, int(len(dataset) * 0.1))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=dependency_collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=dependency_collate_fn, num_workers=0,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model(config, args.base_checkpoint).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Training ─────────────────────────────────────────────────────────────
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader, optimizer, device, train=False)
        scheduler.step()

        log.info(
            f"Epoch {epoch:>3}/{args.epochs}  "
            f"train loss {tr_loss:.4f}  acc {tr_acc['overall']:.4f}  |  "
            f"val loss {vl_loss:.4f}  acc {vl_acc['overall']:.4f}  "
            f"[indep {vl_acc['independent']:.3f}  "
            f"entail {vl_acc['entail']:.3f}  "
            f"prereq {vl_acc['prerequisite']:.3f}]"
        )

        if vl_acc["overall"] > best_val_acc:
            best_val_acc = vl_acc["overall"]
            if args.save_path:
                torch.save(model.state_dict(), args.save_path)
                log.info(f"  → saved checkpoint to {args.save_path}")

    log.info(f"Training complete. Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ChunkDependencyModel on teacher-labeled relation data"
    )

    # Backbone / base model
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B",
                        help="HuggingFace backbone model name")
    parser.add_argument("--base-checkpoint", default=None,
                        help="Path to pre-trained ParagraphOrderingModel or "
                             "SegmentAttentionModel checkpoint")

    # Segment transformer (must match base checkpoint if provided)
    parser.add_argument("--num-slots", type=int, default=4)
    parser.add_argument("--seg-dim", type=int, default=512)
    parser.add_argument("--seg-heads", type=int, default=8)
    parser.add_argument("--seg-layers", type=int, default=4)

    # CDA settings
    parser.add_argument("--cda-heads", type=int, default=4,
                        help="Attention heads in ChunkDependencyAttention")
    parser.add_argument("--cda-layers", type=int, default=2,
                        help="Number of CDA transformer layers")
    parser.add_argument("--dropout", type=float, default=0.1)

    # Loss
    parser.add_argument("--kl-weight", type=float, default=0.0,
                        help="Weight for KL divergence loss (requires soft labels)")
    parser.add_argument("--mi-weight", type=float, default=0.0,
                        help="Weight for MI proxy attention alignment loss")

    # Data
    parser.add_argument("--data-path", default=None,
                        help="JSONL corpus (same format as train.py)")
    parser.add_argument("--labels-path", default=None,
                        help="JSONL teacher labels from label_data.py")
    parser.add_argument("--num-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-tokens", type=int, default=256)
    parser.add_argument("--synthetic-docs", type=int, default=300)

    # Training
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default=None,
                        help="Path to save best checkpoint (.pt)")

    main(parser.parse_args())
