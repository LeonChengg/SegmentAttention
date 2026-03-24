"""
train_dependency.py — Train and post-train the chunk dependency model.

Two-phase training
------------------
Phase 1 — Relation training (ChunkDependencyModel)
    Supervised by teacher LLM labels: independent / entail / prerequisite.
    Loss = CE + optional KL (soft labels) + optional MI proxy (attn alignment).

Phase 2 — QA post-training (QASupervisedDependencyModel, requires --qa-path)
    Supervised by NovelQA evidence annotations and multiple-choice answers.
    Loss = evidence retrieval BCE + answer prediction CE.
    Also optionally uses QA-derived pseudo relation labels (evidence_mask →
    automatic independent/entail/prerequisite) if --pseudo-labels is set.

Workflow
--------
1. python train.py                  # paragraph ordering pre-train
2. python label_data.py             # generate teacher relation labels
3. python train_dependency.py        # relation training + QA post-training
       --data-path data/combined.jsonl
       --labels-path data/labels.jsonl
       --qa-path data/novelqa_qa.jsonl
       --qa-docs-path data/novelqa_docs.jsonl

Quick start (no real data needed)
----------------------------------
    python train_dependency.py --model meta-llama/Llama-3.2-1B
    # Uses synthetic docs + random labels for smoke-testing.
    # Add --qa-path to enable QA post-training phase.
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
from segment_attention.data.qa_dataset import NovelQADataset, qa_collate_fn
from segment_attention.model import SegmentAttentionModel
from segment_attention.tasks.chunk_relation import (
    ChunkDependencyModel,
    directed_pairs,
)
from segment_attention.tasks.qa_supervision import QASupervisedDependencyModel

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


# ── Training loops ────────────────────────────────────────────────────────────

def _step(model, loss, optimizer, train: bool):
    if train:
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()


def run_relation_epoch(model, loader, optimizer, device, train: bool):
    """Relation training epoch (ChunkDependencyModel)."""
    model.train(train)
    total_loss = 0.0
    acc_sum = {k: 0.0 for k in ["overall", "independent", "entail", "prerequisite"]}
    n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            input_ids   = batch["input_ids"].to(device)
            attn_mask   = batch["attention_mask"].to(device)
            rel_labels  = batch["relation_labels"].to(device)
            soft_labels = batch.get("soft_labels")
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
            _step(model, outputs["loss"], optimizer, train)

            acc = relation_accuracy(outputs["logits"], rel_labels)
            total_loss += outputs["loss"].item()
            for k, v in acc.items():
                acc_sum[k] += v if not (v != v) else 0.0
            n_batches += 1

    return total_loss / n_batches, {k: v / n_batches for k, v in acc_sum.items()}


def run_qa_epoch(model, loader, optimizer, device, train: bool):
    """QA post-training epoch (QASupervisedDependencyModel)."""
    model.train(train)
    total_loss = total_ev_acc = total_ans_acc = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attn_mask      = batch["attention_mask"].to(device)
            question_ids   = batch["question_ids"].to(device)
            question_mask  = batch["question_mask"].to(device)
            option_ids     = batch["option_ids"].to(device)
            option_mask    = batch["option_mask"].to(device)
            answer         = batch["answer"].to(device)
            evidence_mask  = batch["evidence_mask"].to(device)
            pseudo_labels  = batch.get("pseudo_labels")
            if pseudo_labels is not None:
                pseudo_labels = pseudo_labels.to(device)
            N = batch["num_paragraphs"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                num_paragraphs=N,
                question_ids=question_ids,
                question_mask=question_mask,
                option_ids=option_ids,
                option_mask=option_mask,
                answer=answer,
                evidence_mask=evidence_mask,
                relation_labels=pseudo_labels,  # optional pseudo-labels
            )
            _step(model, outputs["loss"], optimizer, train)

            # Evidence retrieval accuracy
            ev_pred = (outputs["relevance_scores"] > 0).long()  # [B, N]
            ev_acc = (ev_pred == evidence_mask).float().mean().item()

            # Answer prediction accuracy
            ans_pred = outputs["answer_logits"].argmax(dim=-1)  # [B]
            ans_acc = (ans_pred == answer).float().mean().item()

            total_loss   += outputs["loss"].item()
            total_ev_acc += ev_acc
            total_ans_acc += ans_acc
            n_batches += 1

    return (
        total_loss / n_batches,
        total_ev_acc / n_batches,
        total_ans_acc / n_batches,
    )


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
    if args.epochs == 0:
        log.info("--epochs 0: skipping relation training, going straight to QA phase.")
        dep_model = build_model(config, args.base_checkpoint).to(device)
        _run_qa_phase(dep_model, args, tokenizer, device)
        return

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
    dep_model = build_model(config, args.base_checkpoint).to(device)

    trainable_params = [p for p in dep_model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Phase 1: Relation training ────────────────────────────────────────────
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_relation_epoch(dep_model, train_loader, optimizer, device, train=True)
        vl_loss, vl_acc = run_relation_epoch(dep_model, val_loader,   optimizer, device, train=False)
        scheduler.step()

        log.info(
            f"[Relation] Epoch {epoch:>3}/{args.epochs}  "
            f"train loss {tr_loss:.4f}  acc {tr_acc['overall']:.4f}  |  "
            f"val loss {vl_loss:.4f}  acc {vl_acc['overall']:.4f}  "
            f"[indep {vl_acc['independent']:.3f}  "
            f"entail {vl_acc['entail']:.3f}  "
            f"prereq {vl_acc['prerequisite']:.3f}]"
        )

        if vl_acc["overall"] > best_val_acc:
            best_val_acc = vl_acc["overall"]
            if args.save_path:
                torch.save(dep_model.state_dict(), args.save_path)
                log.info(f"  → saved checkpoint to {args.save_path}")

    log.info(f"Relation training complete. Best val accuracy: {best_val_acc:.4f}")
    _run_qa_phase(dep_model, args, tokenizer, device)


def _run_qa_phase(dep_model, args, tokenizer, device):
    """Phase 2: QA post-training. Shared by both --epochs 0 and normal paths."""
    if not args.qa_path:
        return

    if not args.qa_docs_path:
        log.error("--qa-path requires --qa-docs-path (novelqa_docs.jsonl). Skipping QA phase.")
        return

    log.info(f"Loading NovelQA dataset: docs={args.qa_docs_path}  qa={args.qa_path}")
    qa_full = NovelQADataset(
        docs_path=args.qa_docs_path,
        qa_path=args.qa_path,
        tokenizer=tokenizer,
        num_chunks=args.num_paragraphs,
        max_chunk_tokens=args.max_chunk_tokens,
        use_pseudo_labels=args.pseudo_labels,
    )
    n_qa_val = max(1, int(len(qa_full) * 0.1))
    qa_train_ds, qa_val_ds = random_split(qa_full, [len(qa_full) - n_qa_val, n_qa_val])

    qa_train_loader = DataLoader(
        qa_train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=qa_collate_fn, num_workers=0,
    )
    qa_val_loader = DataLoader(
        qa_val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=qa_collate_fn, num_workers=0,
    )
    log.info(f"NovelQA: {len(qa_train_ds)} train / {len(qa_val_ds)} val examples")

    qa_model = QASupervisedDependencyModel(
        dep_model=dep_model,
        evidence_weight=args.evidence_weight,
        answer_weight=args.answer_weight,
    ).to(device)

    qa_trainable = [p for p in qa_model.parameters() if p.requires_grad]
    qa_optimizer = optim.AdamW(qa_trainable, lr=args.qa_lr, weight_decay=0.01)
    qa_scheduler = optim.lr_scheduler.CosineAnnealingLR(qa_optimizer, T_max=args.qa_epochs)

    best_qa_ans_acc = 0.0
    for epoch in range(1, args.qa_epochs + 1):
        tr_loss, tr_ev, tr_ans = run_qa_epoch(qa_model, qa_train_loader, qa_optimizer, device, train=True)
        vl_loss, vl_ev, vl_ans = run_qa_epoch(qa_model, qa_val_loader,   qa_optimizer, device, train=False)
        qa_scheduler.step()

        log.info(
            f"[QA] Epoch {epoch:>3}/{args.qa_epochs}  "
            f"train loss {tr_loss:.4f}  ev {tr_ev:.4f}  ans {tr_ans:.4f}  |  "
            f"val loss {vl_loss:.4f}  ev {vl_ev:.4f}  ans {vl_ans:.4f}"
        )

        if vl_ans > best_qa_ans_acc:
            best_qa_ans_acc = vl_ans
            if args.save_path:
                qa_save = args.save_path.replace(".pt", "_qa.pt")
                torch.save(qa_model.state_dict(), qa_save)
                log.info(f"  → saved QA checkpoint to {qa_save}")

    log.info(f"QA post-training complete. Best val answer accuracy: {best_qa_ans_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ChunkDependencyModel on teacher-labeled relation data"
    )

    # Backbone / base model
    parser.add_argument("--model", default="/mnt/raid0hdd1/liang/models/Llama-3.2-1B-Instruct",
                        help="HuggingFace backbone model name or local path")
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

    # Data — relation training
    parser.add_argument("--data-path", default=None,
                        help="JSONL corpus (same format as train.py)")
    parser.add_argument("--labels-path", default=None,
                        help="JSONL teacher labels from label_data.py")
    parser.add_argument("--num-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-tokens", type=int, default=256)
    parser.add_argument("--synthetic-docs", type=int, default=300)

    # Data — QA post-training
    parser.add_argument("--qa-path", default=None,
                        help="novelqa_qa.jsonl from download_data.py (enables QA phase)")
    parser.add_argument("--qa-docs-path", default=None,
                        help="novelqa_docs.jsonl from download_data.py (novel texts for QA)")
    parser.add_argument("--pseudo-labels", action="store_true",
                        help="Derive relation pseudo-labels from evidence mask during QA training")

    # Training — relation phase
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="/mnt/raid0hdd1/liang/trained_model/dep_model.pt",
                        help="Base path for checkpoints; QA checkpoint gets _qa suffix")

    # Training — QA post-training phase
    parser.add_argument("--qa-epochs", type=int, default=5,
                        help="Epochs for QA post-training phase")
    parser.add_argument("--qa-lr", type=float, default=5e-5,
                        help="Learning rate for QA post-training (typically lower)")
    parser.add_argument("--evidence-weight", type=float, default=1.0,
                        help="Loss weight for evidence retrieval (BCE)")
    parser.add_argument("--answer-weight", type=float, default=1.0,
                        help="Loss weight for answer prediction (CE)")

    main(parser.parse_args())
