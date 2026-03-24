"""
Training script for the paragraph ordering task.

Quick start (synthetic data, no GPU required):
    python train.py --model meta-llama/Llama-3.2-1B

With real data (one document per line, paragraphs separated by \\n\\n\\n):
    python train.py --model meta-llama/Llama-3.2-1B --data-path /path/to/docs.txt

Extending to LoRA:
    Edit the "# LoRA" section in build_model() — one function call.

Extending to partial backbone unfreezing:
    Edit the "# Unfreeze" section in build_model().
"""

import argparse
import logging
from pathlib import Path
from typing import List

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer

from segment_attention.config import ModelConfig
from segment_attention.data.dataset import ParagraphOrderingDataset, collate_fn
from segment_attention.model import SegmentAttentionModel
from segment_attention.tasks.paragraph_ordering import ParagraphOrderingModel

# Type alias for a document: a list of paragraph strings in original order.
Document = List[str]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Synthetic data ────────────────────────────────────────────────────────────

def make_synthetic_documents(
    num_docs: int = 300,
    paragraphs_per_doc: int = 10,
    sentences_per_para: int = 5,
) -> List[Document]:
    """
    Generate dummy multi-paragraph documents for smoke-testing.

    Each paragraph contains unique numeric markers so the model *can* learn
    ordering from content alone (useful for sanity-checking).  Replace with
    a real corpus for meaningful experiments.

    Returns:
        List of documents, each document is a list of paragraph strings
        in their original (correct) order.
    """
    docs: List[Document] = []
    for d in range(num_docs):
        paras = []
        for p in range(paragraphs_per_doc):
            sents = [
                f"Document {d}, paragraph {p} begins here.",
                f"This section covers topic number {p * 13 + d % 7}.",
                f"The core argument of section {p} is explained in detail.",
                f"Further evidence for point {p} is presented below.",
                f"Section {p} concludes with a brief summary.",
            ][:sentences_per_para]
            paras.append("  ".join(sents))
        docs.append(paras)
    return docs


# ── Model factory ─────────────────────────────────────────────────────────────

def build_model(args, config: ModelConfig) -> ParagraphOrderingModel:
    """Build and optionally extend the model."""
    base = SegmentAttentionModel(config)

    # ── LoRA (commented out — uncomment to activate) ─────────────────────────
    # base.backbone.enable_lora(
    #     r=8,
    #     lora_alpha=16,
    #     target_modules=["q_proj", "v_proj"],
    #     lora_dropout=0.05,
    #     bias="none",
    #     task_type="FEATURE_EXTRACTION",
    # )

    # ── Partial backbone unfreezing (commented out) ───────────────────────────
    # base.backbone.unfreeze_layers(num_layers=2)

    model = ParagraphOrderingModel(base)

    log.info("Parameter summary:")
    base.parameter_summary()

    return model


# ── Metrics ───────────────────────────────────────────────────────────────────

def pairwise_accuracy(logits, pairs, original_positions) -> float:
    """Fraction of pairwise comparisons predicted correctly."""
    probs = torch.sigmoid(logits)  # [B, P]
    correct = total = 0
    for k, (i, j) in enumerate(pairs):
        label = (original_positions[:, i] < original_positions[:, j]).float()
        pred = (probs[:, k] > 0.5).float()
        correct += (pred == label).sum().item()
        total += label.numel()
    return correct / total if total > 0 else 0.0


# ── Training loop ─────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, device, train: bool):
    model.train(train)
    total_loss = total_acc = n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            original_positions = batch["original_positions"].to(device)
            N = batch["num_paragraphs"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_paragraphs=N,
                original_positions=original_positions,
            )
            loss = outputs["loss"]

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()

            acc = pairwise_accuracy(outputs["logits"], outputs["pairs"], original_positions)
            total_loss += loss.item()
            total_acc += acc
            n_batches += 1

    return total_loss / n_batches, total_acc / n_batches


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args):
    device = torch.device(args.device)

    # Tokenizer
    log.info(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        # LLaMA has no pad token by default — use eos.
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
    )

    # Data
    if args.data_path:
        # Load from JSONL — each line is {"text": "long document...", ...}
        # Chunking is done here using chunking.py (split + pack to token budget).
        log.info(f"Loading and chunking documents from {args.data_path}")
        dataset = ParagraphOrderingDataset.from_jsonl(
            path=args.data_path,
            tokenizer=tokenizer,
            num_chunks=args.num_paragraphs,
            max_chunk_tokens=args.max_chunk_tokens,
        )
    else:
        # Synthetic documents for quick smoke-testing (no corpus needed).
        # Each synthetic "document" is already one paragraph per entry,
        # so we join them into a long-context string for chunking.
        log.info("No --data-path provided; using synthetic documents for testing.")
        para_lists = make_synthetic_documents(
            num_docs=args.synthetic_docs,
            paragraphs_per_doc=args.num_paragraphs + 2,
        )
        # Join paragraph lists into long-context strings so chunking.py can process them.
        texts = ["\n\n".join(paras) for paras in para_lists]
        dataset = ParagraphOrderingDataset(
            texts=texts,
            tokenizer=tokenizer,
            num_chunks=args.num_paragraphs,
            max_chunk_tokens=args.max_chunk_tokens,
        )
    log.info(f"Dataset: {len(dataset)} examples (after filtering)")

    n_val = max(1, int(len(dataset) * 0.1))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    # Model
    model = build_model(args, config).to(device)

    # Optimizer — only trainable parameters (backbone is frozen)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader, optimizer, device, train=False)
        scheduler.step()

        log.info(
            f"Epoch {epoch:>3}/{args.epochs}  "
            f"train loss {tr_loss:.4f}  acc {tr_acc:.4f}  |  "
            f"val loss {vl_loss:.4f}  acc {vl_acc:.4f}"
        )

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            if args.save_path:
                torch.save(model.state_dict(), args.save_path)
                log.info(f"  → saved checkpoint to {args.save_path}")

    log.info(f"Training complete. Best val pairwise accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train paragraph ordering model")

    # Model
    parser.add_argument("--model", default="/mnt/raid0hdd1/liang/models/Llama-3.2-1B-Instruct",
                        help="HuggingFace backbone model name or local path")
    parser.add_argument("--num-slots", type=int, default=4,
                        help="K: slot vectors per paragraph")
    parser.add_argument("--seg-dim", type=int, default=512,
                        help="Segment transformer hidden dim")
    parser.add_argument("--seg-heads", type=int, default=8,
                        help="Segment transformer attention heads")
    parser.add_argument("--seg-layers", type=int, default=4,
                        help="Segment transformer layers")

    # Data
    parser.add_argument("--data-path", default=None,
                        help="Path to text file (docs separated by \\n\\n\\n)")
    parser.add_argument("--num-paragraphs", type=int, default=8,
                        help="N: paragraphs per training example")
    parser.add_argument("--max-chunk-tokens", type=int, default=256,
                        help="Max tokens per paragraph chunk")
    parser.add_argument("--synthetic-docs", type=int, default=300,
                        help="Number of synthetic documents when no --data-path")

    # Training
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="/mnt/raid0hdd1/liang/trained_model/base_model.pt",
                        help="Path to save best model checkpoint (.pt)")

    main(parser.parse_args())
