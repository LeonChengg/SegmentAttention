"""
A/B test: compare RoPE configurations on paragraph ordering task.

Pre-computes backbone outputs once (frozen, identical across configs),
then trains only the lightweight modules per config on cached hidden states.

Usage:
    python rope_ab_test.py
    python rope_ab_test.py --epochs 10 --docs 50
"""

import argparse
import copy
import itertools
import time
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer

from segment_attention.backbone import FrozenBackbone
from segment_attention.config import ModelConfig
from segment_attention.data.dataset import ParagraphOrderingDataset, collate_fn
from segment_attention.segment_transformer import SegmentTransformer
from segment_attention.slot_extractor import SlotExtractor
from segment_attention.tasks.paragraph_ordering import PairwiseOrderingHead


CONFIGS: Dict[str, Dict[str, Any]] = {
    "A: interleave θ=10k (baseline)": {
        "rope_style": "interleave",
        "rope_theta": 10000.0,
        "rope_scaling": None,
    },
    "B: half θ=10k (Qwen2-style)": {
        "rope_style": "half",
        "rope_theta": 10000.0,
        "rope_scaling": None,
    },
    "C: interleave θ=500k (LLaMA3)": {
        "rope_style": "interleave",
        "rope_theta": 500000.0,
        "rope_scaling": None,
    },
    "D: interleave θ=10k NTK×4": {
        "rope_style": "interleave",
        "rope_theta": 10000.0,
        "rope_scaling": {"type": "ntk", "factor": 4.0},
    },
}


def make_synthetic_documents(num_docs, paragraphs_per_doc, sentences_per_para=5):
    docs = []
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


class LightweightOrderingModel(nn.Module):
    """Slot extractor + segment transformer + ordering head, no backbone."""

    def __init__(self, backbone_dim, config, rope_overrides):
        super().__init__()
        self.num_slots = config.num_slots

        self.slot_extractor = SlotExtractor(
            input_dim=backbone_dim,
            slot_dim=config.seg_hidden_dim,
            num_slots=config.num_slots,
            num_heads=config.slot_attn_heads,
            dropout=config.seg_dropout,
        )

        self.segment_transformer = SegmentTransformer(
            hidden_dim=config.seg_hidden_dim,
            num_heads=config.seg_num_heads,
            num_layers=config.seg_num_layers,
            ffn_dim=config.seg_ffn_dim,
            dropout=config.seg_dropout,
            max_paragraphs=config.seg_max_paragraphs,
            num_slots=config.num_slots,
            rope_theta=rope_overrides["rope_theta"],
            rope_style=rope_overrides["rope_style"],
            rope_scaling=rope_overrides["rope_scaling"],
        )

        self.ordering_head = PairwiseOrderingHead(
            hidden_dim=config.seg_hidden_dim,
            dropout=config.seg_dropout,
        )

    def forward(self, hidden_states, attention_mask, num_paragraphs, original_positions):
        BN = hidden_states.shape[0]
        B = BN // num_paragraphs
        K = self.num_slots
        N = num_paragraphs

        key_padding_mask = attention_mask == 0
        slots = self.slot_extractor(hidden_states, key_padding_mask)
        slots = slots.reshape(B, N, K, -1).reshape(B, N * K, -1)
        seg_out = self.segment_transformer(slots, N)
        para_repr = seg_out.reshape(B, N, K, -1).mean(dim=2)

        logits, pairs = self.ordering_head(para_repr)

        labels = []
        for i, j in pairs:
            labels.append((original_positions[:, i] < original_positions[:, j]).float())
        labels = torch.stack(labels, dim=1)

        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        return {"loss": loss, "logits": logits, "pairs": pairs}


def pairwise_accuracy(logits, pairs, original_positions):
    probs = torch.sigmoid(logits)
    correct = total = 0
    for k, (i, j) in enumerate(pairs):
        label = (original_positions[:, i] < original_positions[:, j]).float()
        pred = (probs[:, k] > 0.5).float()
        correct += (pred == label).sum().item()
        total += label.numel()
    return correct / total if total > 0 else 0.0


def run_epoch_cached(model, hidden_batches, mask_batches, pos_batches, num_paragraphs,
                     optimizer, train):
    model.train(train)
    total_loss = total_acc = n = 0
    target_dtype = next(model.slot_extractor.parameters()).dtype

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for hidden, mask, positions in zip(hidden_batches, mask_batches, pos_batches):
            hidden = hidden.to(dtype=target_dtype)
            outputs = model(hidden, mask, num_paragraphs, positions)
            loss = outputs["loss"]

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            acc = pairwise_accuracy(outputs["logits"], outputs["pairs"], positions)
            total_loss += loss.item()
            total_acc += acc
            n += 1

    return total_loss / max(n, 1), total_acc / max(n, 1)


def run_single_config(config_name, rope_overrides, base_config, backbone_dim,
                      train_data, val_data, num_paragraphs, epochs, lr, seed):
    torch.manual_seed(seed)

    model = LightweightOrderingModel(backbone_dim, base_config, rope_overrides)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_h, train_m, train_p = train_data
    val_h, val_m, val_p = val_data

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch_cached(
            model, train_h, train_m, train_p, num_paragraphs, optimizer, train=True)
        vl_loss, vl_acc = run_epoch_cached(
            model, val_h, val_m, val_p, num_paragraphs, optimizer, train=False)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)
        history["epoch_time"].append(elapsed)

        print(
            f"  [{config_name}] E{epoch}/{epochs}  "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f}  "
            f"vl_loss={vl_loss:.4f} vl_acc={vl_acc:.4f}  "
            f"({elapsed:.1f}s)",
            flush=True,
        )

    return history


def print_comparison_table(all_results, epochs):
    print("\n" + "=" * 110)
    print("VAL ACCURACY PER EPOCH")
    print("=" * 110)

    header = f"{'Config':<38}"
    for e in range(1, epochs + 1):
        header += f"  E{e:>2}"
    header += "    Best  Final"
    print(header)
    print("-" * 110)

    for name, hist in all_results.items():
        row = f"{name:<38}"
        for acc in hist["val_acc"]:
            row += f" {acc:>5.1%}"
        best = max(hist["val_acc"])
        final = hist["val_acc"][-1]
        row += f"  {best:>5.1%}  {final:>5.1%}"
        print(row)

    print("\n" + "=" * 110)
    print("TRAIN ACCURACY PER EPOCH")
    print("=" * 110)

    header = f"{'Config':<38}"
    for e in range(1, epochs + 1):
        header += f"  E{e:>2}"
    header += "    Best  Final"
    print(header)
    print("-" * 110)

    for name, hist in all_results.items():
        row = f"{name:<38}"
        for acc in hist["train_acc"]:
            row += f" {acc:>5.1%}"
        best = max(hist["train_acc"])
        final = hist["train_acc"][-1]
        row += f"  {best:>5.1%}  {final:>5.1%}"
        print(row)

    print("\n" + "=" * 110)
    print("VAL LOSS PER EPOCH")
    print("=" * 110)

    header = f"{'Config':<38}"
    for e in range(1, epochs + 1):
        header += f"    E{e:>2}"
    header += "      Best   Final"
    print(header)
    print("-" * 110)

    for name, hist in all_results.items():
        row = f"{name:<38}"
        for loss in hist["val_loss"]:
            row += f" {loss:>6.4f}"
        best = min(hist["val_loss"])
        final = hist["val_loss"][-1]
        row += f"  {best:>6.4f}  {final:>6.4f}"
        print(row)

    print("\n" + "=" * 110)
    print("TIMING (seconds per epoch)")
    print("=" * 110)
    for name, hist in all_results.items():
        avg = sum(hist["epoch_time"]) / len(hist["epoch_time"])
        total = sum(hist["epoch_time"])
        print(f"  {name:<38} avg={avg:.1f}s  total={total:.1f}s")
    print()


def main():
    parser = argparse.ArgumentParser(description="A/B test RoPE configurations")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--docs", type=int, default=30)
    parser.add_argument("--num-paragraphs", type=int, default=6)
    parser.add_argument("--max-chunk-tokens", type=int, default=64)
    parser.add_argument("--num-slots", type=int, default=4)
    parser.add_argument("--seg-dim", type=int, default=256)
    parser.add_argument("--seg-heads", type=int, default=4)
    parser.add_argument("--seg-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    print(f"Loading tokenizer: {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Generating {args.docs} synthetic documents...", flush=True)
    para_lists = make_synthetic_documents(args.docs, args.num_paragraphs + 2)
    texts = ["\n\n".join(paras) for paras in para_lists]

    dataset = ParagraphOrderingDataset(
        texts=texts,
        tokenizer=tokenizer,
        num_chunks=args.num_paragraphs,
        max_chunk_tokens=args.max_chunk_tokens,
    )
    print(f"Dataset: {len(dataset)} examples", flush=True)

    base_config = ModelConfig(
        backbone_model=args.model,
        num_slots=args.num_slots,
        seg_hidden_dim=args.seg_dim,
        seg_num_heads=args.seg_heads,
        seg_num_layers=args.seg_layers,
        seg_ffn_dim=args.seg_dim * 4,
        num_paragraphs=args.num_paragraphs,
        max_chunk_tokens=args.max_chunk_tokens,
    )

    torch.manual_seed(args.seed)
    n_val = max(2, int(len(dataset) * 0.15))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    # Pre-compute backbone once
    print(f"\nLoading backbone: {args.model}", flush=True)
    backbone = FrozenBackbone(model_name=args.model, layer_idx=-1).to(device)
    backbone_dim = backbone.hidden_size
    print(f"Backbone: {backbone_dim}d, frozen", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)

    print("Pre-computing backbone hidden states (one-time)...", flush=True)
    t0 = time.time()

    train_hidden, train_masks, train_pos = [], [], []
    val_hidden, val_masks, val_pos = [], [], []

    with torch.no_grad():
        for i, batch in enumerate(train_loader):
            h = backbone(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            train_hidden.append(h.cpu())
            train_masks.append(batch["attention_mask"])
            train_pos.append(batch["original_positions"])
            print(f"  train batch {i+1}/{len(train_loader)}", flush=True)

        for i, batch in enumerate(val_loader):
            h = backbone(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            val_hidden.append(h.cpu())
            val_masks.append(batch["attention_mask"])
            val_pos.append(batch["original_positions"])

    backbone_time = time.time() - t0
    print(f"Done: {backbone_time:.1f}s ({len(train_hidden)} train + {len(val_hidden)} val batches)\n",
          flush=True)

    del backbone

    num_paragraphs = args.num_paragraphs
    all_results = {}
    total_start = time.time()

    for config_name, rope_overrides in CONFIGS.items():
        print(f"{'='*80}")
        print(f"Running: {config_name}")
        print(f"  style={rope_overrides['rope_style']}  theta={rope_overrides['rope_theta']}"
              f"  scaling={rope_overrides['rope_scaling']}")
        print(f"{'='*80}", flush=True)

        history = run_single_config(
            config_name=config_name,
            rope_overrides=rope_overrides,
            base_config=base_config,
            backbone_dim=backbone_dim,
            train_data=(train_hidden, train_masks, train_pos),
            val_data=(val_hidden, val_masks, val_pos),
            num_paragraphs=num_paragraphs,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
        )
        all_results[config_name] = history
        print()

    total_elapsed = time.time() - total_start
    print(f"Training wall time: {total_elapsed:.0f}s ({total_elapsed/60:.1f}m)")
    print(f"Backbone pre-compute: {backbone_time:.1f}s")

    print_comparison_table(all_results, args.epochs)


if __name__ == "__main__":
    main()
