"""
train_dag.py — DAG-based subgraph training and transfer evaluation.

Phase 0: optional base checkpoint loading.
Phase 1: DAG training with Gumbel-Softmax node selection.
Phase 2: transfer evaluation with hard subgraph selection.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from transformers import AutoTokenizer

from evaluate_transfer import eval_docnli, eval_qasper, eval_qmsum, eval_quality
from segment_attention.config import ModelConfig
from segment_attention.data.qa_dataset import NovelQADataset, qa_collate_fn
from segment_attention.data.transfer_dataset import get_transfer_dataset, transfer_collate_fn
from segment_attention.tasks.dag_subgraph import DAGTrainingModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


class SyntheticDAGQADataset(Dataset[dict[str, torch.Tensor]]):
    """Synthetic QA data for smoke-testing DAG training."""

    def __init__(
        self,
        tokenizer,
        num_docs: int,
        num_chunks: int,
        max_chunk_tokens: int,
    ):
        self.examples = []
        for d in range(num_docs):
            chunks = [
                (
                    f"Document {d}, paragraph {p}. "
                    f"This section discusses topic {p}. "
                    f"Signal token DOC{d}_PARA{p}."
                )
                for p in range(num_chunks)
            ]

            answer_idx = d % 4
            question = f"Which option matches document {d} evidence?"
            options = [
                f"Evidence is in paragraph {answer_idx}.",
                f"Evidence is in paragraph {(answer_idx + 1) % num_chunks}.",
                f"Evidence is in paragraph {(answer_idx + 2) % num_chunks}.",
                f"Evidence is in paragraph {(answer_idx + 3) % num_chunks}.",
            ]

            chunk_enc = tokenizer(
                chunks,
                max_length=max_chunk_tokens,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            q_enc = tokenizer(
                question,
                max_length=128,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            opt_enc = tokenizer(
                options,
                max_length=64,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            evidence_mask = torch.zeros(num_chunks, dtype=torch.long)
            evidence_mask[answer_idx % num_chunks] = 1

            self.examples.append({
                "input_ids": chunk_enc["input_ids"],
                "attention_mask": chunk_enc["attention_mask"],
                "question_ids": q_enc["input_ids"].squeeze(0),
                "question_mask": q_enc["attention_mask"].squeeze(0),
                "option_ids": opt_enc["input_ids"],
                "option_mask": opt_enc["attention_mask"],
                "answer": torch.tensor(answer_idx, dtype=torch.long),
                "evidence_mask": evidence_mask,
            })

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.examples[idx]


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
        cda_dropout=args.dropout,
        dag_budget_ratio=args.dag_budget_ratio,
        dag_lambda=args.dag_lambda,
        dag_budget_weight=args.dag_budget_weight,
        dag_gumbel_tau_start=args.tau_start,
        dag_gumbel_tau_end=args.tau_end,
        dag_task_mode="qa",
    )


def _extract_base_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    prefixes = [
        "base_model.",
        "dep_model.base_model.",
    ]
    out = {}
    for k, v in state.items():
        for pref in prefixes:
            if k.startswith(pref):
                out[k.replace(pref, "", 1)] = v
                break
    return out


def load_base_checkpoint(model: DAGTrainingModel, checkpoint_path: Optional[str]) -> None:
    if not checkpoint_path:
        return
    log.info(f"Loading base checkpoint: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu")
    base_state = _extract_base_state(state)
    if base_state:
        model.base_model.load_state_dict(base_state, strict=False)
        log.info("Loaded base_model.* weights into DAG model backbone stack.")
    else:
        model.base_model.load_state_dict(state, strict=False)
        log.info("Loaded checkpoint directly into SegmentAttentionModel.")


def tau_schedule(epoch: int, total_epochs: int, tau_start: float, tau_end: float) -> float:
    if total_epochs <= 1:
        return tau_end
    ratio = (epoch - 1) / (total_epochs - 1)
    return tau_start + (tau_end - tau_start) * ratio


def run_epoch(model, loader, optimizer, device, tau: float, train: bool):
    model.train(train)
    total_loss = total_ev_acc = total_ans_acc = total_keep = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                num_paragraphs=batch["num_paragraphs"],
                question_ids=batch["question_ids"].to(device),
                question_mask=batch["question_mask"].to(device),
                option_ids=batch["option_ids"].to(device),
                option_mask=batch["option_mask"].to(device),
                answer=batch["answer"].to(device),
                evidence_mask=batch["evidence_mask"].to(device),
                relation_labels=batch.get("pseudo_labels").to(device) if "pseudo_labels" in batch else None,
                task_mode="qa",
                selection_strategy="dag",
                tau=tau,
                hard_selection=(not train),
                evidence_weight=1.0,
                relation_weight=1.0,
            )

            if train:
                optimizer.zero_grad()
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    1.0,
                )
                optimizer.step()

            ev_pred = (out["relevance_scores"] > 0).long()
            ev_gold = batch["evidence_mask"].to(device)
            ev_acc = (ev_pred == ev_gold).float().mean().item()

            ans_pred = out["answer_logits"].argmax(dim=-1)
            ans_gold = batch["answer"].to(device)
            ans_acc = (ans_pred == ans_gold).float().mean().item()

            keep_ratio = out["selected_mask"].mean().item()

            total_loss += out["loss"].item()
            total_ev_acc += ev_acc
            total_ans_acc += ans_acc
            total_keep += keep_ratio
            n_batches += 1

    return {
        "loss": total_loss / max(1, n_batches),
        "evidence_acc": total_ev_acc / max(1, n_batches),
        "answer_acc": total_ans_acc / max(1, n_batches),
        "keep_ratio": total_keep / max(1, n_batches),
    }


def run_transfer_phase(model, tokenizer, config, args, device):
    log.info("Phase 2 — cross-task transfer evaluation (DAG strategy)")

    eval_specs = {
        "qasper": eval_qasper,
        "qmsum": eval_qmsum,
        "docnli": eval_docnli,
        "quality": eval_quality,
    }

    for name, fn in eval_specs.items():
        ds = get_transfer_dataset(
            name=name,
            tokenizer=tokenizer,
            config=config,
            split=args.transfer_split,
            max_samples=args.transfer_max_samples,
        )
        if len(ds) == 0:
            log.warning(f"Transfer {name}: skipped (dataset unavailable/empty)")
            continue
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=transfer_collate_fn,
            num_workers=0,
        )
        metrics = fn(model, loader, device, strategy="dag", tau=args.tau_end)
        pretty = "  ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        log.info(f"Transfer {name}: {pretty}")


def main(args):
    device = torch.device(args.device)

    log.info(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = build_config(args)
    model = DAGTrainingModel(config).to(device)
    load_base_checkpoint(model, args.base_checkpoint)

    # Phase 1 data
    if args.synthetic or not (args.qa_path and args.qa_docs_path):
        log.info("Using synthetic DAG QA dataset.")
        full_ds = SyntheticDAGQADataset(
            tokenizer=tokenizer,
            num_docs=args.synthetic_docs,
            num_chunks=args.num_paragraphs,
            max_chunk_tokens=args.max_chunk_tokens,
        )
    else:
        log.info(f"Loading NovelQA dataset: docs={args.qa_docs_path} qa={args.qa_path}")
        full_ds = NovelQADataset(
            docs_path=args.qa_docs_path,
            qa_path=args.qa_path,
            tokenizer=tokenizer,
            num_chunks=args.num_paragraphs,
            max_chunk_tokens=args.max_chunk_tokens,
            use_pseudo_labels=True,
        )

    if len(full_ds) == 0:
        raise RuntimeError("Training dataset is empty; cannot run DAG training.")

    n_val = max(1, int(len(full_ds) * 0.1))
    n_train = max(1, len(full_ds) - n_val)
    train_ds, val_ds = random_split(full_ds, [n_train, len(full_ds) - n_train])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=qa_collate_fn,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=qa_collate_fn,
        num_workers=0,
    )

    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    # Phase 1 training
    best_val = -1.0
    for epoch in range(1, args.epochs + 1):
        tau = tau_schedule(epoch, args.epochs, args.tau_start, args.tau_end)
        tr = run_epoch(model, train_loader, optimizer, device, tau=tau, train=True)
        vl = run_epoch(model, val_loader, optimizer, device, tau=tau, train=False)
        scheduler.step()

        log.info(
            f"[DAG] Epoch {epoch:>3}/{args.epochs}  tau={tau:.3f}  "
            f"train loss {tr['loss']:.4f} ev {tr['evidence_acc']:.4f} ans {tr['answer_acc']:.4f} keep {tr['keep_ratio']:.4f}  |  "
            f"val loss {vl['loss']:.4f} ev {vl['evidence_acc']:.4f} ans {vl['answer_acc']:.4f} keep {vl['keep_ratio']:.4f}"
        )

        if vl["answer_acc"] > best_val:
            best_val = vl["answer_acc"]
            if args.save_path:
                try:
                    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), args.save_path)
                    log.info(f"  → saved checkpoint to {args.save_path}")
                except OSError as exc:
                    log.warning(f"Could not save checkpoint to {args.save_path}: {exc}")

    log.info(f"Phase 1 complete. Best validation answer accuracy: {best_val:.4f}")

    # Phase 2 transfer
    if args.run_transfer:
        run_transfer_phase(model, tokenizer, config, args, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DAG subgraph model")

    # Backbone/base
    parser.add_argument("--model", default="/mnt/raid0hdd1/liang/models/Llama-3.2-1B-Instruct")
    parser.add_argument("--base-checkpoint", default=None,
                        help="Optional pre-trained base checkpoint from train.py/train_dependency.py")

    # Architecture
    parser.add_argument("--num-slots", type=int, default=4)
    parser.add_argument("--seg-dim", type=int, default=512)
    parser.add_argument("--seg-heads", type=int, default=8)
    parser.add_argument("--seg-layers", type=int, default=4)
    parser.add_argument("--cda-heads", type=int, default=4)
    parser.add_argument("--cda-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    # DAG
    parser.add_argument("--dag-budget-ratio", type=float, default=0.5)
    parser.add_argument("--dag-lambda", type=float, default=0.1)
    parser.add_argument("--dag-budget-weight", type=float, default=1.0)
    parser.add_argument("--tau-start", type=float, default=1.0)
    parser.add_argument("--tau-end", type=float, default=0.1)

    # Data
    parser.add_argument("--qa-path", default=None)
    parser.add_argument("--qa-docs-path", default=None)
    parser.add_argument("--num-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-tokens", type=int, default=256)
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic dataset mode")
    parser.add_argument("--synthetic-docs", type=int, default=300)

    # Training
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="checkpoints/dag_model.pt")

    # Transfer phase
    parser.add_argument("--run-transfer", action="store_true", help="Run transfer phase after training")
    parser.add_argument("--transfer-split", default="validation")
    parser.add_argument("--transfer-max-samples", type=int, default=200)

    main(parser.parse_args())
