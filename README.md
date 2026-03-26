# SegmentAttention

Paragraph-level attention for long-document understanding, built on top of a frozen pretrained LLM backbone (default: LLaMA-3.2-1B).

---

## Model Architecture

```
Long Document
      │
      ▼  split into paragraphs
┌─────────────────────────────────┐
│  Paragraph 1  │  Paragraph 2  │ … │  Paragraph N  │
└─────────────────────────────────┘
      │  tokenize each paragraph independently
      ▼
┌──────────────────────────────────────────────────────┐
│           Frozen LLM Backbone  (LLaMA-3.2-1B)        │
│   input: [B×N, T]  →  hidden states: [B×N, T, D]     │
└──────────────────────────────────────────────────────┘
      │  K learnable slot queries cross-attend to T tokens
      ▼
┌──────────────────────────────────────────────────────┐
│              Slot Extractor  (per paragraph)          │
│   hidden: [B×N, T, D]  →  slots: [B×N, K, d]         │
└──────────────────────────────────────────────────────┘
      │  reshape to flat slot sequence
      ▼  [B, N×K, d]
┌──────────────────────────────────────────────────────┐
│         Segment-level Transformer  (new module)       │
│  self-attention with RoPE at paragraph granularity    │
│  all K slots in paragraph i share position i          │
│   [B, N×K, d]  →  [B, N×K, d]                        │
└──────────────────────────────────────────────────────┘
      │  mean-pool K slots per paragraph
      ▼  [B, N, d]
┌──────────────────────────────────────────────────────┐
│         Task Head  (pairwise ordering)                │
│  for each pair (i,j): predict P(i before j)           │
│  loss: binary cross-entropy                           │
└──────────────────────────────────────────────────────┘
```

### Key design decisions

| Decision | Choice | Where to change |
|---|---|---|
| Paragraph compression | K learnable slot vectors via cross-attention (Perceiver-style) | `slot_extractor.py` |
| Slot count K | 4 (default) | `ModelConfig.num_slots` |
| Segment-level position | Paragraph index (all K slots in paragraph i share position i) | `segment_transformer.py · _get_freqs_for_sequence` |
| RoPE scope | **Only** inside segment-level attention Q/K; backbone RoPE untouched | `rope.py`, `segment_transformer.py` |
| Backbone | Fully frozen by default | `backbone.py · FrozenBackbone` |
| Task | Pairwise paragraph ordering (BCE) | `tasks/paragraph_ordering.py` |

---

## File Structure

```
SegmentAttention/
│
├── segment_attention/              # Core library
│   ├── config.py                   # ModelConfig dataclass — all hyperparameters
│   ├── rope.py                     # RoPE: precompute_freqs_cis + apply_rotary_emb
│   ├── chunking.py                 # Text → paragraph splitting and chunk packing
│   ├── backbone.py                 # Frozen LLM wrapper (FrozenBackbone)
│   ├── slot_extractor.py           # SlotExtractor: K slot vectors per paragraph
│   ├── segment_transformer.py      # SegmentTransformer: RoPE self-attention stack
│   ├── model.py                    # SegmentAttentionModel: wires all components
│   │
│   ├── tasks/
│   │   └── paragraph_ordering.py   # PairwiseOrderingHead + ParagraphOrderingModel
│   │
│   └── data/
│       └── dataset.py              # ParagraphOrderingDataset + collate_fn
│
├── train.py                        # Training loop with argparse
├── download_data.py                # Download NarrativeQA + Wikipedia
└── requirements.txt
```

---

## Setup

### Option A — Docker (recommended)

```bash
# Build image (pass HF_TOKEN for gated datasets like NovelQA)
HF_TOKEN=hf_your_token docker compose build

# Start container (all GPUs, 16G shm, mounts project + models + output)
HF_TOKEN=hf_your_token docker compose up -d

# Enter container
docker exec -it segatt bash
```

Volumes (configurable via env vars):

| Mount | Default | Container path |
|---|---|---|
| Project | `.` | `/workspace/SegmentAttention` |
| Models | `MODELS_DIR` or `/mnt/raid0hdd1/liang/models` | `/workspace/models` |
| Data | `DATA_DIR` or `./data` | `/workspace/SegmentAttention/data` |
| Output | `OUTPUT_DIR` or `./output` | `/workspace/output` |

### Option B — Conda

```bash
conda create -n segatt python=3.11 -y
conda activate segatt
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Data Download

Downloads NarrativeQA (~1,500 long documents: books + movie scripts) and a subset of English Wikipedia, then merges them into `data/combined_docs.txt`.

```bash
# Full download: NarrativeQA + 50k Wikipedia articles
python download_data.py --out-dir data

# Smaller test run
python download_data.py --out-dir data --wiki-max-docs 5000 --min-paragraphs 6

# Wikipedia only
python download_data.py --out-dir data --skip-narrativeqa --wiki-max-docs 20000

# NarrativeQA only
python download_data.py --out-dir data --skip-wikipedia
```

Output files (JSON Lines — one document per line):

| File | Contents |
|---|---|
| `data/narrativeqa.jsonl` | NarrativeQA documents |
| `data/wikipedia.jsonl` | Wikipedia articles |
| `data/combined.jsonl` | Merged + shuffled **(use this for training)** |

Each line is a JSON object:
```json
{"source": "wikipedia", "doc_id": "12345", "title": "...", "paragraphs": ["para1", "para2", ...]}
```
The `paragraphs` list is already split and cleaned — the dataset reads it directly without further text processing.

---

## Training

### Docker training (recommended)

All commands below assume you are inside the container (`docker exec -it segatt bash`).
Logs are redirected to `/workspace/output/` which persists on the host via the output volume mount.

```bash
# Phase 0 — paragraph ordering pre-training
python train.py \
  --model /workspace/models/Llama-3.2-1B-Instruct \
  --data-path data/combined.jsonl \
  --num-paragraphs 8 \
  --max-chunk-tokens 256 \
  --batch-size 2 \
  --epochs 10 \
  --save-path /workspace/output/base_model.pt \
  2>&1 | tee /workspace/output/train_phase0.log

# Phase 1+2 — dependency + QA training (requires labels from label_data.py)
python train_dependency.py \
  --model /workspace/models/Llama-3.2-1B-Instruct \
  --base-checkpoint /workspace/output/base_model.pt \
  --data-path data/combined.jsonl \
  --labels-path data/labels.jsonl \
  --qa-path data/combined_qa.jsonl \
  --qa-docs-path data/combined.jsonl \
  --num-paragraphs 8 \
  --max-chunk-tokens 256 \
  --batch-size 2 \
  --epochs 10 \
  --save-path /workspace/output/dep_model.pt \
  2>&1 | tee /workspace/output/train_phase1.log
```

Or run from outside the container:

```bash
docker exec segatt bash -c 'python train.py \
  --model /workspace/models/Llama-3.2-1B-Instruct \
  --data-path data/combined.jsonl \
  --num-paragraphs 8 \
  --batch-size 2 \
  --epochs 10 \
  --save-path /workspace/output/base_model.pt \
  2>&1 | tee /workspace/output/train_phase0.log'
```

### Quick smoke test (synthetic data, no real corpus needed)

```bash
python train.py \
  --model meta-llama/Llama-3.2-1B \
  --synthetic-docs 300 \
  --num-paragraphs 8 \
  --batch-size 2 \
  --epochs 5
```

### Train on downloaded data (conda)

```bash
python train.py \
  --model meta-llama/Llama-3.2-1B \
  --data-path data/combined.jsonl \
  --num-paragraphs 8 \
  --max-chunk-tokens 256 \
  --batch-size 2 \
  --epochs 20 \
  --save-path checkpoints/best.pt
```

### Full argument reference

| Argument | Default | Description |
|---|---|---|
| `--model` | `meta-llama/Llama-3.2-1B` | HuggingFace backbone model |
| `--data-path` | *(synthetic)* | Path to `.txt` corpus file |
| `--num-paragraphs` | `8` | N paragraphs per training example |
| `--max-chunk-tokens` | `256` | Token budget per paragraph |
| `--num-slots` | `4` | K slot vectors per paragraph |
| `--seg-dim` | `512` | Segment transformer hidden size |
| `--seg-heads` | `8` | Segment transformer attention heads |
| `--seg-layers` | `4` | Segment transformer layers |
| `--batch-size` | `2` | Documents per batch |
| `--epochs` | `10` | Training epochs |
| `--lr` | `1e-4` | AdamW learning rate |
| `--device` | auto | `cuda` / `cpu` |
| `--save-path` | *(none)* | Path to save best checkpoint |
| `--synthetic-docs` | `300` | Docs to generate when no `--data-path` |

### What is trained

By default only the **new modules** are trained; the backbone is fully frozen:

| Module | Trainable |
|---|---|
| LLaMA backbone | ❌ frozen |
| Slot extractor (cross-attn + FFN) | ✅ |
| Segment transformer (all layers) | ✅ |
| Pairwise ordering head | ✅ |

---

## Extending the Model

### LoRA on backbone

Uncomment the LoRA block in `train.py · build_model()`:

```python
base.backbone.enable_lora(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="FEATURE_EXTRACTION",
)
```

Requires `pip install peft`.

### Partial backbone unfreezing

```python
base.backbone.unfreeze_layers(num_layers=2)   # unfreeze top-2 transformer layers
```

### Changing the RoPE position scheme

In `segment_transformer.py · SegmentTransformer._get_freqs_for_sequence`:

```python
# Current: all K slots in paragraph i share position i
freqs = freqs.unsqueeze(1).expand(-1, K, -1).reshape(num_paragraphs * K, -1)

# Ablation: unique position per slot → positions 0, 1, 2, …, N*K-1
freqs = self.freqs_cis[:num_paragraphs * K]
```

### Local-window ordering

In `tasks/paragraph_ordering.py · PairwiseOrderingHead.forward`, replace:

```python
pairs = list(itertools.combinations(range(N), 2))   # all pairs
```

with a window-restricted set:

```python
window = 3
pairs = [(i, j) for i in range(N) for j in range(i+1, min(i+window+1, N))]
```

### Extracting a different backbone layer

```python
# In ModelConfig:
backbone_layer = 16   # use output of layer 16 instead of the final layer
```

---

## Tensor Shape Reference

| Variable | Shape | Description |
|---|---|---|
| `B` | scalar | batch size (documents) |
| `N` | scalar | paragraphs per document |
| `K` | scalar | slots per paragraph (`num_slots`) |
| `T` | scalar | tokens per paragraph (`max_chunk_tokens`) |
| `D` | scalar | backbone hidden size (2048 for LLaMA-3.2-1B) |
| `d` | scalar | segment transformer hidden size (`seg_hidden_dim`) |
| `input_ids` | `[B×N, T]` | tokenised paragraphs, all stacked in batch dim |
| `hidden_states` | `[B×N, T, D]` | backbone output |
| `slots` (pre-reshape) | `[B×N, K, d]` | slot extractor output |
| `slots` (post-reshape) | `[B, N×K, d]` | flat slot sequence for segment transformer |
| `segment_output` | `[B, N×K, d]` | segment transformer output |
| `para_repr` | `[B, N, d]` | mean-pooled paragraph vectors |
| `logits` | `[B, C(N,2)]` | pairwise ordering logits |
