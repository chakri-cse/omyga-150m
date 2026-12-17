# Omyga-150M

A 149M-parameter decoder-only language model **pretrained from scratch** on ~3B tokens on a single GPU.
This repository holds the full pretraining code: data pipeline, model, training loop, evaluation and Hugging Face export.

**Weights:** [ChakradharS/Omyga-150m-base](https://huggingface.co/ChakradharS/Omyga-150m-base) on Hugging Face.

![Omyga-150M pipeline: data, batching, architecture, training and inference](images/omyga_walkthrough.png)

This is a **base** model: it continues text and does not follow instructions or chat.
Supervised fine-tuning and the KV cache live in a separate project.

| | |
|---|---|
| Parameters | 149,341,696 |
| Training tokens | 2,999,975,936 (~3B) |
| Context length | 4,096 tokens |
| Final validation loss | **3.0848** (perplexity **21.86**) |
| Throughput | ~68.4K tokens/sec (single RTX 5090, BF16) |

## Architecture

A LLaMA-style pre-norm Transformer.

| | |
|---|---|
| Type | Decoder-only Transformer, pre-norm |
| Layers | 22 |
| Hidden size | 640 |
| Attention heads | 10 (head dim 64), 10 KV heads |
| MLP | SwiGLU, 640 → 1,920 → 640 |
| Normalization | RMSNorm (eps 1e-5), plus QK-norm on queries and keys |
| Positions | RoPE (theta 10,000) |
| Embeddings | Tied input/output embeddings (50,257 × 640) |
| Bias / dropout | None / 0.0 |
| Tokenizer | GPT-2 byte-level BPE, vocabulary 50,257 |

Residual output projections are initialized with std `0.02 / sqrt(2 * n_layers)`.
The SwiGLU MLPs hold about half of the parameters (~81M); tying the embeddings saves ~32M.

```
input_ids [B, 4096]
  → embedding (tied)                        [B, 4096, 640]
  → 22 × { x + Attn(RMSNorm(x)); x + SwiGLU(RMSNorm(x)) }
  → final RMSNorm
  → tied head (640 → 50,257)                [B, 4096, 50257]
  → cross-entropy against shifted labels
```

## Data mix

| Source | Hugging Face dataset | Tokens | Share |
|---|---|---|---|
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` (sample-10BT) | 1.35B | 45.0% |
| DCLM Baseline 1.0 | `mlfoundations/dclm-baseline-1.0` | 1.00B | 33.3% |
| FineMath (4+) | `HuggingFaceTB/finemath` (finemath-4plus) | 300M | 10.0% |
| English Wikipedia | `wikimedia/wikipedia` (20231101.en) | 225M | 7.5% |
| OpenWebMath | `open-web-math/open-web-math` | 125M | 4.2% |
| **Total** | | **3.0B** | 100% |

Pipeline (`src/data/`):

1. Tokenize each document with the GPT-2 tokenizer and append EOS (`<|endoftext|>`, id 50256). There are no BOS/PAD tokens.
2. Mix sources proportionally (the least-complete source is filled next).
3. Split train/validation deterministically per document with a Blake2b hash.
4. Write flat `uint16` token shards: 60 training shards of 50M tokens, plus a 3M-token validation shard.
5. At training time, shards are memory-mapped and read as non-overlapping 4,097-token windows (`input = w[:-1]`, `labels = w[1:]`). A seeded sampler shuffles window indices, so the corpus is seen once in random order.

## Training setup

| | |
|---|---|
| Steps | 5,722 optimizer steps |
| Batch | 4 sequences × 32 gradient-accumulation steps × 4,096 tokens = **524,288 tokens per step** |
| Optimizer | AdamW (fused), β1 0.9, β2 0.95, eps 1e-8, weight decay 0.1 |
| Learning rate | linear warmup to 6e-4 over 200 steps, then cosine decay to 6e-5 |
| Gradient clipping | 1.0 |
| Precision | BF16 mixed precision |
| Seed | 42 |
| Peak GPU memory | 27.0 GB |
| Training time | ~12.2 hours (3B tokens at ~68.4K tokens/sec) |

## Results

Validation loss during training:

| Step | 250 | 500 | 1,000 | 2,000 | 2,750 | 5,722 (final) |
|---|---|---|---|---|---|---|
| Val loss | 5.231 | 4.218 | 3.644 | 3.358 | 3.254 | **3.085** |

Loss starts at ~10.96 (close to ln(50,257), i.e. uniform guessing). The final training loss (3.11) and validation loss (3.08) are close, so there is little overfitting.
The full per-step log is published with the weights as `training/metrics.jsonl`.

## Evaluation

0-shot, full test/validation splits. Knowledge tasks are scored by the log-likelihood of each answer choice; `acc_norm` is the mean log-probability per token.

| Benchmark | Metric | Chance | Omyga-150M Base |
|---|---|---|---|
| SciQ | acc_norm | 25% | **65.30** |
| PIQA | acc_norm | 50% | **60.94** |
| ARC-Easy | acc_norm | 25% | **42.55** |
| OpenBookQA | acc_norm | 25% | 28.60 |
| HellaSwag | acc_norm | 25% | 28.26 |
| ARC-Challenge | acc_norm | 25% | 24.40 |
| WinoGrande | acc_norm | 50% | 51.30 |
| Arithmetic (GPT-3 set: 2/3-digit +, −, ×) | greedy exact match | – | 0.85 |
| GSM8K | 5-shot, greedy | – | 1.36 |

SciQ, PIQA and ARC-Easy are clearly above chance. HellaSwag, ARC-Challenge, WinoGrande and OpenBookQA are near chance, which is expected at this size and token budget.

### Limitations

- Base model only: it completes text and does not follow instructions.
- Small model trained on 3B tokens: it often produces incorrect or made-up facts and is weak at reasoning and arithmetic.
- English only. Not intended for production use.

## Folder structure

```
.
├── configs/
│   ├── model_config.py      # architecture (22 layers, d_model 640, ...)
│   ├── train_config.py      # batch, optimizer, LR schedule
│   └── data_config.py       # dataset mixture and token budgets
├── src/
│   ├── model/               # attention, RoPE, layers, model + Transformers wrappers
│   ├── data/                # download, tokenize, mix, split, pack, shard, verify
│   ├── training/            # trainer, optimizer, scheduler, checkpointing
│   ├── evaluation/          # benchmarks, perplexity, completion scoring, loss curves
│   ├── inference/           # checkpoint loader and sampling
│   ├── export/              # Hugging Face export and upload
│   └── tokenizer.py         # GPT-2 tokenizer helpers
├── tests/
│   └── test_huggingface_compat.py   # smoke test for an exported model
├── images/omyga_walkthrough.png
├── main.ipynb               # driver notebook: data → train → eval → export
└── requirements.txt
```

Generated at run time and not tracked in git: `llm_data/` (token shards, ~5.6 GB), `runs/` (checkpoints and metrics), `hf_export*/` (exported models).

## Code walkthrough

New to the code? Read the files in this order. It follows the path the data takes: from raw text, to token shards, through the model and training, to evaluation, generation and export.

```mermaid
flowchart TD
    A["configs/"] --> B["src/tokenizer.py"]

    subgraph DATA["src/data/"]
        C1["prepare.py"] --> C2["mixing.py"]
        C2 --> C3["sharding.py"]
        C3 --> C5["local_dataset.py"]
        C2 -.-> C4["packing.py<br/>(smoke test only)"]
    end

    subgraph MODEL["src/model/"]
        D1["rope.py"] --> D2["layers.py"]
        D2 --> D3["attention.py"]
        D3 --> D4["model.py"]
    end

    B --> C1
    C5 --> D1
    D4 --> E["src/training/trainer.py"]
    E --> F["src/evaluation/"]
    F --> G["src/inference/generate.py"]
    G --> H["src/export/huggingface.py"]
```

1. **`configs/`**: Frozen dataclasses that hold every setting: the model shape (`model_config.py`), the optimizer and schedule (`train_config.py`) and the datasets with their token budgets (`data_config.py`).
2. **`src/tokenizer.py`**: Loads the GPT-2 tokenizer and turns each document into token IDs with one EOS token added at the end.
3. **`src/data/prepare.py`**: The data entry point (`prepare_dataset`). It streams each dataset from Hugging Face, splits documents into train or validation by hash, and writes the token shards into `llm_data/`.
4. **`src/data/mixing.py`**: Defines the `TokenChunk` that flows through the pipeline and the "least-complete source" rule that keeps each dataset at its share of the mix. (`prepare.py` uses the resumable version of this mixer in `resumable.py`.)
5. **`src/data/sharding.py`**: Writes the mixed token stream to disk as fixed-size `uint16` `.bin` shards, saving a checkpoint after each shard so a stopped run can resume.
   - **`src/data/packing.py`** (side branch): Cuts a token stream into 4,097-token windows. Only the pipeline smoke test in `validation.py` uses it; real training reads its windows through `local_dataset.py`.
6. **`src/data/local_dataset.py`**: Memory-maps the shards, reads non-overlapping 4,097-token windows from them, and shuffles the window order with a fixed seed to build the train and validation loaders.
7. **`src/model/rope.py`**: Rotary position embeddings, which tell attention where each token sits in the sequence by rotating the query and key vectors.
8. **`src/model/layers.py`**: The two building blocks: `RMSNorm` (normalization) and `SwiGLU` (the gated feed-forward network).
9. **`src/model/attention.py`**: Causal self-attention with QK-norm and RoPE, so each token can only look at tokens before it; it uses `RMSNorm` from `layers.py` and `RotaryEmbedding` from `rope.py`.
10. **`src/model/model.py`**: Stacks 22 Transformer blocks between a token embedding and a tied output head, and computes the cross-entropy loss when labels are given.
11. **`src/training/trainer.py`**: The training loop (`run_pretraining`). It runs BF16 forward and backward passes with gradient accumulation and clipping, steps the optimizer and LR schedule, runs validation at set intervals, and saves `latest.pt` and `metrics.jsonl` to `runs/`.
12. **`src/evaluation/`**: Measures the trained model: validation perplexity, multiple-choice benchmarks scored by answer log-likelihood, greedy arithmetic, and training loss curves.
13. **`src/inference/generate.py`**: Generates text from a prompt one token at a time, using temperature, top-k and top-p sampling (or greedy decoding).
14. **`src/export/huggingface.py`**: Converts the training checkpoint into a Transformers model folder (safetensors weights, config, tokenizer and model code) and can upload it to the Hugging Face Hub.

## How to run

### Use the trained model

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

repo = "ChakradharS/Omyga-150m-base"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)

inputs = tok("The water cycle is", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=60, do_sample=True, temperature=0.8, top_p=0.95,
                     pad_token_id=tok.eos_token_id)
print(tok.decode(out[0], skip_special_tokens=True))
```

The model uses custom code, so `trust_remote_code=True` is required. Review the code and pin a `revision` for reproducible use.

### Train from scratch

```bash
pip install -r requirements.txt
```

All steps are in `main.ipynb`; run it from the repository root. The main calls are:

```python
# 1. Build token shards into llm_data/ (mode="smoke" for a tiny test run, "full" for 3B tokens)
from src.data.prepare import prepare_dataset
prepare_dataset(output_dir="llm_data", mode="full")

# 2. Pretrain (resumes from runs/llm_150m/latest.pt if present)
from configs.model_config import MODEL_CONFIG
from configs.train_config import TRAIN_CONFIG
from src.training.trainer import run_pretraining
run_pretraining(data_root="llm_data", output_dir="runs/llm_150m",
                model_config=MODEL_CONFIG, train_config=TRAIN_CONFIG, resume=True)

# 3. Evaluate
from src.tokenizer import load_tokenizer
from src.inference.loader import load_trained_model
from src.evaluation.benchmarks import evaluate_benchmarks
tokenizer = load_tokenizer()
model = load_trained_model("runs/llm_150m/latest.pt", MODEL_CONFIG)
evaluate_benchmarks(model, tokenizer, limit=None, include_arithmetic=True)

# 4. Export to Hugging Face format
from src.export.huggingface import export_base_model
export_base_model(checkpoint_path="runs/llm_150m/latest.pt", export_dir="hf_export",
                  model_config=MODEL_CONFIG, metrics_path="runs/llm_150m/metrics.jsonl")
```

The full run needs a GPU with ~27 GB of memory and about 6 GB of disk for the token shards.

To smoke-test an exported model with Transformers:

```bash
python tests/test_huggingface_compat.py hf_export_transformers_v2 --skip-sft
```
