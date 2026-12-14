# Tiny LLM: Production-Grade Quantum Computing Q&A Assistant

A deliberately small, domain-specialized transformer LLM trained to answer quantum computing questions. This project demonstrates end-to-end ML systems engineering: from data collection through production deployment.

**Target Stack:** Mac M2 / 8GB RAM | **Solo Dev Timeline:** 8–12 weeks | **Portfolio Focus:** Systems & MLOps maturity, not model scale

---

## Project Overview

### What This Is
- A 4-layer, 6-head transformer (~3–5MB parameters) trained on curated quantum computing Q&A data.
- A complete ML pipeline: data versioning, training with experiment tracking, evaluation with custom metrics, and API serving.
- Production-ready infrastructure: Docker, CI/CD, structured logging, reproducible configs.

### What This Isn't
- A large language model; by design, this is tiny.
- A general-purpose chatbot; specialized in quantum computing.
- A research project; engineered for clarity and iteration, not novelty.

### Design Philosophy
*Small scope, shipping-focused, production-adjacent.*
- Model size: Fits in ~500MB container, runs inference in <200ms on CPU.
- Infrastructure: Docker Compose (not Kubernetes), GitHub Actions (not enterprise CI), SQLite-friendly.
- Success metric: Show an interviewer a working system, not a paper.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Training Pipeline                  │
│  Data → Preprocess → Train → Eval → Experiment Log  │
└──────────────────┬──────────────────────────────────┘
                   │
                   ↓ (best checkpoint)
            ┌──────────────┐
            │ Model Registry
            │ (GitHub Releases)
            └──────┬───────┘
                   │
                   ↓
      ┌────────────────────────┐
      │  Inference Server      │
      │  (FastAPI)             │
      │  ✓ Load checkpoint     │
      │  ✓ Cache in memory     │
      │  ✓ Structure logging   │
      └────────┬───────────────┘
               │
      ┌────────┴──────────┐
      │                   │
      ↓                   ↓
   REST API          Streamlit UI
   (FastAPI)        (Frontend Demo)
   
   Feedback → Evaluation → Re-train
```

---

## Setup

### Prerequisites
- Python 3.10+
- pip / venv
- Git
- Docker (optional, for containerization)

### Quick Start

```bash
# Clone and navigate
git clone https://github.com/coder-raj369/Tiny-LLM.git
cd Tiny-LLM

# Create environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify setup
make help
```

### Full Setup (All Extras)
```bash
make install-dev
```

---

## Workflow

### 1. Data Preparation
```bash
make data-download   # ~30 MB Quantum Computing Stack Exchange dump -> data/raw/qa_pairs.jsonl
make data-process    # filter, dedupe, 70/15/15 split (seed 42) -> data/processed/{train,val,test}.jsonl
```
Each pair is a question title plus its accepted answer (or its best answer with score ≥ 1),
HTML stripped, code blocks removed, cut at a sentence end before 1,000 characters. The
2024-04 dump gives 8,784 pairs: 6,148 train, 1,317 val, 1,319 test.

**Data license:** Stack Exchange content is [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
from the [Stack Exchange data dump](https://archive.org/details/stackexchange). Every pair keeps
a `source` link to its question for attribution. The data is not committed to this repository.
Without `data/raw/qa_pairs.jsonl`, `make data-process` writes a small demo set instead.

### 2. Training
```bash
make train   # python scripts/train.py --config config.yaml
python scripts/train.py --device mps --name my-run --set model.num_layers=2 --no-publish
```
`--set SECTION.KEY=VALUE` overrides any config value; `--no-publish` keeps the served model.
Each run writes `runs/{run_id}/` (config + results JSON) and `checkpoints/{run_id}/` (per-epoch
checkpoints, `best_model.pt` with its architecture, `tokenizer.json`), evaluates the best epoch on
the test split, and adds a row to `experiments/results_summary.csv` (ranked by validation loss).
With `pip install mlflow` it also logs params and per-epoch losses to `mlruns/` (`mlflow ui`).
Published runs are copied to `checkpoints/best_model.pt` and `checkpoints/tokenizer.json`, which
the API and eval use.

### 3. Evaluation
```bash
make eval    # python -m tiny_llm.eval.evaluator
```
Writes `eval/eval_report.json`: test loss and perplexity, then answers to 200 test questions scored
against the reference answers with BLEU-4, word-overlap F1 and (with `sentence-transformers`)
embedding cosine similarity. With `transformers` installed, the same questions go to
`distilgpt2` zero-shot as a baseline. It also writes `eval/rubric_sheet.csv` (20 answers) for hand
scoring 1–5 on correctness, clarity and coherence; summarise it with
`python -m tiny_llm.eval.evaluator --score-rubric eval/rubric_sheet.csv` (correct = correctness ≥ 4).

### 4. API Serving
```bash
# Start FastAPI server
make serve

# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 5. Frontend Demo
```bash
# Start Streamlit UI (separate terminal)
make frontend

# UI available at http://localhost:8501
```

---

## Project Structure

```
Tiny-LLM/
├── config.yaml                 # Hyperparameters (single source of truth)
├── Makefile                    # Task automation
├── requirements.txt / pyproject.toml
├── Dockerfile / docker-compose.yml
├── scripts/
│   ├── train.py                # Training entry point
│   └── benchmark_api.py        # API latency benchmark
├── tiny_llm/
│   ├── config.py  constants.py  logging_config.py
│   ├── models/                 # transformer.py, tokenizer.py (BPE)
│   ├── data/                   # downloader.py (Stack Exchange), processor.py, loader.py, validator.py
│   ├── training/               # trainer.py (loop, warmup, early stopping), tracking.py (CSV + MLflow)
│   ├── eval/                   # evaluator.py (CLI, baseline, rubric), metrics.py (BLEU, F1)
│   ├── inference/              # model_loader.py, generator.py
│   └── api/                    # server.py (FastAPI), schemas.py, metrics.py
├── frontend/app.py             # Streamlit UI
├── experiments/results_summary.csv  # Every training run, ranked
├── tests/                      # model, API, data pipeline, downloader, metrics
└── .github/workflows/test.yml  # CI: ruff, black, pytest
```

## Status and Results

Everything in the plan is built: real data pipeline, training with run tracking (CSV + optional
MLflow), evaluation (perplexity, BLEU-4, word F1, embedding similarity, distilgpt2 baseline,
rubric sheet), FastAPI server, Streamlit UI, latency benchmark, Docker, CI.

**Training runs** (from [experiments/results_summary.csv](experiments/results_summary.csv), all at
commit `94dd589`, 20 epochs, Apple M2 MPS, ranked by validation loss):

| Run | Layers | LR | Val perplexity | Test perplexity | Params |
|---|---|---|---|---|---|
| deep-6layer | 6 | 1e-3 | 18.24 | 18.74 | 3.5M |
| **main-4layer** (served) | 4 | 1e-3 | 18.97 | 19.47 | 2.6M |
| baseline-2layer | 2 | 1e-3 | 20.57 | 21.14 | 1.7M |
| lr-3e-4 | 4 | 3e-4 | 23.57 | 24.13 | 2.6M |

Validation loss was still falling at epoch 20 in every run, so longer training should help.
(The `minutes` column is wall-clock time; the lr-3e-4 run includes a long pause while the laptop
was idle.)

**Answer quality** (`make eval`, main-4layer, 200 test questions, temperature 1.0, 100 tokens):

| Model | BLEU-4 | Word F1 | Embedding similarity |
|---|---|---|---|
| Tiny LLM (main-4layer) | 1.82 | 0.259 | 0.320 |
| distilgpt2, zero-shot | 1.25 | 0.204 | 0.277 |

**Rubric** (20 test answers, [experiments/rubric_scored_by_claude.csv](experiments/rubric_scored_by_claude.csv);
scored by an AI assistant, not yet by a person): correctness 1.05 / 5, clarity 1.4, coherence 1.2;
**0 of 20 correct**. The model writes fluent-sounding quantum-computing jargon and notation, but
the content is not right.

**Latency** (`scripts/benchmark_api.py`, 20 requests, CPU, M2): 100-token answer p50 207 ms,
p95 229 ms; 32-token answer p95 65 ms.

**Against the spec:**
- <2 s latency on CPU: **met** (p95 0.23 s).
- ≥70% correctness on 50–100 held-out pairs: **not met** (0/20 on the AI-scored rubric). A
  2.6M-parameter model trained from scratch on 6k Q&A pairs learns the domain's language but
  not facts. Closing that gap needs a much larger model or a pretrained one fine-tuned on this
  data; hand-scoring 50–100 answers is still to do.

**Data:** Quantum Computing Stack Exchange, CC BY-SA 4.0 (see Data Preparation above).

## Reproducibility

Every training run is reproducible:

1. **Config is versioned:** [config.yaml](config.yaml) in git
2. **Data split is seeded:** `seed: 42` in config
3. **Checkpoint includes config:** Load any checkpoint, inspect its exact hyperparams
4. **Git commit hash logged:** Know exactly what code produced it

Example:
```bash
# Load run from 3 weeks ago
git checkout abc123
python scripts/train.py --config config.yaml

# Or load a specific checkpoint
python -c "import torch; ckpt = torch.load('checkpoints/run_001/epoch_15.pt'); print(ckpt['config'])"
```

---

## Running Tests

```bash
# Unit tests
make test

# Linting & type checking
make lint

# Format code
make format
```

**Coverage Target:** 70%+ on critical modules (model, training, inference)

---

## Phase 4: Observability & Performance

The API exposes process-local counters at `GET /metrics` in Prometheus text format. The collector tracks total requests, status codes, route counts, and cumulative latency without requiring a metrics database for local development.

```bash
# With the API running in another terminal
python scripts/benchmark_api.py --requests 20
```

The benchmark reports mean, p50, p95 latency, and approximate throughput. Treat those values as machine-specific measurements; record them alongside the model checkpoint and request settings when comparing deployments.

---

## Deployment (Phase 5+)

### Local Dev
```bash
make serve  # API on localhost:8000
make frontend  # UI on localhost:8501
```

### Docker
The image holds the code, not the model: train first (`make train`), then mount `checkpoints/`.
```bash
docker build -t tiny-llm .
docker run -p 8000:8000 -v "$(pwd)/checkpoints:/app/checkpoints:ro" tiny-llm
```

### Docker Compose (API + Streamlit)
```bash
docker-compose up
```

---

## Interview Talking Points

1. **"I scoped the project in a spec."** Exact input/output, acceptance criteria, latency budget, deployment target.
2. **"Data is the bottleneck."** 8.8k Q&A pairs from the Stack Exchange dump: licensed (CC BY-SA), attributed, deduplicated, split with a fixed seed, tokenizer fit on train only.
3. **"Config is king."** Hyperparams live in `config.yaml`; `--set` overrides are logged with every run, and every checkpoint carries its architecture.
4. **"I tracked experiments systematically."** Four runs (2/4/6 layers, two learning rates) ranked in `results_summary.csv`, each tagged with its git commit.
5. **"Eval is more than loss numbers."** Perplexity, BLEU, word F1, embedding similarity, a distilgpt2 baseline, and a correctness rubric that shows the honest result: fluent, but not correct.
6. **"I found and fixed a silent bug."** Labels weren't shifted, so the model learned to copy its input; a regression test now guards next-token targets.
7. **"API & serving are tested and fast."** FastAPI with validation, health/readiness checks, Prometheus-style metrics; p95 229 ms for a 100-token answer on CPU.

---

## License

MIT License. See [LICENSE](LICENSE).

---

**Built with production rigor on a shoestring (M2 + 8GB + free tools).**
