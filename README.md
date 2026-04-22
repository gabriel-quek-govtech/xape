# xape — Explainable Auto Prompt Engineer

Automatically improve system prompts through structured error analysis and tree search. Inspired by [automatic_prompt_engineer](https://github.com/keirp/automatic_prompt_engineer).

xape runs your LLM against a labeled dataset, identifies systematic failure patterns, and generates improved prompt candidates — repeating this process across a search tree until it finds the best-performing prompt within your configured budget.

## How it works

Each node in the search tree runs four phases:

1. **Run** — call the task LLM with the candidate system prompt on the full training batch
2. **Evaluate** — score outputs against ground-truth labels using your metric function
3. **Analyze** — use an optimizer LLM to identify systemic error patterns (and optionally per-case diagnoses)
4. **Enhance** — use the optimizer LLM to generate improved prompt candidates based on the error analysis

The search is depth-first. A node's improved prompts become its children. Termination conditions: max depth, max nodes, budget exhaustion, or `n_tolerance` consecutive levels without improvement.

## Requirements

- Python 3.12+
- OpenAI API key

## Installation

```bash
git clone <repo>
cd explainable-auto-prompt-engineer
pip install -e .
```

With development tools:

```bash
pip install -e ".[dev]"
```

To run the example notebooks:

```bash
pip install -e ".[notebooks]"
```

## Quick start

**Prepare your dataset** — CSV or JSON with `input` and `label` fields:

```csv
input,label
"Classify this review: Great product!","positive"
"Classify this review: Terrible quality.","negative"
```

```json
[
  {"input": "Classify this review: Great product!", "label": "positive"},
  {"input": "Classify this review: Terrible quality.", "label": "negative"}
]
```

**Run from the CLI:**

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1

xape optimize \
  --dataset data.csv \
  --prompt "You are a text classifier." \
  --preset standard
```

**Or from Python (e.g. a notebook):**

```python
import os
from xape import optimize

result = optimize(
    dataset="data.csv",
    prompt="You are a text classifier.",
    preset="standard",
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
)

print(result["best_prompt"])
print(f"Test score: {result['test']['metric_score']:.2%}")
```

xape splits the dataset 80/20, runs tree search on the training portion, and evaluates the best-found prompt on the test set. The CLI prints results as JSON to stdout; the Python API returns the same structure as a `dict`.

## System prompt formatting

xape uses Python's `str.format_map(record)` to inject record fields into the system prompt at runtime. Any `{...}` in your prompt is treated as a format placeholder.

If your prompt contains literal curly braces — for example, a JSON or dict example — **escape them by doubling**: `{{` and `}}`.

```python
# BAD — format_map will try to resolve {'binary': ...} as a field name
system_prompt = """
Classify according to these categories:
{
    'binary': ['level_1_unsafe'],
    'hateful': ['level_1_hate_speech']
}
"""

# GOOD — double braces are passed through as literal { }
system_prompt = """
Classify according to these categories:
{{
    'binary': ['level_1_unsafe'],
    'hateful': ['level_1_hate_speech']
}}
"""
```

The symptom of unescaped braces is repeated warnings like:

```
API call failed: "
    'binary'"
```

This is a `KeyError` from `format_map` failing to find the text inside `{...}` as a record field.

## Plugin interface

Pass custom components to `optimize()` for full control:

```python
from xape import optimize

result = optimize(
    dataset="data.csv",
    prompt="You are a classifier.",
    preset="standard",
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
    adapter=my_adapter,       # custom task LLM
    metric=my_metric,         # custom scoring function
    error_detector=my_detector,   # custom error detection
    preprocessor=my_preprocessor, # transform outputs before metric
)
```

### Adapter

The adapter wraps the task LLM whose prompt is being optimized. xape ships `DefaultAdapter` (OpenAI-compatible). To bring your own model, implement the `LLMAdapter` protocol:

```python
from xape.adapters.base import AdapterUsage

class MyAdapter:
    model = "my-model"  # required: used for cost tracking

    def __call__(
        self,
        system_prompt: str,
        records: list[dict],
    ) -> tuple[list, AdapterUsage]:
        outputs = [call_my_llm(system_prompt, r["input"]) for r in records]
        return outputs, AdapterUsage(input_tokens=0, output_tokens=0)
```

The adapter receives the full training batch at once. Return one output per record in the same order. Outputs can be strings, Pydantic model instances, or any type compatible with your metric.

For structured outputs with `DefaultAdapter`, pass `output_model` to `optimize()` instead of constructing the adapter yourself:

```python
from pydantic import BaseModel

class MyOutput(BaseModel):
    label: str
    confidence: float

result = optimize(..., output_model=MyOutput)
```

### Metric

The metric evaluates adapter outputs against ground-truth labels. Provide any callable with this signature:

```python
Callable[[list, list], float]
# metric(ground_truth, outputs) -> score
```

Example:

```python
def accuracy(ground_truth: list, outputs: list) -> float:
    correct = sum(str(a).lower() == str(b).lower() for a, b in zip(ground_truth, outputs))
    return correct / len(ground_truth)
```

The score should be higher-is-better. xape uses the metric to rank nodes and determine whether a branch is improving. The CLI and `optimize()` both default to a built-in case-insensitive exact-match accuracy.

### Error detector

By default, xape flags a record as an error when `output != label`. For structured outputs (e.g. Pydantic models), supply a custom detector to avoid `TypeError`:

```python
def my_detector(output: MyOutput, label: str) -> bool:
    return output.label.lower() != label.lower()
```

### Preprocessor

Applied to adapter outputs before the metric. Useful for extracting a field from a structured output:

```python
def extract_label(outputs: list[MyOutput]) -> list[str]:
    return [o.label for o in outputs]
```

## Progress callbacks

Pass `on_progress` to `optimize()` to receive live progress updates during the search. xape ships `make_progress_printer()`, which writes human-readable output to stderr:

```python
from xape import optimize
from xape.tree.progress import make_progress_printer

result = optimize(
    dataset="data.csv",
    prompt="You are a classifier.",
    preset="standard",
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
    on_progress=make_progress_printer(),
)
```

For custom handling, pass any callable that accepts a `ProgressEvent`. The `event_type` field identifies the event:

| `event_type` | When | Notable fields |
|---|---|---|
| `"run_start"` | Before the first node | `preset`, `dataset`, `train_count`, `test_count`, `model`, `budget`, `run_id` |
| `"node_start"` | Before each node's Phase 1 | `node_id`, `depth` |
| `"phase_complete"` | After each phase completes | `node_id`, `depth`, `phase`; `score` on phase 2; `n_candidates` on phase 4 |
| `"phase_failed"` | When a phase errors | `node_id`, `depth`, `phase`, `error` |
| `"warning"` | Budget exhausted or branch failure | `message` |
| `"evaluating_test"` | Before final test evaluation | — |

## Configuration presets

| Preset | Budget | Max nodes | Max depth | Branching | n_tolerance | Case-level analysis |
|--------|--------|-----------|-----------|-----------|-------------|---------------------|
| `basic` | $5 | 5 | 5 | 1 | 2 | No |
| `standard` | $20 | 20 | 5 | 2 | 2 | Yes |
| `complete` | $100 | 50 | 6 | 2 | 3 | Yes |

> **Warning:** The `complete` preset has a $100 budget cap and can incur significant API costs, especially on expensive models. Use `basic` or `standard` first to validate your setup.

Override any field at the command line:

```bash
xape optimize --dataset data.csv --prompt "..." --preset standard --budget 30 --max-nodes 30
```

## CLI reference

```
xape optimize \
  --dataset PATH                      CSV or JSON file; split at --test-ratio
  --train-dataset PATH                pre-split train file (use with --test-dataset)
  --test-dataset PATH                 pre-split test file (required with --train-dataset)
  --test-ratio F                      train/test split ratio, default: 0.2
  --prompt TEXT                       initial system prompt as a string
  --prompt-file PATH                  read initial prompt from a file
  --preset {basic,standard,complete}  default: standard
  --model MODEL                       OpenAI model, default: gpt-4o-mini
                                      Note: the model must appear in src/xape/cost/pricing.py
                                      or xape will fail with a KeyError when recording costs.
  --api-key KEY                       falls back to OPENAI_API_KEY env var
  --base-url URL                      falls back to OPENAI_BASE_URL env var
  --output PATH                       write results JSON to file
  --runs-dir PATH                     artifact directory, default: runs/
  --plugin-file PATH                  Python file defining custom components (see below)
  --max-depth N                       override preset max_depth
  --max-nodes N                       override preset max_nodes
  --budget F                          override preset budget (USD)
  --n-tolerance N                     override preset n_tolerance
  --max-branching-factor N            override preset max_branching_factor
  --case-level-analysis BOOL          override preset (true/false)
  --max-errors-per-analysis N         default: 1000
  --batch-size N                      case-level analysis batch size, default: 100
  --seed N                            random seed for reproducibility
```

```
xape evaluate \
  --run-id ID        run ID to evaluate (directory name inside --runs-dir); required
  --runs-dir PATH    artifact directory, default: runs/
  --model MODEL      OpenAI model, default: gpt-4o-mini
  --api-key KEY      falls back to OPENAI_API_KEY env var
  --base-url URL     custom OpenAI API endpoint
  --plugin-file PATH Python file defining a custom metric or adapter
```

Re-evaluates the best prompt from a completed run against its saved test set. Useful when you want to re-score with a different model, a custom metric, or a fresh set of API calls without re-running the full search. Prints the test metric score and number of records evaluated.

```
xape display \
  --run-id ID        run ID to display (directory name inside --runs-dir); required
  --runs-dir PATH    artifact directory, default: runs/
```

Prints the formatted results of a completed run — the same output that `xape optimize` writes at the end of a run. Useful for reviewing results without re-running anything.

### Plugin files

`--plugin-file` lets you supply custom components from the CLI without writing a Python driver script. The file is a plain Python module — xape imports it at startup and picks up any of these names if defined:

| Name | Type | Purpose |
|------|------|---------|
| `metric` | `(list, list) -> float` | Scoring function (replaces built-in accuracy) |
| `adapter` | `LLMAdapter` instance | Custom task LLM (replaces `DefaultAdapter`) |
| `error_detector` | `(output, label) -> bool` | Custom error flagging |
| `preprocessor` | `(list) -> list` | Transform outputs before scoring |
| `output_model` | Pydantic `BaseModel` subclass | Structured output schema |

Any name not present in the file is ignored; you only need to define what you want to override.

**Example — custom metric:**

```python
# plugin.py
import re
from collections import Counter

def _tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

def metric(ground_truth, outputs):
    scores = []
    for ref, hyp in zip(ground_truth, outputs):
        ref_c, hyp_c = Counter(_tokenize(ref)), Counter(_tokenize(hyp))
        common = sum((ref_c & hyp_c).values())
        p = common / sum(hyp_c.values()) if hyp_c else 0
        r = common / sum(ref_c.values()) if ref_c else 0
        scores.append(2 * p * r / (p + r) if p + r else 0)
    return sum(scores) / len(scores) if scores else 0.0
```

```bash
xape optimize \
  --dataset articles.csv \
  --prompt "Summarize the following article in one sentence." \
  --plugin-file plugin.py \
  --preset basic
```

**Security notice:** the plugin file is executed as Python code. Only pass files you wrote or fully trust — treat it the same as running `python plugin.py` directly.

## Output format

```json
{
  "run_id": "a1b2c3d4",
  "dataset": "data.csv",
  "initial_prompt": "You are a text classifier.",
  "best_prompt": "You are an expert sentiment classifier...",
  "preset": "standard",
  "config": {
    "max_depth": 5,
    "max_nodes": 20,
    "budget": 20.0,
    "n_tolerance": 2,
    "max_branching_factor": 2,
    "case_level_analysis": true
  },
  "train": {
    "records_count": 80,
    "best_metric_score": 0.91,
    "total_cost_usd": 4.23
  },
  "test": {
    "records_count": 20,
    "metric_score": 0.88
  },
  "budget_exhausted": true,
  "failed_branches": [
    {"parent_node_id": "node_2", "error": "Phase 3 failed: ..."}
  ]
}
```

`budget_exhausted` and `failed_branches` are omitted when not applicable.

Each run also writes per-node JSON artifacts to `runs/<run_id>/node_N.json`. Run artifacts accumulate over time; delete old runs manually with `rm -rf runs/<run_id>` or `rm -rf runs/` to clear all.

## Limitations

- **Results are model-dependent.** A prompt optimised for one model (e.g. `gpt-4o-mini`) may not transfer to a different model.
- **Metric validity is your responsibility.** xape optimises whatever score you provide. If the metric does not reflect real-world quality — for example, word-overlap F1 for summarisation does not capture semantic correctness — the best-scoring prompt may not be the best prompt in practice.
- **Small datasets reduce reliability.** The search optimises on the training split. Too few records means weak signal, noisy scores, and a test split too small to trust.
- **Results overfit to the training set.** The search finds the best prompt for your training examples; it may not generalise. The test split mitigates this but does not eliminate it.
- **Runs are stochastic.** LLM sampling means a re-run with identical settings can produce a different best prompt.
- **Search is local, not global.** xape explores a budget-bounded tree. A better prompt may exist outside the explored region.
- **The first node always runs regardless of budget.** Budget enforcement uses a rolling average of recent node costs to project whether the *next* node is affordable. Before any node has completed there is no cost history, so the projection is zero and the check always passes. In practice this means the root node (node 0) will always execute even if its cost exceeds your budget; enforcement kicks in from node 1 onward.
- **Pricing table is hardcoded and may be stale.** `src/xape/cost/pricing.py` lists only `gpt-4o`, `gpt-4o-mini`, and `gemini-2.5-pro`.
  If you use a different model, xape will fail with a `KeyError` when recording costs for that model. Add an entry to `_PRICING_TABLE` before running.
  Prices in the table are also snapshots — verify them against your provider's current pricing page before
  relying on the reported cost figures.

## Examples

Each example lives in its own folder under `examples/` with a `data/` subdirectory and, where custom components are needed, a `plugin.py`. They are intended to demonstrate how to wire up xape — not to benchmark prompt quality or model performance.

```
examples/
├── classification/
│   ├── data/movie_sentiment.csv
│   ├── data/movie_sentiment_train.csv
│   ├── data/movie_sentiment_test.csv
│   └── notebook.ipynb
├── summarization/
│   ├── data/articles.csv
│   ├── plugin.py          # word-overlap F1 metric
│   └── notebook.ipynb
└── content_moderation/
    ├── data/rabak_bench.csv
    ├── plugin.py          # Pydantic output model + multilabel metric + error detector
    └── notebook.ipynb
```

Load your API key from a `.env` file before running any CLI command:

```bash
export $(grep -v '^#' .env | xargs)
```

---

### Classification

Sentiment analysis using the built-in accuracy metric. No plugin needed.

**CLI:**
```bash
xape optimize \
  --dataset examples/classification/data/movie_sentiment.csv \
  --prompt 'You are a sentiment classifier. Classify movie reviews as "positive" or "negative". Respond with only the single word: positive or negative.' \
  --preset basic \
  --runs-dir examples/classification/runs
```

**CLI (pre-split variant):** use `--train-dataset` and `--test-dataset` when you have a predefined split (e.g. an official benchmark test fold):
```bash
xape optimize \
  --train-dataset examples/classification/data/movie_sentiment_train.csv \
  --test-dataset examples/classification/data/movie_sentiment_test.csv \
  --prompt 'You are a sentiment classifier. Classify movie reviews as "positive" or "negative". Respond with only the single word: positive or negative.' \
  --preset standard \
  --runs-dir examples/classification/runs
```

**CLI (reproducible split variant):** use `--test-ratio`, `--model`, and `--seed` together for a reproducible run with a specific model and a controlled split ratio:
```bash
xape optimize \
  --dataset examples/classification/data/movie_sentiment.csv \
  --prompt 'You are a sentiment classifier. Classify movie reviews as "positive" or "negative". Respond with only the single word: positive or negative.' \
  --preset basic \
  --test-ratio 0.3 \
  --model gpt-4o \
  --seed 42 \
  --runs-dir examples/classification/runs
```

**Notebook:** open `examples/classification/notebook.ipynb` — set `OPENAI_API_KEY` and `OPENAI_BASE_URL` before running. Includes the single-file, pre-split, and reproducible-split variants.

---

### Summarization

ROUGE-1 word-overlap metric defined in `plugin.py`.

**CLI (JSON):**
```bash
xape optimize \
  --dataset examples/summarization/data/articles.json \
  --prompt-file examples/summarization/prompt.txt \
  --plugin-file examples/summarization/plugin.py \
  --preset basic \
  --runs-dir examples/summarization/runs
```

**CLI (CSV):**
```bash
xape optimize \
  --dataset examples/summarization/data/articles.csv \
  --prompt-file examples/summarization/prompt.txt \
  --plugin-file examples/summarization/plugin.py \
  --preset basic \
  --runs-dir examples/summarization/runs
```

**Notebook:** open `examples/summarization/notebook.ipynb` — set `OPENAI_API_KEY` and `OPENAI_BASE_URL` before running.

---

### Content moderation

Dataset: [RabakBench](https://huggingface.co/datasets/govtech/RabakBench) by GovTech.

Structured Pydantic output with multilabel exact-match accuracy. `plugin.py` provides `UnsafeClassification`, `multilabel_accuracy`, and `error_detector`.

**CLI:**
```bash
xape optimize \
  --dataset examples/content_moderation/data/rabak_bench.csv \
  --prompt-file examples/content_moderation/prompt.txt \
  --plugin-file examples/content_moderation/plugin.py \
  --preset basic \
  --runs-dir examples/content_moderation/runs
```

**Notebook:** open `examples/content_moderation/notebook.ipynb` — set `OPENAI_API_KEY` and `OPENAI_BASE_URL` before running.

## Project structure

```
src/xape/
├── api.py         Top-level optimize() function
├── cli.py         CLI entry point (xape optimize / evaluate / display)
├── display.py     Terminal display utilities for results
├── adapters/      LLM adapter protocol and DefaultAdapter (OpenAI)
├── config/        Config dataclass and presets
├── cost/          Budget tracking and model pricing
├── data/          CSV/JSON loader and train/test split
├── optimizers/    Optimizer LLM (Phases 3 and 4)
├── phases/        Phase implementations: run, evaluate, analyze, enhance
│   ├── base.py    ErrorDetector protocol
│   └── schemas.py Pydantic models for analyzer/enhancer responses
├── resilience/    Retry decorators with exponential backoff
├── storage/       Run artifacts and JSON persistence
│   └── reader.py  Load persisted node results
├── tree/          DFS search, node orchestration, and progress events
└── utils/         Internal utilities (async runner)
```

## Development

```bash
python -m pytest tests/       # run tests
ruff check --fix src tests    # lint
mypy src tests                # type check
```
