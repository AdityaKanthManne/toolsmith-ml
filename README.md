# ToolSmith ML — Structured Tool-Calling Specialist

A reproducible tool-call schema, evaluation runner, heuristic baseline, seed dataset, and **optional** parameter-efficient fine-tuning entry point.

## Evaluation quick start
```bash
python -m pip install -e '.[dev]'
toolsmith baseline --dataset data/examples.json
pytest -q
```

To evaluate external model outputs, write a JSON array of candidate call objects and run:
```bash
toolsmith evaluate --dataset data/examples.json --predictions predictions.json
```

The evaluator reports JSON/schema validity, selected-tool accuracy, and exact argument accuracy.

## Optional LoRA experiment
Requires suitable hardware, disk space, a licensed Hugging Face model, and compatible versions of Transformers/TRL/PEFT. Model downloads may be large.

```bash
python -m pip install -e '.[train]'
python train_lora.py --model YOUR_CAUSAL_LM_ID --train data/train.json --output outputs/toolsmith-lora
```

The supplied four training samples are a **smoke-test fixture, not a useful production training corpus**. Train/test separation must be maintained and actual baseline-vs-adapter inference evaluated before making accuracy claims.

## Limits
Fine-tuning and DPO have not been run or benchmarked, and there is no hosted inference endpoint. This repository is an executable evaluation/training foundation, not evidence that a specialized model has achieved target accuracy.

## Model-comparison statistics extension

`toolsmith.statistics.paired_accuracy_delta` computes baseline-versus-tuned accuracy differences and seeded paired-bootstrap percentile intervals on held-out predictions. Run `pytest -q tests/test_statistics.py`. Pairing is essential because both models are evaluated on the same tasks. Bootstrap intervals can be unreliable on tiny datasets or strongly dependent samples.

This does **not** mean an adapter has been trained or its accuracy improved. **Planned next:** larger licensed train/validation/test splits, true LoRA training on compatible compute, prompt-only baselines, per-tool breakdowns, train/test leakage checks and ablation studies. DPO/JAX are research extensions only.

## TraceForge integration

Export evaluation outcomes to a versioned, redacted JSONL file:

```bash
toolsmith-export-trace --dataset data/examples.json --predictions predictions.json --output toolsmith-events.jsonl
```

Import the file into TraceForge with `traceforge-toolsmith-import --events toolsmith-events.jsonl --db traces.db`. Each evaluation case becomes a child span under its ToolSmith run. Events contain tool names and correctness metadata but omit prompts, argument values, and exception text. The `ok`/`error` status describes whether the predicted call matched the evaluation target; no live tool is run by this exporter.

Integration partner: [TraceForge](https://github.com/AdityaKanthManne/traceforge).

## Held-out baseline evaluation

To measure the current heuristic baseline on a larger, reproducible challenge set, run:

```bash
toolsmith baseline --dataset data/heldout.json
```

The set contains **90 unique synthetic prompts**, balanced at **30 per supported tool** (revenue, growth, and filing search). It is separate from the 3-example seed set. Revenue and growth each include 15 direct phrasings and 15 lexical-variation cases; filing search covers 10 topics across 3 supported companies.

Observed result from the existing heuristic baseline: **90/90 schema-valid outputs (100%)**, **60/90 correct tool selections (66.7%)**, and **60/90 exact calls (66.7%)**. This shows the schema validator reliably emits valid calls while keyword-based routing misses paraphrases. The 33.3% miss rate is a target for future routing work, not evidence of an accuracy improvement.

This is a synthetic challenge set designed to probe the current baseline, not a representative production corpus. No trained model or external model inference was evaluated, so these figures describe only this heuristic and this dataset.
