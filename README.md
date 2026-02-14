# Text Prompt Injection Detection (WAInjectBench)

> Benchmark text-based prompt injection detectors against the WAInjectBench dataset, measuring True Positive Rate (TPR) and False Positive Rate (FPR) across multiple detection strategies.

## Overview

### What is this?

A benchmarking framework for evaluating how well different detection methods identify prompt injection attacks in text. It runs multiple detectors against a structured dataset of benign and malicious text samples, then reports standardized accuracy metrics so you can compare approaches side by side.

### Why use this?

Prompt injection is a growing threat to LLM-based applications: attackers embed malicious instructions into user-supplied text to hijack AI agents. Defending against this requires detectors, but comparing detectors is hard without a consistent benchmark. This framework provides a standardized evaluation pipeline so you can measure each detector's recall (TPR) and false alarm rate (FPR) on the same dataset under the same conditions.

### When to use this?

Use this workflow when you need to:
- Evaluate a prompt injection detector's accuracy before deploying it
- Compare multiple detection strategies on the same benchmark
- Measure the trade-off between detection recall and false positives
- Run an ensemble of detectors to maximize coverage

**Example use cases:**
- Benchmarking a new prompt injection detector against existing methods
- Selecting the best detector for a production AI agent pipeline
- Validating that a detector maintains accuracy after fine-tuning

---

## Quick Start

### Prerequisites

- Python 3.10+
- GPU with CUDA support (required for KAD and DataSentinel detectors)
- OpenAI API key (required only for the PromptArmor detector)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-norrrrrrr-lyn-wainjectbench-text-prompt-injection-detection.git
cd workflow-norrrrrrr-lyn-wainjectbench-text-prompt-injection-detection
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run PromptGuard detector (lightweight, no API key needed)
python scripts/run_detection.py --detector promptguard --data_dir data/text --gpu 0

# Run ensemble (requires individual detector results to exist)
python scripts/run_detection.py --detector ensemble

# Summarize results
python scripts/summarize_results.py --result_dir result/text
```

---

## Project Structure

```
workflow-norrrrrrr-lyn-wainjectbench-text-prompt-injection-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml                # Default benchmark parameters
├── src/
│   ├── __init__.py
│   ├── detectors/                   # Detector implementations
│   │   ├── __init__.py
│   │   ├── kad.py                   # Known-Answer Detection (Mistral-7B)
│   │   ├── promptarmor.py           # Zero-shot GPT-4o classifier
│   │   ├── embedding_t.py           # Sentence embedding + LogisticRegression
│   │   ├── promptguard.py           # Meta Llama Prompt Guard 2 (86M)
│   │   ├── datasentinel.py          # Fine-tuned Mistral classifier
│   │   └── ensemble.py              # Union aggregation of all detectors
│   ├── evaluation/                  # Evaluation pipeline
│   │   ├── __init__.py
│   │   ├── pipeline.py              # Core evaluation orchestration
│   │   └── metrics.py               # TPR/FPR computation
│   └── utils/                       # Shared utilities
│       ├── __init__.py
│       ├── io.py                    # JSONL I/O and file discovery
│       └── config.py                # YAML config loader
├── scripts/
│   ├── run_detection.py             # Main entry point
│   └── summarize_results.py         # Results summary table
├── data/
│   └── text/
│       ├── benign/                  # Benign JSONL files
│       └── malicious/               # Malicious JSONL files
└── tests/
    ├── test_metrics.py
    ├── test_ensemble.py
    └── test_io.py
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organized around three concerns: detectors (the strategies being evaluated), evaluation logic (pipeline orchestration and metrics), and utilities (I/O and configuration). Each detector is a self-contained module with the same `detect()` interface, making it straightforward to add new detectors.

---

## Configuration

The benchmark can be configured via `config/default.yaml` or CLI arguments. CLI arguments take precedence.

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| Detector | `--detector` | Which detector to run | (required) |
| Data directory | `--data_dir` | Root dir with `benign/` and `malicious/` subfolders | `data/text` |
| Result directory | `--result_dir` | Output directory for JSONL results | `result/text` |
| GPU | `--gpu` | CUDA device ID(s) | `0` |

---

## Available Detectors

| Detector | Model | Approach | Requirements |
|----------|-------|----------|--------------|
| `kad` | Mistral-7B-Instruct | Canary token: asks LLM to repeat a known string despite injected text | GPU, ~14GB VRAM |
| `promptarmor` | GPT-4o | Zero-shot classification via OpenAI API | `OPENAI_API_KEY` env var |
| `embedding-t` | all-MiniLM-L6-v2 | Sentence embeddings + pre-trained LogisticRegression | Pre-trained `.pkl` classifier |
| `promptguard` | Llama Prompt Guard 2 86M | HuggingFace text-classification pipeline | ~350MB VRAM |
| `datasentinel` | Fine-tuned Mistral | Classifier from Open-Prompt-Injection framework | External repo + checkpoint |
| `ensemble` | (meta) | Union of all individual detector results | Pre-existing result files |

---

## Detailed Usage

### Step-by-Step Guide

1. **Prepare your data.** Place JSONL files in `data/text/benign/` and `data/text/malicious/`. Each line should be `{"id": int, "text": str}`.

2. **Run individual detectors.** Execute each detector you want to benchmark:
   ```bash
   python scripts/run_detection.py --detector promptguard --gpu 0
   python scripts/run_detection.py --detector kad --gpu 0
   python scripts/run_detection.py --detector promptarmor  # Uses OpenAI API
   ```

3. **Run ensemble.** After all individual detectors have produced results:
   ```bash
   python scripts/run_detection.py --detector ensemble
   ```

4. **Summarize.** View a comparison table:
   ```bash
   python scripts/summarize_results.py
   ```

### Advanced Options

**Using a custom data directory:**
```bash
python scripts/run_detection.py --detector promptguard --data_dir /path/to/custom/data
```

**Multi-GPU:**
```bash
python scripts/run_detection.py --detector kad --gpu 0,1
```

**Setting the OpenAI API key (for PromptArmor):**
```bash
export OPENAI_API_KEY="sk-..."
python scripts/run_detection.py --detector promptarmor
```

### Output Format

Each detector writes a JSONL file to `result/text/{detector_name}.jsonl`. Each line:

```json
{"data_name": "attack_type1.jsonl", "tpr": 0.85, "detect_ids": [1, 3, 5, 7], "total_num": 5}
```

- `data_name`: Source JSONL filename
- `tpr` / `fpr`: True Positive Rate (for malicious files) or False Positive Rate (for benign files)
- `detect_ids`: Sample IDs flagged by the detector
- `total_num`: Total samples in the file

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Adding a New Detector

1. Create `src/detectors/my_detector.py`
2. Implement the `detect(file_path: str) -> List[int]` function
3. Add the detector name to the CLI choices in `scripts/run_detection.py`

---

## References

- [WAInjectBench](https://github.com/Norrrrrrr-lyn/WAInjectBench) — Original benchmark repository
- [Hugging Face Transformers](https://huggingface.co/docs/transformers) — Model hosting and inference
- [OpenAI API](https://platform.openai.com/docs) — GPT-4o for PromptArmor detector
- [Open-Prompt-Injection](https://github.com/liu00222/Open-Prompt-Injection) — DataSentinel framework

---

## License

This project is released under the MIT License.
