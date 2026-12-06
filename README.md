# Pruning and Quantization Beyond Perplexity on Llama-3.2-3B-Instruct

Code and results for my COE549 (Advanced LLMs) final project at the Lebanese American University:
a re-implementation of the core of LLM-KICK (Jaiswal et al., ICLR 2024) on `meta-llama/Llama-3.2-3B-Instruct`,
with a multi-step reasoning test (GSM8K) added.

The notebook contains my own implementations of Wanda, SparseGPT and GPTQ. It compresses the model
layer by layer with one shared calibration set and evaluates every version on four tests.

## Contents

| Path | What it is |
|---|---|
| `LLM_KICK_3B_final.ipynb` | Colab notebook: compression code, evaluation code, results table |
| `results/results.json` | Raw scores and timings |
| `results/results_table.csv` | Final table of the six versions |
| `results/gsm8k_answers/` | Model output for every GSM8K problem |

## Setup

Six versions of the model: the original, Wanda at 30% and 50% sparsity, SparseGPT at 50%, GPTQ at 8 and 4 bits.
Pruning is unstructured. Quantization is simulated (weights are rounded and stored back in fp16).

- Calibration: 128 texts of 2,048 tokens from C4, seed 0, same for every method
- Wanda and SparseGPT: reference settings
- GPTQ: group size 128, damping 0.1, first token of each calibration text left out of the Hessian
- Perplexity: WikiText-2 test set, 141 windows of 2,048 tokens
- MMLU: 5-shot, first 20 questions of each subject (1,140 questions)
- TriviaQA: closed book, 5-shot, first 500 validation questions, exact match
- GSM8K: `gsm8k_cot_llama` (8-shot chain of thought), first 250 test problems, exact match
- Task tests run in lm-evaluation-harness with greedy decoding

## How to run

Open the notebook in Google Colab with a GPU (I used an L4). It needs access to the Llama 3.2 model on
Hugging Face and a token stored as a Colab secret named `HF_TOKEN`. Run the cells from top to bottom.

## Results

| Version | Perplexity | MMLU | TriviaQA | GSM8K |
|---|---|---|---|---|
| Original | 11.05 | 62.0 | 58.0 | 82.8 |
| Wanda 30% | 11.76 | 58.1 | 52.0 | 73.6 |
| Wanda 50% | 18.69 | 48.5 | 25.2 | 30.8 |
| SparseGPT 50% | 17.83 | 52.0 | 28.4 | 42.4 |
| GPTQ 8-bit | 11.08 | 61.9 | 58.8 | 82.0 |
| GPTQ 4-bit | 11.60 | 60.4 | 53.0 | 78.8 |

Perplexity is on WikiText-2 (lower is better). The other columns are scores in percent (higher is better).

`results.json` also contains the ablation runs reported in the paper.
