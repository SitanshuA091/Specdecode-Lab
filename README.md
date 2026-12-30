# SpedDecode-Lab

An experimental implementation and exploration of **speculative decoding** for faster autoregressive LLM inference.

![Speculative Decoding: Draft and Target Models](.idea/speculative-decoding-draft-target-approach.gif)

*Illustration of the draft–target speculative decoding process. Source: [NVIDIA Technical Blog](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/).*

## Overview

Speculative decoding is an inference optimization technique that uses two language models:

- **Draft model:** A smaller, faster model that autoregressively proposes multiple tokens.
- **Target model:** A larger model that verifies the proposed tokens in parallel.

The target model accepts the matching draft tokens and generates a correction token when a mismatch occurs. This reduces the number of sequential target-model decoding steps while preserving the target model's output.

## Implementation

The project explores the following components:

1. Baseline autoregressive greedy decoding.
2. Draft-token generation using a smaller language model.
3. Parallel verification using the target model.
4. Greedy token acceptance and rejection.
5. Probabilistic speculative sampling *(planned)*.

## Usage

### Configure Hugging Face models

Edit `config.py` to choose the Hugging Face model IDs used by each experiment:

```python
baseline_model = "Qwen/Qwen2.5-1.5B-Instruct"
verifier_model = "Qwen/Qwen2.5-1.5B-Instruct"
draft_model = "Qwen/Qwen2.5-0.5B-Instruct"
```

The baseline script reads `baseline_model`; standalone verification reads `verifier_model`; draft generation reads `draft_model`; and speculative decoding uses the verifier and draft IDs. Choose models with compatible tokenizers for speculative decoding. Hugging Face downloads model files the first time each script runs.

### Environment setup

Create and activate a virtual environment, then install the pinned dependencies:

```powershell
git clone https://github.com/SitanshuA091/Specdecode-Lab.git
cd Specdecode-Lab
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run a script by providing a prompt, for example:

```powershell
python baseline.py --prompt "Explain speculative decoding briefly."
python draft.py --prompt "Explain speculative decoding briefly." --draft-length 5
python verifier.py --prompt "Explain speculative decoding briefly." --draft-tokens 12 34 56
python speculative.py --prompt "Explain speculative decoding briefly." --draft-length 5
```

## Experiments & Results

Benchmarks compare standard autoregressive greedy decoding against speculative greedy decoding across different draft lengths.

Run a fresh comparison with warmups and repeated measurements:

```powershell
python benchmark.py --prompt "Explain speculative decoding briefly." --draft-lengths 3 5 8 --warmup 2 --repeats 5
```

The speculative decoder reuses and rolls back target and draft KV caches between verification rounds. Older rows in `benchmark_history.csv` were recorded before this change and measure an implementation that recomputed each full prefix; use new rows for comparisons with the current code. Check that `output_matches_baseline` is true before interpreting speed. CPU and GPU timings should be compared separately, and speculative decoding is not guaranteed to win on CPU: acceptance rate, model pair, prompt, and backend all affect the crossover point.

**Evaluation metrics:**

- Generation latency (seconds).
- Generation throughput (tokens per second).
- Draft-token acceptance rate.
- Performance across different draft lengths.
- Output equivalence with baseline decoding.

### Benchmark Configuration

Initial experiments use the following setup:

| Parameter | Configuration |
|---|---|
| Target model | Qwen2.5-1.5B-Instruct |
| Draft model | Qwen2.5-0.5B-Instruct |
| Decoding strategy | Greedy |
| Draft lengths (K) | 3, 5, 8 |
| Maximum generated tokens | 64 |
| Prompts evaluated | 5 |
| Runs per configuration | 3 |
| Execution environment | CPU |

### Aggregate Benchmark Results

Results below aggregate **60 benchmark runs across five prompts**, with three runs per configuration.

| **Method** | **Avg. Latency (s)** | **Throughput (tok/s)** | **Acceptance** |
|:---:|---:|---:|---:|
| Baseline | 22.16 | 2.89 | — |
| Speculative (K=3) | 81.19 | 0.82 | 61.18% |
| Speculative (K=5) | 68.35 | 0.95 | 49.89% |
| Speculative (K=8) | 61.55 | 1.06 | 40.98% |

### Benchmark Visualizations

Representative per-prompt benchmark plots from the initial experiments:

**1. KV Cache Prompt**

![KV Cache Benchmark Results](benchmark_plots/benchmark_what_is_a_kv_cache_cpu.png)

**2. RNN Prompt**

![RNN Benchmark Results](benchmark_plots/benchmark_explain_rnns_in_brief_cpu.png)

### Observations

- **Latency and throughput:** K=8 consistently provides the best throughput among the speculative configurations (~1.06 tok/s), but remains substantially slower than baseline (~2.89 tok/s). Its average generation latency is approximately 2.78× the baseline latency.
- **Draft acceptance:** Acceptance decreases as draft length increases, from ~61.18% at K=3 to ~40.98% at K=8. Larger draft blocks generate more candidates, but a smaller proportion of those candidates are accepted.
- **Prompt dependence:** Performance varies considerably across prompts. The *Explain Transformers* experiment showed particularly high latency, with K=3 averaging approximately 117.62 seconds. This suggests that the current implementation's performance is sensitive to the input and decoding workload.
- **Correctness:** All 60 benchmark runs produced outputs matching baseline greedy decoding. This establishes output equivalence for the prompts and configurations tested.

### Current Findings

The experiments demonstrate that the speculative decoding implementation produces outputs equivalent to baseline greedy decoding, but has not yet achieved a throughput improvement.

These historical results are preliminary and include runs from the earlier implementation without cache reuse. They should not be interpreted as a performance comparison for the current implementation or as a general performance claim.
## Scope

This is a learning and research-oriented project focused on understanding and reproducing speculative decoding, rather than building a general-purpose inference framework.

Future exploration includes target KV-cache reuse, probabilistic speculative sampling, and adaptive draft lengths.

## References

1. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
2. [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
3. [An Introduction to Speculative Decoding for Reducing Latency in AI Inference — NVIDIA](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/)
