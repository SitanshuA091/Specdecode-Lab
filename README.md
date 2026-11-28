# SpedDecode-Lab

An experimental implementation and exploration of **speculative decoding** for faster autoregressive LLM inference.

![Speculative Decoding: Draft and Target Models](https://developer-blogs.nvidia.com/wp-content/uploads/2025/09/speculative-decoding-draft-target-approach.gif)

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

## Experiments & Results

Benchmarks compare standard autoregressive decoding against speculative decoding across different draft lengths.

**Metrics:**
- Generation latency (seconds).
- Throughput (tokens per second).
- Draft-token acceptance rate.
- Performance across different draft lengths.
- Output equivalence with baseline decoding.

### Current Benchmark Results

Initial experiments were conducted using two prompts, three runs per configuration, and a maximum generation length of 64 tokens.

| Method | Avg. Latency (s) | Throughput (tok/s) | Acceptance |
|---|---:|---:|---:|
| Baseline | 22.16 | 2.89 | — |
| Speculative (K=3) | 68.22 | 0.94 | 66.17% |
| Speculative (K=5) | 63.41 | 1.02 | 56.70% |
| Speculative (K=8) | 53.57 | 1.20 | 47.18% |

### Benchmark Visualizations

**1. KV Cache Prompt**

![KV Cache Benchmark Results](benchmark_plots/benchmark_what_is_a_kv_cache.png)

**2. RNN Prompt**

![RNN Benchmark Results](benchmark_plots/benchmark_explain_rnns_in_brief.png)

### Observations

- **Latency and throughput:** K=8 achieved the best speculative throughput (~1.20 tokens/s), but remained slower than baseline (~2.89 tokens/s). The current implementation has not yet achieved a speedup.
- **Acceptance rate:** K=3 achieved the highest average acceptance rate (~66.17%). Acceptance decreased as draft length increased, reaching ~47.18% at K=8.
- **Correctness:** All 24 benchmark runs produced outputs matching baseline greedy decoding, confirming output equivalence for the tested configurations.

These are preliminary CPU benchmark results across two prompts. Further optimization and broader testing are needed before drawing general performance conclusions.

## Scope

This is a learning and research-oriented project focused on understanding and reproducing speculative decoding, rather than building a general-purpose inference framework.

Future exploration includes target KV-cache reuse, probabilistic speculative sampling, and adaptive draft lengths.

## References

1. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
2. [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
3. [An Introduction to Speculative Decoding for Reducing Latency in AI Inference — NVIDIA](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/)