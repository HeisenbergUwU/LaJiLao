## Cascade-3 30B-A3B

Recommended download: [bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · `Q4_K_M` single GGUF (~24.7GB, mixed Q5_0 / Q8_0 / Q4_K / Q5_K). Architecture `nemotron_h_moe`: 52 layers = 23 Mamba2 + 23 relu² MoE (128 experts top-6 + shared expert) + 6 NoPE GQA attention layers.

### Performance vs. mainstream engines (2×RTX 2080 Ti 22G, 280W, 10,000-token prompt, original GGUF precision)

| Metric | lajilao Cascade-3 | vs. llama.cpp |
|---|---:|---:|
| Prefill | ~7,000 tok/s | **~1.6×** |
| Decode | ~243 tok/s | **~1.7×** |
| Peak VRAM | ~12.4GB / card | — |

### Intelligence (official model card)

| Benchmark | Score |
|---|---:|
| AIME 2026 | **93.8** |
| LiveCodeBench v6 | **84.2** |
| GPQA-Diamond | **84.8** |
| SWE Verified | **75.7** |
| Terminal-Bench 2.1 | **85.3** |

- **Support**: CLI `lajilao-cascade3` / `lajilao --backend cascade3`, server `--backend cascade3`; dual-GPU TP by default with `--pp` layer-split fallback.
- **Official sampling defaults**: temperature `1.0`, Top-p `0.95`, Top-k disabled (`0`); the server uses these defaults.
- **Best for**: one person with one agent in serial conversations; automatically reuses the longest prompt-prefix KV cache, with hit info in `usage.prompt_tokens_details.cached_tokens` / `cache_hit_rate`.
- **Correctness**: greedy output for `The capital of France is` matches llama.cpp; `lajilao_cascade3_test` and `lajilao_cascade3_kernels_test` pass.

---

[Back to README](../README_EN.md)
