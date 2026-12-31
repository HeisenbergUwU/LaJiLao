## Qwen4-35B-A3B

Recommended downloads: base [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B); GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` (revision `252c8a4e...`); uncensored weights [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`. lajilao reads shard 1 directly as `--model` and shard 2 directly as `--ple`.

### llama-benchy pp / tg comparison (2026-12-27)

2×RTX2080Ti 22G, 280W, `--no-cache --pp 10000 --tg 1000 --runs 2`, one engine at a time:

| Engine | decode `tg1000` | e2e TTFT (`pp10000`) | real prefill | vs. Strata |
|---|---:|---:|---:|---:|
| **lajilao Qwen4 TP** | **200.68 ± 1.50 tok/s** | **2511.67 ± 97.31 ms** | **≈ 3.54k tok/s** | 2.11× faster than no draft / 1.47× faster than MTP |
| **Strata no draft** | 95.01 ± 0.59 tok/s | 5039.70 ± 14.97 ms | ≈ 1.83k tok/s | — |
| **Strata MTP** | 136.63 ± 28.23 tok/s | 5433.37 ± 2.71 ms | ≈ 1.69k tok/s | — |

> The `pp10000 t/s` column is inflated for Qwen4 by the first SSE empty-delta `ttfr`; real prefill is based on `e2e_ttft`; `tg512` reference **206.66 tok/s**; fixed 10000-token model-only prefill ≈ **4073 tok/s**.

---

[Back to README](../README_EN.md)
