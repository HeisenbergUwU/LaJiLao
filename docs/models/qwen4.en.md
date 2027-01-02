## Qwen4-35B-A3B

Recommended downloads: base [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B); GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` (revision `252c8a4e...`); uncensored weights [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`. lajilao reads shard 1 directly as `--model` and shard 2 directly as `--ple`.

### Performance vs. mainstream engines (2×RTX 2080 Ti 22G, 280W)

| Metric | lajilao Qwen4 TP | vs. Strata |
|---|---:|---:|
| Decode | **~208 tok/s** | **~2.2×** (no draft) / **~1.5×** (MTP) |
| End-to-end TTFT (pp10000) | **~1.45 s** | **~3.5×** (no draft) / **~3.7×** (MTP) |
| Real prefill | **~6.7k tok/s** | — |
| Context | 1M | — |

### Intelligence (official model card)

| Benchmark | Score |
|---|---:|
| GPQA | **86.9** |
| DeepSWE v1.1 | **61.8** |
| NL2Repo | **51.7** |
| Terminal-Bench 4.1 | **21.2** |
| APEX-Agents v1.1 | **59.0** |

- **Official sampling defaults**: Thinking mode temperature `1.0` / Top-p `0.95` / Top-k `20` (server default); Non-thinking mode temperature `0.7` / Top-p `0.80` / Top-k `20`.

---

[Back to README](../README_EN.md)
