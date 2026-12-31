## Qwen4-35B-A3B

推荐下载：基座 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)；GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL`（revision `252c8a4e...`）；未审查权重 [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`。lajilao 直接读取 shard 1 作为 `--model`，shard 2 直接作为 `--ple`。

### llama-benchy pp / tg 对比（2026-12-27）

2×RTX2080Ti 22G，280W，`--no-cache --pp 10000 --tg 1000 --runs 2`，每次仅运行一个引擎：

| 引擎 | decode `tg1000` | e2e TTFT (`pp10000`) | 真实 prefill | 相对 Strata |
|---|---:|---:|---:|---:|
| **lajilao Qwen4 TP** | **200.68 ± 1.50 tok/s** | **2511.67 ± 97.31 ms** | **≈ 3.54k tok/s** | 比无 draft 快 2.11× / 比 MTP 快 1.47× |
| **Strata 无 draft** | 95.01 ± 0.59 tok/s | 5039.70 ± 14.97 ms | ≈ 1.83k tok/s | — |
| **Strata MTP** | 136.63 ± 28.23 tok/s | 5433.37 ± 2.71 ms | ≈ 1.69k tok/s | — |

> `pp10000 t/s` 列受 Qwen4 首个 SSE 空 delta 的 `ttfr` 影响会虚高，真实 prefill 以 `e2e_ttft` 估算；`tg512` 参考值 **206.66 tok/s**；固定 10000 token 纯模型 prefill 约 **4073 tok/s**。

---

[返回 README](../README.md)
