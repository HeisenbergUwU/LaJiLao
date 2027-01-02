## Qwen4-35B-A3B

推荐下载：基座 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)；GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL`（revision `252c8a4e...`）；未审查权重 [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`。lajilao 直接读取 shard 1 作为 `--model`，shard 2 直接作为 `--ple`。

### 性能对比（2×RTX 2080 Ti 22G，280W）

| 指标 | lajilao Qwen4 TP | 对比主流引擎（Strata） |
|---|---:|---:|
| Decode | **~208 tok/s** | 无 draft **~2.2×** / MTP **~1.5×** |
| 端到端 TTFT（pp10000） | **~1.45 s** | 无 draft **~3.5×** / MTP **~3.7×** |
| 真实 prefill | **~6.7k tok/s** | — |
| 上下文 | 1M | — |

### 智能能力（官方模型卡）

| 评测 | 分数 |
|---|---:|
| GPQA | **86.9** |
| DeepSWE v1.1 | **61.8** |
| NL2Repo | **51.7** |
| Terminal-Bench 4.1 | **21.2** |
| APEX-Agents v1.1 | **59.0** |

- **官方推荐采样**：Thinking 模式 温度 `1.0` / Top-p `0.95` / Top-k `20`（服务端默认）；Non-thinking 模式 温度 `0.7` / Top-p `0.80` / Top-k `20`。

---

[返回 README](../README.md)
