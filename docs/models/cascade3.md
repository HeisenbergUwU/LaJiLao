## Cascade-3 30B-A3B

推荐下载：[bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · `Q4_K_M` 单 GGUF（约 24.7GB，混合 Q5_0 / Q8_0 / Q4_K / Q5_K）。架构 `nemotron_h_moe`：52 层 = 23 Mamba2 + 23 relu² MoE（128 专家 top-6 + 共享专家）+ 6 层 NoPE GQA 注意力。

### 性能对比（2×RTX 2080 Ti 22G，280W，10,000 token prompt，原始 GGUF 精度）

| 指标 | lajilao Cascade-3 | 对比主流引擎（llama.cpp） |
|---|---:|---:|
| Prefill | ~7,000 tok/s | **~1.6×** |
| Decode | ~243 tok/s | **~1.7×** |
| 双卡峰值显存 | ~12.4GB / 卡 | — |

### 智能能力（官方模型卡）

| 评测 | 分数 |
|---|---:|
| AIME 2026 | **93.8** |
| LiveCodeBench v6 | **84.2** |
| GPQA-Diamond | **84.8** |
| SWE Verified | **75.7** |
| Terminal-Bench 2.1 | **85.3** |

- **支持**：CLI `lajilao-cascade3` / `lajilao --backend cascade3`、server `--backend cascade3`；双卡默认 TP，`--pp` 回退 layer split。
- **官方推荐采样**：温度 `1.0` / Top-p `0.95` / Top-k 关闭（`0`）；服务端默认使用该组参数。
- **适用场景**：适合**一个人用一个 agent**的串行对话；自动复用最长 prompt 前缀 KV cache，命中信息见 `usage.prompt_tokens_details.cached_tokens` / `cache_hit_rate`。
- **正确性**：固定提示 `The capital of France is` 贪心输出与 llama.cpp 一致；`lajilao_cascade3_test`、`lajilao_cascade3_kernels_test` 通过。

---

[返回 README](../README.md)
