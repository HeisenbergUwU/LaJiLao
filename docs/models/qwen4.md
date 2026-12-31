## Qwen4-35B-A3B

推荐下载：基座 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)；GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL`（revision `252c8a4e...`）；未审查权重 [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`。lajilao 直接读取 shard 1 作为 `--model`，shard 2 直接作为 `--ple`。

- **性能**（2×RTX 2080 Ti 22G，280W）：decode 约 **200 tok/s**，10k prompt 真实 prefill 约 **3.5k tok/s**，原生支持 1M 上下文。
- **对比主流引擎**：同机相比 **Strata**，decode 约 **2.1×**（无 draft）/ **1.5×**（MTP），端到端 TTFT 约 **2.0× / 2.2×**。
- **智能能力**（官方模型卡）：GPQA **86.9** · DeepSWE v1.1 **61.8** · NL2Repo **51.7** · Terminal-Bench 4.1 **21.2** · APEX-Agents v1.1 **59.0**。

---

[返回 README](../README.md)
