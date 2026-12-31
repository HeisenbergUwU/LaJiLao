## Qwen4-35B-A3B

Recommended downloads: base [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B); GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` (revision `252c8a4e...`); uncensored weights [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`. lajilao reads shard 1 directly as `--model` and shard 2 directly as `--ple`.

- **Performance** (2×RTX 2080 Ti 22G, 280W): decode **~200 tok/s**, real 10k-prompt prefill **~3.5k tok/s**, native 1M context.
- **Vs. mainstream engines**: on the same host vs. **Strata**, **~2.1× decode** (no draft) / **~1.5×** (MTP), and **~2.0× / 2.2×** end-to-end TTFT.
- **Intelligence** (official model card): GPQA **86.9** · DeepSWE v1.1 **61.8** · NL2Repo **51.7** · Terminal-Bench 4.1 **21.2** · APEX-Agents v1.1 **59.0**.

---

[Back to README](../README_EN.md)
