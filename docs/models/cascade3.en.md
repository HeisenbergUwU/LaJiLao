## Cascade-3 30B-A3B

Recommended download: [bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · `Q4_K_M` single GGUF (~24.7GB, mixed Q5_0 / Q8_0 / Q4_K / Q5_K). Architecture `nemotron_h_moe`: 52 layers = 23 Mamba2 + 23 relu² MoE (128 experts top-6 + shared expert) + 6 NoPE GQA attention layers.

- **Speed** (2×RTX 2080 Ti 22G, 280W, 10,000-token prompt, context 12000, original GGUF weight precision): prefill **7,008 tok/s**, decode **243 tok/s**; same-host `llama.cpp` ≈ 4,418 / 140 tok/s, i.e. **~1.6× prefill and ~1.7× decode**; peak VRAM ≈ 12.4GB per card.
- **Best for**: one person with one agent in serial conversations; reuses the longest prompt-prefix KV cache automatically, with hit info in `usage.prompt_tokens_details.cached_tokens` / `cache_hit_rate`.
- **Correctness**: greedy output for `The capital of France is` matches llama.cpp (` Paris. The capital of Japan is Tokyo`); `lajilao_cascade3_test` and `lajilao_cascade3_kernels_test` pass.

---

[Back to README](../README_EN.md)
