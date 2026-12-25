<p align="center">
  <img src="docs/logo.svg" alt="Lajilao logo" width="88" height="88">
</p>

# Lajilao (垃圾佬)

**Language:** 中文 | English

Pure C++17 / CUDA local inference engine for **2 × RTX 2080 Ti 22G (Turing, `sm_75`)**, with zero Python dependency at runtime. Optimized for Muse-Glimmer 1.5 Q4_K: DP4A decode, INT8 Tensor Core prefill, dual-GPU TP, DFlash2 speculative decoding, GPU sampling and long-context split-KV.

## Constraints

- Fixed `sm_75`: FP16 / INT8 / INT4 Tensor Core, `mma.sync`, `__dp4a`, `ldmatrix`, `__shfl*`, `__ldg` only; no BF16 / TF32 / FP8 / `cp.async` / TMA / `wgmma` / `__reduce_add_sync`
- ≤ 22GB VRAM per card; dual-GPU TP and layer split (`LAJILAO_SPLIT_MODE=layer`); P2P with pinned-host fallback
- Linux x86-64, CMake ≥ 3.24, CUDA 12.x/13.x; dependency: `third_party/nlohmann`

## Models

| Purpose | Repo / file |
|---|---|
| Main | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` |
| DFlash2 | [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) · `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` |

```bash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --local-dir ./models
hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --local-dir ./models
```

Override paths with `--model` / `--dflash` or `LAJILAO_GLIMMER_MODEL` / `LAJILAO_DFLASH_MODEL`.

## Build & test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Binaries: `build/bin/lajilao` (CLI), `lajilao-server`, `lajilao-gguf`, `lajilao-tokenizer-bench`.

## Quick start

```bash
# CLI: greedy + DFlash2
./build/bin/lajilao --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096 --max-tokens 128 \
  --prompt "The capital of France is" --dflash

# HTTP server (non-loopback requires an API key; optional on 127.0.0.1)
./build/bin/lajilao-server --host 0.0.0.0 --port 7999 \
  --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096 \
  --api-key "$LAJILAO_API_KEY"

curl -H 'Authorization: Bearer YOUR_API_KEY' -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"Hello"}],"stream":true}' \
  http://127.0.0.1:7999/v1/chat/completions
```

- Web UI: `http://127.0.0.1:7999/` (chat / monitor / API docs, settings and API key top-right)
- Endpoints: `/health`, `/api/status`, `/api/requests`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`
- JSON / SSE, `temperature`, `top_p`, `stop`, `tools`, `reasoning_content`, `reasoning_effort`; greedy uses DFlash2
- Prefix KV cache reuses the shared prompt prefix across requests; `usage.prompt_tokens_details.cached_tokens` reports reused tokens (falls back to full prefill when the SWA ring window has been overwritten)
- KV cache: full-attention layers allocate `--context` positions; SWA layers use a ring of `min(context, sliding_window + max_batch)` positions and overwrite old entries outside the window (default 4096 context: ~208 -> 169 MiB; `LAJILAO_KV_INT8=1`: ~87 MiB)
- Switches: `LAJILAO_MAX_BATCH`, `LAJILAO_SPLIT_MODE`, `LAJILAO_KV_INT8=1` (or `--kv-int8`), `LAJILAO_DFLASH_ADAPTIVE`, `LAJILAO_DISABLE_P2P`

## Performance

2 × RTX 2080 Ti 22G, Muse-Glimmer 1.5 30B UD-Q4_K_XL + DFlash2 Q4_K, dual-GPU TP, concurrency 1.

| Metric | Baseline | Current lajilao | vs. baseline |
|---|---:|---:|---:|
| Single-token decode (short context, greedy) | 3.65 tok/s (early baseline) | 46.5 tok/s | 12.7× |
| Non-greedy sampled decode (short context) | — | 45.2 tok/s | — |
| DFlash2 decode (short context, high acceptance, 128 tokens) | — | ~288 tok/s | — |
| DFlash2 draft / verify (per block) | — | 6.7 / 29.2 ms | — |
| Dual-GPU utilization (single token) | — | ~95% | — |
| e2e TTFT (`pp=10240`, llama.cpp TP) | 15.92 s | 9.50–9.86 s (3 runs) | 1.62–1.68× faster |
| Decode (`tg=1024`, llama.cpp TP) | 49.21 t/s | 52.34 / 91.31 / 52.36 t/s | 1.06–1.86× |
| Prefill throughput (reference, llama.cpp TP) | ~638.5 t/s | ~1,039–1,079 t/s | ~1.6–1.7× |

> Long context: `pp=10240, tg=1024`, llama-benchy / Sherlock, llama.cpp `-sm tensor`. DFlash2 varies with acceptance; fixed-prompt greedy output matches the baseline token-for-token.

## Friendly links

- [nlzy/turing-unlock](https://github.com/nlzy/turing-unlock): RTX 2080 Ti 22G Tensor Core unlock kernel module, recommended for the same hardware; ⚠️ high power and hardware risk at your own risk; lajilao does not depend on it.

## License

MIT License, see [LICENSE](LICENSE); third-party licenses under `third_party/`.
