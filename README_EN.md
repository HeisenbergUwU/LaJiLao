<table>
<tr>
<td width="210" align="center" valign="middle">
  <img src="docs/logo.png" alt="Lajilao logo" width="180" height="180">
</td>
<td valign="middle">
  <h1>Lajilao (垃圾佬)</h1>
  <p><strong>Language:</strong> <a href="README.md">中文</a> | English</p>
  <p>Pure C++17 / CUDA local inference engine for <strong>2 × RTX 2080 Ti 22G (Turing, <code>sm_75</code>)</strong>, zero Python at runtime; defaults to Qwen4-35B-A3B and supports both official and AtomicChat uncensored weights, plus MiniCPM-o 5.5 (Thinker text + AudioEncoder / Talker / Token2Wav full-duplex audio backend) and Cascade-3 30B-A3B (Nemotron-H Mamba2/MoE, standalone backend with dual-GPU TP).</p>
  <details>
    <summary><strong>Hardware capabilities</strong></summary>
    <ul>
      <li>Fixed <code>sm_75</code>: FP16 / INT8 / INT4 Tensor Core, <code>mma.sync</code>, <code>__dp4a</code>, <code>ldmatrix</code>, <code>__shfl*</code>, <code>__ldg</code> only; no BF16 / TF32 / FP8 / <code>cp.async</code> / TMA / <code>wgmma</code></li>
      <li>≤ 22GB VRAM per card; dual-GPU TP, with layer split / host fallback when P2P is unavailable</li>
      <li>Linux x86-64, CMake ≥ 3.24, CUDA 12.x/13.x; dependency: <code>third_party/nlohmann</code></li>
    </ul>
  </details>
</td>
</tr>
</table>

## Models (recommended downloads)

| Purpose | Repository / file |
|---|---|
| Cascade-3 30B-A3B (recommended) | [bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · `Q4_K_M` single file (~24.7GB) |
| Default Qwen4 | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` shard 1 + 2 |
| Uncensored Qwen4 | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M` shard 1 + 2 |
| MiniCPM-o 5.5 (full-duplex audio) | [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) · `MiniCPM-o-5_5-Q4_K_M.gguf` + `audio/` + `tts/` + `token2wav-gguf/` |

## Build & test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Quick start

<details>
<summary><b>Startup commands (Qwen4 / MiniCPM-o / Cascade-3)</b></summary>

```bash
# Cascade-3 30B-A3B (recommended; standalone backend, dual-GPU TP by default)
./build/bin/lajilao-cascade3 --model "$CASCADE3_GGUF" \
  --gpus 0,1 --context 12000 --prompt "The capital of France is" --max-tokens 128
./build/bin/lajilao-server --backend cascade3 --model "$CASCADE3_GGUF" \
  --gpus 0,1 --context 12000 --api-key "$LAJILAO_API_KEY"

# Uncensored weights (AtomicChat AD-Q4_K_M)
./build/bin/lajilao-server --host 0.0.0.0 --port 7999 \
  --model "$QWEN4_UNCENSORED_DIR/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf" \
  --ple "$QWEN4_UNCENSORED_DIR/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf" \
  --gpus 0,1 --context 4096 --api-key "$LAJILAO_API_KEY"

# Official weights (Unsloth UD-Q4_K_XL)
./build/bin/lajilao-server --host 0.0.0.0 --port 7999 \
  --model "$QWEN4_DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --ple "$QWEN4_DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" \
  --gpus 0,1 --context 4096 --api-key "$LAJILAO_API_KEY"

# MiniCPM-o 5.5 (full-duplex audio backend, /v1/duplex/*)
./build/bin/lajilao-server --backend minicpm_o \
  --model "$MINICPM_O_DIR/MiniCPM-o-5_5-Q4_K_M.gguf" \
  --audio "$MINICPM_O_DIR/audio/MiniCPM-o-5_5-audio-F16.gguf" \
  --tts "$MINICPM_O_DIR/tts/MiniCPM-o-5_5-tts-F16.gguf" \
  --tts-projector "$MINICPM_O_DIR/tts/MiniCPM-o-5_5-projector-F16.gguf" \
  --token2wav "$MINICPM_O_DIR/token2wav-gguf" \
  --gpus 0,1 --context 4096 --api-key "$LAJILAO_API_KEY"
```

</details>

## Demo

![Lajilao Qwen4 local chat demo](docs/demo.gif)

## Cascade-3 30B-A3B

<details>
<summary><b>Cascade-3 model card (downloads / support / measurements)</b></summary>

Recommended download: [bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · `Q4_K_M` single GGUF (~24.7GB, mixed Q5_0 / Q8_0 / Q4_K / Q5_K). Architecture `nemotron_h_moe`: 52 layers = 23 Mamba2 + 23 relu² MoE (128 experts top-6 + shared expert) + 6 NoPE GQA attention layers.

- **Speed** (2×RTX 2080 Ti 22G, 280W, 10,000-token prompt, context 12000, original GGUF weight precision): prefill **7,008 tok/s**, decode **243 tok/s**; same-host `llama.cpp` ≈ 4,418 / 140 tok/s, i.e. **~1.6× prefill and ~1.7× decode**; peak VRAM ≈ 12.4GB per card.
- **Best for**: one person with one agent in serial conversations; reuses the longest prompt-prefix KV cache automatically, with hit info in `usage.prompt_tokens_details.cached_tokens` / `cache_hit_rate`.
- **Correctness**: greedy output for `The capital of France is` matches llama.cpp (` Paris. The capital of Japan is Tokyo`); `lajilao_cascade3_test` and `lajilao_cascade3_kernels_test` pass.

</details>

## Qwen4-35B-A3B

<details>
<summary><b>Qwen4 model card (downloads / pp-tg comparison)</b></summary>

Recommended downloads: base [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B); GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` (revision `252c8a4e...`); uncensored weights [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`. lajilao reads shard 1 directly as `--model` and shard 2 directly as `--ple`.

### llama-benchy pp / tg comparison (2026-12-27)

2×RTX2080Ti 22G, 280W, `--no-cache --pp 10000 --tg 1000 --runs 2`, one engine at a time:

| Engine | decode `tg1000` | e2e TTFT (`pp10000`) | real prefill | vs. Strata |
|---|---:|---:|---:|---:|
| **lajilao Qwen4 TP** | **200.68 ± 1.50 tok/s** | **2511.67 ± 97.31 ms** | **≈ 3.54k tok/s** | 2.11× faster than no draft / 1.47× faster than MTP |
| **Strata no draft** | 95.01 ± 0.59 tok/s | 5039.70 ± 14.97 ms | ≈ 1.83k tok/s | — |
| **Strata MTP** | 136.63 ± 28.23 tok/s | 5433.37 ± 2.71 ms | ≈ 1.69k tok/s | — |

> The `pp10000 t/s` column is inflated for Qwen4 by the first SSE empty-delta `ttfr`; real prefill is based on `e2e_ttft`; `tg512` reference **206.66 tok/s**; fixed 10000-token model-only prefill ≈ **4073 tok/s**.

</details>


## MiniCPM-o 5.5

<details>
<summary><b>MiniCPM-o 5.5 model card (downloads / supported scope)</b></summary>

Recommended downloads: official GGUF [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf); required files are `MiniCPM-o-5_5-Q4_K_M.gguf` (Thinker, ~21GB), `audio/MiniCPM-o-5_5-audio-F16.gguf`, `tts/MiniCPM-o-5_5-tts-F16.gguf`, `tts/MiniCPM-o-5_5-projector-F16.gguf`, and `token2wav-gguf/` (`encoder.gguf`, `flow_matching.gguf`, `flow_extra.gguf`, `causal_hift.gguf`, `prompt_cache.gguf`). All files are read directly.

### Speed vs. llama.cpp (2×RTX 2080 Ti 22G, 280W, same model)

| Metric | lajilao MiniCPM-o | llama.cpp / llama.cpp-omni | Comparison |
|---|---:|---:|---:|
| Thinker text decode | **170–190 tok/s** | llama-omni `--no-tts` ~135 tok/s; `llama-cli` 102–108 tok/s | **~1.3–1.4× / 1.6–1.8×** |
| 1s audio encoding | **19.17 ms** | llama-omni audio prefill ~65 ms | **~3.4×** |
| Token2Wav (94 tokens → 3.92s audio) | **~0.36 s** (~10× realtime) | llama.cpp-omni GPU reference infer ~0.42 s | **~1.18×** |

> Token2Wav waveform correlation `0.999999885` vs. the llama.cpp-omni GPU reference; RMS diff `1.27 LSB`.

- **Thinker**: Qwen3.5-35B-A3B MoE (Q4_K_M, dual-GPU TP + CUDA Graph + fused allreduce), text decode ~**170–190 tok/s** (same host llama.cpp-omni ~135 tok/s, llama-cli ~102–108 tok/s); greedy output matches the reference prefix.
- **Full-duplex audio backend**: AudioEncoder (Whisper encoder + projector, ~19ms per 1s audio) → Thinker (1s units, LISTEN/SPEAK decision) → Talker (20 layers, 25Hz audio codes) → Token2Wav (24kHz mono PCM16, ~0.36s per segment / ~10× realtime); waveform correlation `0.999999885` vs. the llama.cpp-omni GPU reference.
- **Interfaces**: CLI `lajilao-minicpm-o` / `lajilao-minicpm-o-duplex`, plus server `POST /v1/duplex/session`, `POST /v1/duplex/unit?session_id=<id>`, `POST /v1/duplex/close?session_id=<id>`. `/v1/duplex/unit` takes 1s of 16kHz mono PCM16 and returns text, audio codes and base64 24kHz PCM16. Pure C++17/CUDA, zero Python at runtime, `sm_75` only.
- **Current limits**: only the default `prompt_cache.gguf` voice is supported; vision/video input, arbitrary reference-audio voice cloning, and Web text-chat integration are not implemented yet; MiniCPM-o is served via `/v1/duplex/*` and `/v1/chat/completions` returns a hint; the full-duplex server supports one active session at a time.

</details>

## Friendly links

- [nlzy/turing-unlock](https://github.com/nlzy/turing-unlock): RTX 2080 Ti 22G Tensor Core unlock kernel module; ⚠️ high power and hardware risk at your own risk; lajilao does not depend on it.

## License

MIT License, see [LICENSE](LICENSE); third-party licenses under `third_party/`.
