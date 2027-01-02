<table>
<tr>
<td width="210" align="center" valign="middle">
  <img src="docs/logo.png" alt="Lajilao logo" width="180" height="180">
</td>
<td valign="middle">
  <h1>Lajilao (垃圾佬)</h1>
  <p><strong>Language:</strong> <a href="README.md">中文</a> | English</p>
  <p>Pure C++17 / CUDA local inference engine for <strong>2 × RTX 2080 Ti 22G (Turing, <code>sm_75</code>)</strong>, zero Python at runtime; defaults to Qwen4, with MiniCPM-o 5.5 and Cascade-3 30B-A3B support, and continuously updated for frontier models.</p>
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

Model cards: [Cascade-3 30B-A3B](docs/models/cascade3.en.md) · [Qwen4-35B-A3B](docs/models/qwen4.en.md) · [MiniCPM-o 5.5](docs/models/minicpm_o.en.md)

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

## Performance (measured)

2 × RTX 2080 Ti 22G (`sm_75`, 280 W), Qwen4-35B-A3B `UD-Q4_K_XL`, default dual-GPU TP:

| Metric | Measured |
|---|---:|
| `llama-benchy --pp 10000` e2e TTFT | **1451.73 ± 2.83 ms** |
| `llama-benchy --tg 1000` decode | **208.02 ± 0.25 tok/s** |
| Fixed 10k prompt prefill | **1.491–1.492 s (~6702–6708 tok/s)** |
| 3000-token prompt prefill | **0.447 s (~6710 tok/s)** |
| 3000 prompt + 64 greedy decode | **0.301 s (~209 tok/s)** |
| Resident server VRAM | **≤ 21062 MiB/card** |

> Values are measured on this host; GPU temperature, random prompt slice and sampling settings can cause variation.

## Demo

![Lajilao Qwen4 local chat demo](docs/demo.gif)

## Friendly links

- [nlzy/turing-unlock](https://github.com/nlzy/turing-unlock): RTX 2080 Ti 22G Tensor Core unlock kernel module; ⚠️ high power and hardware risk at your own risk; lajilao does not depend on it.

## License

MIT License, see [LICENSE](LICENSE); third-party licenses under `third_party/`.
