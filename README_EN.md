<table>
<tr>
<td width="210" align="center" valign="middle">
  <img src="docs/logo.png" alt="Lajilao logo" width="180" height="180">
</td>
<td valign="middle">
  <h1>Lajilao (垃圾佬)</h1>
  <p><strong>Language:</strong> <a href="README.md">中文</a> | English</p>
  <p>Pure C++17 / CUDA local inference engine for <strong>2 × RTX 2080 Ti 22G (Turing, <code>sm_75</code>)</strong>, zero Python at runtime; defaults to Qwen4-35B-A3B and supports both official and AtomicChat uncensored weights.</p>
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
| Default Qwen4 | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` shard 1 + 2 (used directly, no conversion) |
| Uncensored Qwen4 (recommended) | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M` shard 1 + 2 (used directly, no conversion) |

```bash
# Replace $QWEN4_DIR / $QWEN4_UNCENSORED_DIR with any local model directories
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --revision 252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c --local-dir "$QWEN4_DIR"
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf \
  --local-dir "$QWEN4_UNCENSORED_DIR"
```

## Build & test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Quick start

```bash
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
```

## Demo

![Lajilao Qwen4 local chat demo](docs/demo.gif)

2 × RTX 2080 Ti 22G, local Qwen4-35B-A3B, real-time screen recording with no speed-up. Full-quality clip: [docs/demo.mp4](docs/demo.mp4).

## Qwen4-35B-A3B (qwen4exp)

<details>
<summary><b>Qwen4 model card (downloads / pp-tg comparison / architecture / limitations)</b></summary>

Recommended downloads: base [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B); GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` (revision `252c8a4e...`); uncensored weights [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`. lajilao reads shard 1 directly as `--model` and shard 2 directly as `--ple`; no conversion or intermediate files are required.

### llama-benchy pp / tg comparison (2026-12-27)

2×RTX2080Ti 22G, 280W, `--no-cache --pp 10000 --tg 1000 --runs 2`, one engine at a time:

| Engine | decode `tg1000` | e2e TTFT (`pp10000`) | real prefill | vs. Qwen4 |
|---|---:|---:|---:|---:|
| **lajilao Qwen4 TP** | **200.68 ± 1.50 tok/s** | **2511.67 ± 97.31 ms** | **≈ 3.54k tok/s** | — |
| **Strata no draft** | 95.01 ± 0.59 tok/s | 5039.70 ± 14.97 ms | ≈ 1.83k tok/s | 2.11× slower |
| **Strata MTP** | 136.63 ± 28.23 tok/s | 5433.37 ± 2.71 ms | ≈ 1.69k tok/s | 1.47× slower |

> The `pp10000 t/s` column is inflated for Qwen4 by the first SSE empty-delta `ttfr`; real prefill is based on `e2e_ttft`; `tg512` reference **206.66 tok/s**; fixed 10000-token model-only prefill ≈ **4073 tok/s**.

### Fixed-prompt regression benchmark (2026-12-28)

2×RTX2080Ti 22G, `sm_75`, 280W; fixed 3000-token prompt (`760,6511,314,9338,369` × 600) + 64-token decode with `--no-ple-preload --quiet --benchmark --spec 0 --no-lookup`:

| Run | Prefill | Decode |
|---|---:|---:|
| 1 | 0.599 s / 5006.8 tok/s | 0.298 s / 211.3 tok/s |
| 2 | 0.586 s / 5123.7 tok/s | 0.298 s / 211.7 tok/s |
| 3 | 0.592 s / 5070.3 tok/s | 0.298 s / 211.1 tok/s |

### Implementation & limitations

- Uncensored weights: supports AtomicChat `AD-Q4_K_M` (`token_embd/output` Q8_0, PLE table Q5_0, PLE layer Q8_0/BF16) alongside the Unsloth `UD-Q4_K_XL` quant layout.
- Dual-GPU TP: GDN/QSA head split, intra-expert F/2 MoE split, half-vocab LM head; fused HC update/read, router, GDN conv/prepare and P2P double-buffered allreduce.
- Prefill: `kPrefillChunk=1024`, INT8 Tensor Core dense/MoE/router, FP16 WMMA PLE/indexer, long-context QSA indexer.
- Decode: Q4_K dense/PLE/LM-head copies, QSA top-k/split-KV/merge, eager aux-stream overlap, page-cache-resident PLE, cross-request prefix cache.
- Correctness: first 5 fixed-prompt tokens match Strata (`11751 13 561 6511 314`, `lajilao_qwen4_test` PASS); near-tie tokens 6/8 diverge to `9564 ... 19241` from quantization.
- Limits: PP/serial long-context QSA (>2048) unsupported (TP batch supports `--context`); CLI greedy-only; MTP not production-ready; context 262144 uses ~18596 MiB/card, 524288 OOMs.

- Full optimization tutorial: [docs/qwen4_optimization_tutorial.md](docs/qwen4_optimization_tutorial.md); source snapshot under `playground/qwen4_optimization/`.

</details>

## Friendly links

- [nlzy/turing-unlock](https://github.com/nlzy/turing-unlock): RTX 2080 Ti 22G Tensor Core unlock kernel module; ⚠️ high power and hardware risk at your own risk; lajilao does not depend on it.

## License

MIT License, see [LICENSE](LICENSE); third-party licenses under `third_party/`.
