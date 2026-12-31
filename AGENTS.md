# AGENTS.md — Lajilao Collaboration Rules

This file is for AI coding agents and human contributors working in the lajilao repository. Read it and the target-hardware constraints in `README.md` before making changes.

## One-Line Summary

Lajilao is a pure C++/CUDA local LLM inference engine and application suite for **2 × RTX 2080 Ti 22G (Turing, `sm_75`, 22GB VRAM each)**, including an inference runtime, dual-GPU tensor parallelism, an OpenAI-compatible server, and a CLI app.

## Default Startup: Qwen4

- `lajilao` 和 `lajilao-server` **默认启动都走 Qwen4**（默认 `--backend qwen4`）。
- 默认上下文 **400k**（400,000 tokens），默认使用 **FP16** KV cache 格式（不是 INT8 KV）。
- 模型路径不得硬编码，启动时通过参数或环境变量提供：
  - `--model <trunk40.gguf>` / `--ple <ple-shard.gguf>`
  - 或 `LAJILAO_QWEN4_MODEL` / `LAJILAO_QWEN4_PLE`
- Glimmer 1.5 仅在显式选择时启用：
  - CLI：`lajilao --backend glimmer ...` 或 `lajilao glimmer ...`
  - Server：`lajilao-server --backend glimmer ...`，或 models JSON 中写 `"backend": "glimmer"`
- `lajilao-qwen4` 保留为等价于 `lajilao --backend qwen4` 的独立入口。
- Qwen4 性能/基准测试的固定入口仍是 `lajilao-qwen4` 或 `lajilao`（默认均为 Qwen4）；
  `lajilao_qwen4_test` 需要先设置 `LAJILAO_QWEN4_MODEL` / `LAJILAO_QWEN4_PLE`，缺失时 SKIP。

## Hard Constraints (Violations Are Bugs)

1. **Only `sm_75`-available features are allowed.** Do not introduce instructions/APIs requiring `sm_80+`, such as:
   - `cp.async` / `cuda::memcpy_async`, TMA, `wgmma`
   - BF16 arithmetic (`__nv_bfloat16` math), TF32, FP8
   - `__reduce_add_sync` and other architecture-dependent intrinsics (check PTX/CUDA docs when unsure)
   - Allowed: FP16/INT8/INT4 Tensor Cores (`mma.sync` / WMMA), `__shfl_*`, `ld.global.nc`, `__ldg`, and other Turing-supported features.
2. **Compile architecture is fixed at `75`**: use `-DCMAKE_CUDA_ARCHITECTURES=75` in builds/CI/docs; never switch to `native` or add 80+ architectures.
3. **Hard VRAM budget**: no single-card allocation may exceed **22GB**; always reserve safety headroom for context/KV cache/workspaces; never assume more than 22GB per card.
4. **Dual-GPU environment only**: code must explicitly support both GPUs 0/1; never hard-code single-GPU assumptions. NVLink may be absent; there must be a PCIe/host-memory fallback when P2P is unavailable.
5. **No Python at runtime**: the engine and binaries under `src/` must not depend on a Python interpreter; offline scripts under `tools/` are exempt.
6. **Bounded host memory**: prefer `mmap` or chunked loading and upload for weights; never copy an entire model into host memory at once.
7. **Never commit weights, model files, or build artifacts** to the repository.

## Active Goal: Qwen4 Optimization (2026-12-25)

**Primary target**: make the local Qwen4-35B-A3B engine decisively faster than Strata v0.2.42
on this 2×RTX 2080 Ti 22G (`sm_75`, 280W) host, starting from the measured baseline
(TP decode ~130 tok/s vs Strata MTP ~136–138 tok/s; long prefill still 10–33× slower).

Directives from the user (must be preserved while iterating):

1. **TP is the main path, and we have NVLink.** Split each layer's computation evenly across
   both GPUs and overlap them over P2P/NVLink. Eliminate per-layer load imbalance and spin-wait
   bubbles (the previous expert-ID 128/128 split made MoE work depend on routing; prefer
   intra-expert width/chunk splitting so both ranks always do equal work). Minimize cross-GPU
   synchronization points, fences, and small launch bubbles; keep allreduce fused with residual
   update/RMSNorm/quantization where possible.
2. **PP (layer-split) must also improve.** It is currently too slow with stalls/bubbles; add
   graph capture / persistent cross-GPU handoff, remove redundant per-layer kernels and
   per-token copies, and reuse the same bandwidth/fusion wins. PP remains the fallback when P2P
   is unavailable (`QWEN4_LAYER_SPLIT=1`), but should not regress and should get faster.
3. **Iterate in rounds.** Each completed new code version is one iteration round; run the fixed
   correctness test + benchmark after every round, keep before/after numbers, and do not stop
   early. Correctness gate: fixed prompt `760,6511,314,9338,369` must keep matching Strata's
   stable prefix; document any near-tie greedy divergence instead of hiding it.
4. **Hardware/benchmark discipline** follows the Qwen4 vs Strata Benchmark Procedure below:
   sm_75 only, 22GB/card, explicit devices, 280W power limit, stop `lajilao-server` only while
   benchmarking and restore it afterwards, never commit weights/build artifacts/temp files.

## Coding Conventions

- **Language standard**: C++17 (avoid C++20 unless necessary); separate compilation of CUDA and host code; keep heavy CUDA internals out of public headers.
- **Naming**: `PascalCase` for types, `snake_case` for functions/variables, trailing `_` for member variables (or follow the module's existing style); CUDA kernels use `snake_case` with an explicit suffix (e.g. `_kernel`).
- **Ownership & resources**: wrap CUDA resources (device buffers, streams, events, graphs, contexts) in RAII; no scattered raw `cudaMalloc`; go through the allocator/wrappers in `core/`.
- **Error handling**: check every CUDA call via a unified macro such as `CUDA_CHECK` / `TORCH_CHECK` style (project-local `LAJILAO_CUDA_CHECK`); never fail silently.
- **Device context**: never rely on implicit `cudaSetDevice` state. Multi-GPU functions must take an explicit `device_id` or `Device` object, and ensure every launch/allocation runs on the right device.
- **Streams & sync**: no unjustified `cudaDeviceSynchronize()`; use per-device streams and explicit event dependencies for cross-GPU transfers.
- **Readability first**: write code for clarity and easy review; avoid over-encapsulation or over-abstraction, and do not compress code just to reduce line count. Extract a helper or macro only when it removes meaningful duplication or makes intent clearer; keep kernel math and control flow straightforward to inspect.
- **Kernels**: watch coalesced access, vectorization (`float4`/`int4`), shared-memory bank conflicts, and register pressure; every new kernel needs a numerical correctness test.
- **Formatting**: follow `.clang-format` if present; otherwise 4-space indent, 100-column width. Keep diffs minimal; do not reformat unrelated code.
- **Logging**: use the unified log macros; no logging on hot paths; error messages include device id, size, and operation type.

## Architecture and Module Responsibilities

| Directory | Responsibility |
|---|---|
| `src/core/` | Device management, streams, allocator, tensor views, error checks, CUDA Graph wrapper |
| `src/kernels/` | Hand-written CUDA kernels: GEMM, attention, RMSNorm, RoPE, softmax, SiLU, quant/dequant |
| `src/model/` | GGUF/Safetensors parsing, quantization formats, model layers, weight sharding |
| `src/runtime/` | Scheduler, continuous batching, paged KV cache, sampling, tokenizer/detokenizer |
| `src/parallel/` | Tensor-parallel sharding, AllReduce, P2P/host fallback communication |
| `src/server/` | OpenAI-compatible HTTP API, SSE streaming, request parsing |
| `src/app/` | CLI/TUI applications |
| `tests/` | Unit tests, numerical comparisons, dual-GPU integration tests |
| `benchmarks/` | Latency/throughput/VRAM benchmarks |

When changing cross-module interfaces, update related headers and docs in sync; new modules must have a matching place in the README architecture section.

### Directory layout conventions

- `src/models/<model_dir>/` and `include/lajilao/models/<model_dir>/` group by model family with matching names (`src/models/<model_dir>/<model>_model.cpp`, `include/lajilao/models/<model_dir>/<model>.hpp`). Shared tokenizer stays in `src/core/tokenizer.cpp`.
- `src/kernels/<model_dir>/` mirrors `src/models/<model_dir>/` and holds model-specific CUDA kernels only (`<model>_*.cu` / `*.cuh`); model-agnostic primitives belong in `src/core/`; every new kernel needs a numerical correctness test under `tests/`.
- **Split operator files finely**: organize `src/kernels/<model_dir>/` by operator/domain into focused, reasonably small `.cu` files (e.g., attention, GEMM/GEMV, quantization, MoE, HC, GDN, QSA/indexer, PLE, sampling, MTP/DFlash); avoid catch-all mega-files. Launch declarations `.hpp` live under `include/lajilao/kernels/<model_dir>/`, while device-only helpers stay in `.cuh` next to the kernels.
- **No Markdown files inside code directories** (`src/`, `include/`, `tests/`, `web/`, etc.). Directory conventions live in this `AGENTS.md`; long-form docs belong under `docs/`.

## Build and Test

> Commands below follow the CMake targets once scaffolding lands; confirm actual target names in `CMakeLists.txt` before relying on them.

```bash
# Configure and build (must target sm_75)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j

# Unit tests
ctest --test-dir build --output-on-failure

# Benchmark (example)
./build/bin/lajilao-bench --model <path> --gpus 0,1 --tp 2
```

Testing requirements:

- Numerical kernel tests must compare against a reference implementation (CPU/FP64 or naive CUDA) within reasonable tolerance.
- Dual-GPU tests must explicitly `GTEST_SKIP()` or skip on hosts with 1 or 0 GPUs instead of crashing.
- Changes to scheduling, KV cache, parallel communication, or quantization must add corresponding tests or benchmark verification.
- Before submitting, at minimum build and run non-GPU unit tests locally; run the dual-GPU smoke test when possible.

## Performance Workflow

- Measure before optimizing: use `nsys` / `ncu` (or the project benchmark) to locate bottlenecks and record baselines.
- Every performance change needs before/after numbers (tokens/s throughput, first-token latency, peak per-card VRAM).
- Prioritize decode-phase hotspots: GEMM, attention, RMSNorm/RoPE, sampling, and kernel launch overhead.
- On dual GPUs, watch communication share: try fusing or reducing small-message AllReduce syncs; never let the host fallback become the hot path.
- Prefer fused dequant+GEMM for quantized compute; avoid materializing intermediate FP16 weights, which wastes VRAM and bandwidth.

## Qwen4 vs Strata Benchmark Procedure

Use this flow for any Qwen4/Strata performance or correctness comparison on the 2×2080 Ti host:

1. **Prepare the host**
   - Check GPU clock/power state and keep both cards at the 280W limit:
     `nvidia-smi -i 0 -pl 280`, `nvidia-smi -i 1 -pl 280`.
   - Stop the resident `lajilao-server` before benchmarking (it holds ~25GB VRAM), but remember its
     exact command/config so it can be restored afterwards. Do not leave the server stopped.
   - Never use `pkill -f <pattern>` when the pattern also appears in the current shell command: it
     kills the shell itself. Record server PIDs in `/tmp/*.pid` files and kill by PID.
2. **Build and run correctness first**
   - `cmake --build build --target lajilao lajilao-qwen4 lajilao_qwen4_test -j 6`
   - `LAJILAO_QWEN4_MODEL=<trunk40.gguf> LAJILAO_QWEN4_PLE=<ple-shard.gguf> ./build/bin/lajilao_qwen4_test`
     must print `PASS` (or explicitly `SKIP` if model/GPUs absent or env paths unset).
   - Builds must keep `-DCMAKE_CUDA_ARCHITECTURES=75`.
3. **Measure local Qwen4**
   - Fixed prompt token ids: `760,6511,314,9338,369` ("The capital of France is").
   - Run 3 times with `--no-ple-preload --quiet --benchmark`, discard the first (cold) run, record
     prefill ms, decode tok/s, per-card peak VRAM (`nvidia-smi --query-gpu=memory.used`) and model
     load time.
   - Also record longer prompts (e.g. 256/1024 tokens) to expose prefill/context gaps.
   - Verify repeat-run token output is deterministic (md5 of generated token line).
4. **Measure Strata (same machine, same model)**
   - Baselines: `/tmp/strata_q4_2gpu.json` (no MTP sidecar) and `/tmp/strata_q4_2gpu_mtp.json`
     (`--mtp .../mtp-rt --spec 3 --spec-min-p 0.5`).
   - Start from `~/strata`:
     `PYTHONPATH=terminal nohup python3 terminal/serve/server.py --engine strata --config <json> --port <8091|8092> --host 127.0.0.1 > /tmp/<log> 2>&1 & echo $! > /tmp/<pid>`
   - Wait for `GET /health` to report `"loaded": true` (usually 30–35s), then send
     `/v1/completions` with `temperature=0`, `top_p=1`, discard one warmup request, record HTTP wall
     time and the engine log `done: N tokens ... (X tok/s)` for 64/128 tokens. Prefill is measured
     with `max_tokens=1` (or compare prefill time separately).
   - Measure peak VRAM while the server is loaded; stop it with `kill -TERM $(cat /tmp/<pid>)`.
5. **Compare fairly and record honestly**
   - Report engine decode throughput, end-to-end/HTTP time, prefill, load time, per-card VRAM, and
     feature gaps (context limit, batched prefill, MTP, server API) in the same table.
   - Note token divergences explicitly; near-tie greedy tokens can flip from accumulation order.
   - Keep results in `README.md`/`docs/`; do not commit temp configs, logs, weights or build artifacts.
6. **Restore the host**
   - Confirm no Strata/benchmark processes remain and GPUs are free (`nvidia-smi`).
   - Restart `lajilao-server` with its original model config (this host's resident config:
     `./build/bin/lajilao-server --backend qwen4 --host :: --port 7999 --models /tmp/opencode/models-long.json --default-model qwen4 --api-key-file /tmp/opencode/lajilao-api-key`),
     verify `/health`, and leave the 280W power limit in place. Never leave the server stopped.

## Server / Sampling / Docs Conventions (agreed)

### Request queue & cancellation
- `lajilao-server` strictly processes **one request at a time in FIFO order** (single worker, no concurrent model execution).
- Maximum outstanding requests = **256** (running + queued). Additional requests must fail immediately with HTTP **429** (`request queue full (max 256 outstanding requests)`).
- Client disconnect must cancel queued or running requests promptly:
  - queued jobs are removed so they never start and free their slot;
  - running requests stop at the next token / prefill chunk;
  - Qwen4 calls `reset()` and Glimmer calls `reset_sequence()` before finishing, so the next request works normally;
  - monitor record ends as `error`, `http_status = 499`, `"client disconnected"` — never leave a stuck `decode`/`prefill` or nonzero `queued`.
- Disconnect checks must not depend on event arrival: poll the peer socket (`peer_disconnected()`) on every wait-loop iteration (including active non-stream requests and long prefill chunk callbacks).

### UTF-8 & monitor detail
- Streaming output must split only on complete UTF-8 codepoints (`utf8_safe_prefix_len` holdback); deltas, tool fields, errors, and monitor detail strings are sanitized (`utf8_sanitize`) before JSON serialization.
- `/api/requests?id=<id>` must never return HTTP 500 because of malformed token bytes (e.g. token splitting mid Chinese/emoji codepoint).

### Sampling defaults & API
- Server per-model official sampling defaults (used when a request omits the field, and exposed via `/v1/models` + `/api/status` `sampling`; override per model in models JSON with `temperature`/`top_p`/`top_k`):
  - Qwen4 (thinking mode): **temperature 1.0, top_p 0.95, top_k 20** (`temperature 0` = greedy).
  - Cascade-3: **temperature 1.0, top_p 0.95, top_k 0** (disabled).
  - Glimmer 1.5: **temperature 1.0, top_p 0.95, top_k 64**.
  - MiniCPM-o 5.5 Thinker text: **temperature 0.6, top_p 0.95, top_k 20** (full-duplex Talker speech already uses 0.8 / 0.85 / 25).
- Explicit request values (including `temperature 0`) always take precedence over model defaults.
- OpenAI-compatible request accepts `top_k` in `[0, 1024]` (`0` disables top-k); invalid values return HTTP 400. UI exposes temperature, top-p, top-k and sends all three; values persist with conversation settings.
- Both CPU/fallback and Qwen4 GPU sampling paths must implement the same top-k + top-p semantics.

### Web UI
- Default dark theme uses a **pure black (`#000`) background** with layered dark surfaces (panel/card gradients, borders, soft shadows) and restrained colored accents (cyan/violet primary accents, green/yellow/red status, colored monitor icons/pixel art, colored logo/favicon). Light theme remains available via toggle but is not the default.
- Chat Markdown renderer supports headings, lists, blockquotes, tables, inline code, links, and fenced code blocks with a language label; preserve single line breaks for chat/poetry.
- LaTeX math is rendered client-side to native MathML (no external CDN): inline `$...$` / `\(...\)` and display `$$...$$` / `\[...\]`, supporting fractions, roots, scripts, Greek/operators, `\left/\right`, accents, and basic matrix environments. Code blocks/inline code are never math-parsed.
- Every fenced code block has a click-to-copy button; clipboard writes must include a non-secure-context fallback (`textarea` + `execCommand("copy")`) so copying works over LAN HTTP. Monitor detail copy uses the same fallback.

### README / model cards
- Qwen4 and Glimmer 1.5 model cards must stay at the same level: collapsed `<details>` cards in `README.md` and `README_EN.md`, compact and factual (we document an inference engine, not a model brochure). Keep both language versions in sync.
- README demo media lives under `docs/` (whitelisted in `.gitignore`: `docs/demo.gif` inline, `docs/demo.mp4` full-quality link); keep the GIF under GitHub's 10 MB limit and sync both README languages.

### Server tests
- After server queue/cancel/UTF-8 changes, rebuild and run `./build/bin/lajilao_server_test` (must report `OK (N checks, 0 failures)`).

## Workflow for Agents

1. **Understand before changing**: read the relevant modules and tests; confirm constraints (especially `sm_75` and VRAM budget).
2. **Small steps**: solve one clear problem at a time; avoid unrelated refactors and formatting noise.
3. **Verify before claiming done**: actually run the build and relevant tests and cite real output; state environment limitations clearly if something cannot run.
4. **Keep docs in sync**: update `README.md` or `docs/` when interfaces, build options, or supported models/formats change.
5. **Do not invent capabilities**: mark unimplemented features as planned or TODO; never claim something is "supported" when it is not.

## Definition of Done

- [ ] Code compiles with `sm_75` as the only target architecture
- [ ] Relevant tests pass (or explicitly state what could not run due to missing GPUs)
- [ ] New CUDA code has numerical correctness verification and error checking
- [ ] No assumptions exceeding 22GB per card; multi-GPU paths have fallbacks
- [ ] No unchecked CUDA errors and no hot-path syncs/logging
- [ ] Docs, comments, and interfaces are consistent

## Common Pitfalls

- Copying `sm_80+` FlashAttention / CUTLASS configs verbatim: fails to compile or hits illegal instructions at runtime; use Turing-compatible paths or hand-written kernels.
- Using BF16 for accumulation or storage: unsupported on 2080 Ti; use FP16 storage/accumulation (FP32 accumulation where needed).
- Implicit current-device dependence: easily allocates/launches on the wrong GPU in multi-GPU setups; pass devices explicitly and test with both GPUs.
- Loading the full model into host memory at once: OOM on large models; use `mmap` or chunked streaming upload.
- Frequent `cudaDeviceSynchronize()` or graph rebuilds in the decode loop: severely hurts throughput.
- Assuming NVLink is present: probe P2P capability at runtime (`cudaDeviceCanAccessPeer`) and keep a host-staging fallback.
