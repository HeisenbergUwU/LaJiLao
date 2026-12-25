# AGENTS.md — Lajilao Collaboration Rules

This file is for AI coding agents and human contributors working in the lajilao repository. Read it and the target-hardware constraints in `README.md` before making changes.

## One-Line Summary

Lajilao is a pure C++/CUDA local LLM inference engine and application suite for **2 × RTX 2080 Ti 22G (Turing, `sm_75`, 22GB VRAM each)**, including an inference runtime, dual-GPU tensor parallelism, an OpenAI-compatible server, and a CLI app.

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

## Coding Conventions

- **Language standard**: C++17 (avoid C++20 unless necessary); separate compilation of CUDA and host code; keep heavy CUDA internals out of public headers.
- **Naming**: `PascalCase` for types, `snake_case` for functions/variables, trailing `_` for member variables (or follow the module's existing style); CUDA kernels use `snake_case` with an explicit suffix (e.g. `_kernel`).
- **Ownership & resources**: wrap CUDA resources (device buffers, streams, events, graphs, contexts) in RAII; no scattered raw `cudaMalloc`; go through the allocator/wrappers in `core/`.
- **Error handling**: check every CUDA call via a unified macro such as `CUDA_CHECK` / `TORCH_CHECK` style (project-local `LAJILAO_CUDA_CHECK`); never fail silently.
- **Device context**: never rely on implicit `cudaSetDevice` state. Multi-GPU functions must take an explicit `device_id` or `Device` object, and ensure every launch/allocation runs on the right device.
- **Streams & sync**: no unjustified `cudaDeviceSynchronize()`; use per-device streams and explicit event dependencies for cross-GPU transfers.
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
