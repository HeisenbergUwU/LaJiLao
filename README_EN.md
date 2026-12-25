<p align="center">
  <img src="docs/logo.svg" alt="Lajilao logo" width="88" height="88">
</p>

# Lajilao (垃圾佬)

Run big models on broke hardware.

A local inference engine for my old dual-GPU rig. Pure C++ / CUDA, no Python at runtime. The budget is gone and the cards are second-hand mining/modded leftovers, but they still have some life left in them. More models that the author thinks are worth running will be added over time.

## What “lajilao” means

_lajilao_ (垃圾佬, literally “junk collector”) is self-deprecating Chinese tech slang for people who buy used and ex-mining GPUs, scavenge cheap retired server parts, and push old hardware far beyond its budget.

**Language:** [中文](README.md) | English

## Notes

This budget rig is 2 × RTX 2080 Ti 22GB (`sm_75`), and the current focus is Muse-Glimmer 1.5.

The optimized model lives in `src/models/glimmer_1_5/`: DP4A decode, Turing INT8 Tensor Core batched prefill, dual-GPU tensor parallelism (with layer-pipeline fallback via `LAJILAO_SPLIT_MODE=layer`), long-context small-batch split-KV attention, and adaptive DFlash2 speculative decoding. The baseline moved to `playground/glimmer_1_5_baseline/` as a correctness reference and is no longer built by the root CMake.

More models that the author thinks are worth running will be added in the future.

## Recommended weights

Hugging Face weights used here:

| Purpose                                           | Repo                                                                                            | File                                    |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------------- | --------------------------------------- |
| Main model                                        | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)   | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`  |
| DFlash2 draft model                               | [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) | `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` |
| Vision projector (optional, unused by text model) | [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` |

`UD-Q4_K_XL` is Unsloth's dynamic quantization format; per Unsloth, its precision loss is comparable to NVFP4.

Direct links:

- https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF
- https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF

Example:

```bash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --local-dir ./models

hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --local-dir ./models
```

Examples use `./models/`; pass `--model` / `--dflash` to point at the weights, or override the built-in default paths with `LAJILAO_GLIMMER_MODEL` / `LAJILAO_DFLASH_MODEL`.

The model above is the current recommendation and priority; more models that the author personally considers worthwhile will be supported in the future. Tuning switches: `LAJILAO_MAX_BATCH` (default 1024), `LAJILAO_SPLIT_MODE=tensor|layer` (default tensor), `LAJILAO_DFLASH_ADAPTIVE=0`, `LAJILAO_DFLASH_MAX_DRAFT`, `LAJILAO_DISABLE_SPLIT_KV=1`, `LAJILAO_KV_INT8=1`.

KV cache defaults to FP16; `--kv-int8` (CLI) or `LAJILAO_KV_INT8=1` (CLI/server) enables runtime symmetric per-(position, kv_head) INT8 with FP32 scales, roughly halving KV data memory (about 208 MiB -> 104 MiB + ~3.3 MiB scales at 52 layers / 4096 context). Compute stays FP16/FP32 on `sm_75`; no disk save/load format is provided.

Deployment auth: binding a non-loopback host (such as `--host 0.0.0.0`) requires an API key via `--api-key <key>`, `--api-key-file <path>`, or `LAJILAO_API_KEY` / `LAJILAO_API_KEYS` / `LAJILAO_API_KEY_FILE` (multiple keys separated by commas or newlines). When enabled, `/api/*` and `/v1/*` require `Authorization: Bearer <key>` or `x-api-key: <key>`; `/` and `/health` remain reachable, and the page's top-right API Key button lets you enter the key.

## Target hardware

| Item          | Spec                                                                           |
| ------------- | ------------------------------------------------------------------------------ |
| GPU           | 2 × NVIDIA RTX 2080 Ti 22GB (modded VRAM)                                      |
| Architecture  | Turing, Compute Capability 7.5 (`sm_75`)                                       |
| VRAM          | 22 GB per card, 44 GB total                                                    |
| Tensor Cores  | 2nd-gen, FP16 / INT8 / INT4                                                    |
| Not supported | BF16, TF32, FP8, `cp.async`, TMA and other `sm_80+` features                   |
| Interconnect  | PCIe 3.0 x16, NVLink not assumed; pinned-host fallback when P2P is unavailable |
| Host          | Linux x86-64                                                                   |

## Build

### Requirements

- Linux x86-64 (pthread / `dl`)
- CMake ≥ 3.24
- CUDA Toolkit 12.x / 13.x (`nvcc`, `cudart`, `cublas`)
- A C++17 compiler (GCC or Clang)
- `nlohmann/json` is vendored header-only under `third_party/nlohmann/` (MIT)
- No Python is required at runtime

> The target architecture is fixed to `sm_75` (RTX 2080 Ti). The code and CMake do not support `sm_80+` features; do not switch to `native` or another architecture.

If CUDA is installed outside the default path, pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` (the build prefers `/usr/local/cuda/bin/nvcc` when present).

### Configure and build

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
```

Build selected targets only:

```bash
cmake --build build --target lajilao -j          # CLI
cmake --build build --target lajilao-server -j   # HTTP server
```

Outputs go to `build/bin/`:

- `build/bin/lajilao`: CLI (interactive / one-shot generation)
- `build/bin/lajilao-server`: HTTP / OpenAI-compatible server
- `build/bin/lajilao-gguf`: GGUF inspection tool
- `build/bin/lajilao-tokenizer-bench`: tokenizer throughput benchmark

Configuration also generates `build/compile_commands.json` for IDEs / clangd.

### Tests

```bash
ctest --test-dir build --output-on-failure
```

Run a single test (for example the INT8 KV kernel test):

```bash
ctest --test-dir build -R kv_int8_test --output-on-failure
```

To build programs without tests:

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DBUILD_TESTING=OFF
cmake --build build -j
```

Notes:

- `kv_int8_test` skips itself when no CUDA device is available.
- `glimmer_test` / `glimmer_int8_test` require local model files and skip when missing; override paths with `LAJILAO_GLIMMER_MODEL` / `LAJILAO_DFLASH_MODEL`.
- Dual-GPU tests skip when fewer GPUs are available.
- For a clean rebuild, remove `build/` and rerun the configure/build commands above.

## Run

```bash
# Interactive
./build/bin/lajilao
./build/bin/lajilao --reasoning-effort low --max-tokens 128

# One-shot (enable DFlash2 speculative decoding; batch prefill/GEMM is the default)
./build/bin/lajilao \
  --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096 \
  --prompt "The capital of France is" --max-tokens 16 --dflash

# Token ids
./build/bin/lajilao \
  --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096 \
  --tokens 200000,954,7963,323,11698,373 --max-tokens 16

# Inspect a GGUF
./build/bin/lajilao-gguf <model.gguf> --all

# Tokenizer throughput benchmark (single-thread + 4-thread concurrent)
./build/bin/lajilao-tokenizer-bench --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
```

> DFlash2 speculative decoding works in dual-GPU tensor-parallel (TP, `LAJILAO_SPLIT_MODE=tensor`, the default) mode: `--dflash` can be used directly with `--gpus 0,1` without switching to layer mode.
>
> Context length: examples use `--context 4096`; on dual 22GB cards with FP16 KV + DFlash2 and about 1 GiB of VRAM headroom, the maximum `--context` is about **394k** (393216).

## Performance comparison

Test setup: 2 × RTX 2080 Ti 22G (`sm_75`), Muse-Glimmer 1.5 30B UD-Q4_K_XL + DFlash2, dual-GPU tensor parallelism, concurrency 1; short-context rows use a fixed prompt, long-context rows use `pp=10240, tg=1024` with llama-benchy / Sherlock and llama.cpp `-sm tensor`.

| Metric                                                      |                                Baseline |                                  Current lajilao |            vs. baseline |
| ----------------------------------------------------------- | --------------------------------------: | -----------------------------------------------: | ----------------------: |
| Single-token decode (short context, greedy)                 |             3.65 tok/s (early baseline) |                                       46.5 tok/s |                   12.7× |
| Non-greedy sampled decode (short context, GPU sampling)     |                                       — |                                       45.2 tok/s |                       — |
| DFlash2 decode (short context, high acceptance, 128 tokens) |                                       — |                                       ~288 tok/s |                       — |
| DFlash2 draft / verify (per block)                          |                                       — |                                 6.7 ms / 29.2 ms |                       — |
| Dual-GPU utilization (single-token decode)                  |                                       — |                                             ~95% |                       — |
| e2e TTFT (`pp=10240`, llama.cpp TP baseline)                |                                 15.92 s |                             9.50–9.86 s (3 runs) |       1.62–1.68× faster |
| Decode (`tg=1024`, llama.cpp TP baseline)                   |         49.21 t/s (internal eval 49.01) | 52.34 / 91.31 / 52.36 t/s (3 runs, median 52.36) | 1.06× worst, 1.86× best |
| Prefill throughput (reference, llama.cpp TP baseline)       | ~638.5 t/s (internal prompt processing) |            ~1,039–1,079 t/s (server `prefill_s`) |               ~1.6–1.7× |

> DFlash2 decode varies with the random Sherlock slice and draft acceptance rate; fixed-prompt greedy output matches the baseline token-for-token. The prefill columns use different measurement boundaries; e2e TTFT is the like-for-like comparison.

## HTTP server

Pure C++17 local inference server (POSIX sockets, no Python at runtime): multiple connections and HTTP parsing run concurrently, while generation requests queue in FIFO order on a single worker (the model owns one KV sequence). Requests route by their `model` field across configured named models with one resident model at a time: switching unloads the old model to free VRAM, loads the target, then tokenizes the prompt and generates. Non-streaming JSON and `stream=true` SSE are supported. Greedy requests use batch prefill / Turing INT8 Tensor Core GEMM; when a DFlash2 draft model is available it is enabled automatically for speculative decoding (shortening the draft block under low acceptance and restoring the full block after acceptance recovers), while non-greedy sampling keeps its sampling semantics with batch prefill.

```bash
# Legacy single-model mode
./build/bin/lajilao-server --host 127.0.0.1 --port 8080 \
  --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096

# Multi-model: named routing, single resident model
./build/bin/lajilao-server --host 127.0.0.1 --port 8080 \
  --models ./models.json --default-model glimmer
```

Example `models.json` (`gpus`/`split`/`context` are optional and inherit CLI `--gpus`/`--split`/`--context`):

```json
{
  "default_model": "glimmer",
  "models": {
    "glimmer": {
      "path": "./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
      "dflash": "./models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
      "gpus": [0, 1],
      "split": -1,
      "context": 4096
    },
    "glimmer-low": {
      "path": "./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
      "gpus": [0, 1],
      "context": 2048
    }
  }
}
```

Omitting `model` uses the default model; `model` must be a string and an unknown model returns HTTP 400. Requests `A -> B -> A` trigger two model switches in FIFO order, and requests wait for loading to finish during a switch. A model load failure returns HTTP 503 (`server_error`), and later requests retry loading; if the default model fails to load at startup, the server fails to start. `--models` cannot be combined with `--model`, and `--default-model` only applies in `--models` mode.

Each model entry may specify an optional `dflash` path. When omitted it inherits `--dflash` / `LAJILAO_DFLASH_MODEL` / the default draft path; `null` or an empty string disables it. `--no-dflash` disables DFlash2 for a server launch. Greedy requests (`temperature=0`) use DFlash2 when loaded, while non-greedy requests preserve sampling semantics.

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models   # loaded marks the resident model

curl -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","prompt":"The capital of France is","max_tokens":16,"temperature":0}' \
  http://127.0.0.1:8080/v1/completions

curl -N -H 'Content-Type: application/json' \
  -d '{"model":"glimmer-low","messages":[{"role":"user","content":"Hi"}],"max_tokens":16,"stream":true}' \
  http://127.0.0.1:8080/v1/chat/completions
```

Endpoints:

- `GET /`: embedded single-page UI (monitor by default, plus chat and API docs; no external CDN)
- `GET /health`: `status` (`ok`, or `degraded` after a failed model load), `loaded_model`, `default_model`, `queued`
- `GET /api/status`: extended status (model config, CPU/memory/disk, GPU VRAM/utilization/temperature/power, uptime, request/token totals, average TTFT and decode speed, engine state machine)
- `GET /api/requests`: last 100 server-side API requests; `GET /api/requests?id=<id>` returns one request in detail (input, output, request body, response, error)
- `GET /v1/models`: configured models with a `loaded` flag
- `POST /v1/completions`
- `POST /v1/chat/completions`

Supported request fields: `model`, `prompt`/`messages`, `max_tokens`/`max_completion_tokens`, `temperature` (0 = greedy), `top_p`, `stream`, `stop`, `tools`.

Chat Completions supports OpenAI-style `tools` calls: tool definitions are injected into the prompt using the Muse-Glimmer chat template, model `<atem:function_calls>` output is parsed into `tool_calls` (JSON and SSE streaming), and `assistant.tool_calls`, `reasoning_content`, and `role: "tool"` history are rendered back into multi-turn prompts.

## Layout

```
lajilao/
├── include/lajilao/
│   ├── core/
│   ├── models/glimmer_1_5/
│   └── server/
├── src/
│   ├── core/
│   ├── models/glimmer_1_5/
│   ├── kernels/glimmer_1_5/
│   ├── server/
│   └── app/glimmer_cli.cpp
├── playground/
│   └── glimmer_1_5_baseline/   # archived baseline, not in the root build
├── tests/
├── third_party/
└── tools/
```

## License

MIT License, see [LICENSE](LICENSE). Third-party component licenses are under `third_party/`.
