<p align="center">
  <img src="docs/logo.svg" alt="Lajilao logo" width="88" height="88">
</p>

# Lajilao（垃圾佬）

**语言 / Language:** 中文 | [English](README_EN.md)

面向 **2 × RTX 2080 Ti 22G（Turing `sm_75`）** 的纯 C++17 / CUDA 本地推理引擎，运行时零 Python 依赖。针对 Muse-Glimmer 1.5 Q4_K 优化：DP4A decode、INT8 Tensor Core prefill、双卡 TP、DFlash2 投机解码、GPU 采样与长上下文 split-KV。

## 约束

- 架构固定 `sm_75`：仅用 FP16 / INT8 / INT4 Tensor Core、`mma.sync`、`__dp4a`、`ldmatrix`、`__shfl*`、`__ldg`；禁用 BF16 / TF32 / FP8 / `cp.async` / TMA / `wgmma` / `__reduce_add_sync`
- 单卡显存 ≤ 22GB；双卡支持 TP 与 layer split（`LAJILAO_SPLIT_MODE=layer`），P2P 不可用自动回退 host
- Linux x86-64、CMake ≥ 3.24、CUDA 12.x/13.x；依赖仅 `third_party/nlohmann`

## 模型

| 用途 | 仓库 / 文件 |
|---|---|
| 主模型 | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` |
| DFlash2 | [ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) · `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` |

```bash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --local-dir ./models
hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --local-dir ./models
```

路径可用 `--model` / `--dflash` 或 `LAJILAO_GLIMMER_MODEL` / `LAJILAO_DFLASH_MODEL` 指定。

## 构建与测试

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
ctest --test-dir build --output-on-failure
```

产物：`build/bin/lajilao`（CLI）、`lajilao-server`（HTTP 服务）、`lajilao-gguf`、`lajilao-tokenizer-bench`。

## 快速开始

```bash
# CLI：贪心 + DFlash2
./build/bin/lajilao --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096 --max-tokens 128 \
  --prompt "The capital of France is" --dflash

# HTTP 服务（非 loopback 必须配置 API Key；本地 127.0.0.1 可不设）
./build/bin/lajilao-server --host 0.0.0.0 --port 7999 \
  --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096 \
  --api-key "$LAJILAO_API_KEY"

curl -H 'Authorization: Bearer YOUR_API_KEY' -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"Hello"}],"stream":true}' \
  http://127.0.0.1:7999/v1/chat/completions
```

- 页面：`http://127.0.0.1:7999/`（对话 / 监控 / 服务接口，右上角设置与 API Key）
- 接口：`/health`、`/api/status`、`/api/requests`、`/v1/models`、`/v1/chat/completions`、`/v1/completions`
- 支持 JSON / SSE、`temperature`、`top_p`、`stop`、`tools`、`reasoning_content`、`reasoning_effort`；贪婪请求自动 DFlash2
- prefix KV cache：跨请求复用公共前缀 KV，只 prefill 新后缀；`usage.prompt_tokens_details.cached_tokens` 返回复用 token 数；若 SWA 环形窗口已被覆盖会自动回退为完整 prefill
- KV cache：全注意力层按 `--context` 分配；SWA 层使用 `min(context, sliding_window + max_batch)` 环形缓存并覆盖淘汰窗口外旧 KV（默认 4096 上下文约 208 → 169 MiB，`LAJILAO_KV_INT8=1` 约 87 MiB）
- 常用开关：`LAJILAO_MAX_BATCH`、`LAJILAO_SPLIT_MODE`、`LAJILAO_KV_INT8=1`（或 `--kv-int8`）、`LAJILAO_DFLASH_ADAPTIVE`、`LAJILAO_DISABLE_P2P`

## 性能对比

2 × RTX 2080 Ti 22G，Muse-Glimmer 1.5 30B UD-Q4_K_XL + DFlash2 Q4_K，双卡 TP，单并发。

| 指标 | 基线 | lajilao 当前 | 相对基线 |
|---|---:|---:|---:|
| 单 token decode（短上下文，贪心） | 3.65 tok/s（早期 baseline） | 46.5 tok/s | 12.7× |
| 非贪心采样 decode（短上下文） | — | 45.2 tok/s | — |
| DFlash2 decode（短上下文，高接受率，128 token） | — | ~288 tok/s | — |
| DFlash2 draft / verify（每 block） | — | 6.7 / 29.2 ms | — |
| 单 token 双卡 GPU 利用率 | — | ~95% | — |
| e2e TTFT（pp=10240，llama.cpp TP） | 15.92 s | 9.50–9.86 s（3 次） | 快 1.62–1.68× |
| decode（tg=1024，llama.cpp TP） | 49.21 t/s | 52.34 / 91.31 / 52.36 t/s | 1.06–1.86× |
| prefill 吞吐（参考，llama.cpp TP） | ~638.5 t/s | ~1,039–1,079 t/s | 约 1.6–1.7× |

> 长上下文为 `pp=10240, tg=1024`、llama-benchy / Sherlock、llama.cpp `-sm tensor`；DFlash2 随接受率波动，固定 prompt 贪心输出与基线逐 token 一致。

## 友情链接

- [nlzy/turing-unlock](https://github.com/nlzy/turing-unlock)：RTX 2080 Ti 22G Tensor Core 解锁内核模块，推荐同款机器尝试；⚠️ 功耗与硬件风险自负，lajilao 不依赖它。

## 许可

MIT License，见 [LICENSE](LICENSE)；第三方许可见 `third_party/`。
