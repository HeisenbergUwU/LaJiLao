<p align="center">
  <img src="docs/logo.svg" alt="Lajilao logo" width="88" height="88">
</p>

# Lajilao（垃圾佬）

**语言 / Language:** 中文 | [English](README_EN.md)

面向 **2 × RTX 2080 Ti 22G（Turing `sm_75`）** 的纯 C++17 / CUDA 本地模型推理引擎，运行时零 Python 依赖。当前主要针对 Muse-Glimmer 1.5 Q4_K 做优化：DP4A 单 token decode、Turing INT8 Tensor Core 批量 prefill、双卡张量并行、DFlash2 投机解码、GPU 端采样。

后续会持续加入更多作者觉得值得跑的模型。

## 硬件平台

| 项目        | 说明                                                                                                                                                                                     |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU         | 2 × NVIDIA RTX 2080 Ti 22GB（魔改显存）                                                                                                                                                  |
| 架构 / 目标 | Turing，Compute Capability 7.5，固定 `-DCMAKE_CUDA_ARCHITECTURES=75`                                                                                                                     |
| 显存        | 单卡 22GB；全部权重/工作区/KV cache 按单卡 ≤ 22GB 约束规划                                                                                                                               |
| 互联        | 支持 NVLink / P2P 直读；自动探测 P2P，不可用时回退 pinned host                                                                                                                           |
| 指令限制    | 仅使用 sm*75 合法能力（FP16 / INT8 / INT4 Tensor Core、`mma.sync`、`__dp4a`、`ldmatrix`、`\_\_shfl*\*`、`**ldg`）；禁止 BF16 / TF32 / FP8 / `cp.async`/ TMA /`wgmma`/`**reduce_add_sync` |
| 系统        | Linux x86-64，CMake ≥ 3.24，CUDA Toolkit 12.x / 13.x                                                                                                                                     |

## 推荐权重下载

主模型（约 15.7GB）：

- 仓库：[unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
- 文件：`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
- 说明：`UD-Q4_K_XL` 是 Unsloth 的动态量化格式；据 Unsloth 说明，其精度损失与 NVFP4 相近。

DFlash2 草稿模型（约 1.6GB）：

- 仓库：[ggml-org/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)
- 文件：`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`

```bash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --local-dir ./models

hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --local-dir ./models
```

示例使用 `./models/` 目录；运行时可用 `--model`、`--dflash` 指定权重路径，也可用 `LAJILAO_GLIMMER_MODEL`、`LAJILAO_DFLASH_MODEL` 覆盖默认路径。

目前推荐并优先支持上述模型；未来还会继续兼容作者个人认为不错的其他模型。

## 构建

### 依赖

- Linux x86-64（需要 pthread / `dl`）
- CMake ≥ 3.24
- CUDA Toolkit 12.x / 13.x（`nvcc`、`cudart`、`cublas`）
- 支持 C++17 的 GCC / Clang
- `nlohmann/json` 已以内嵌头文件形式放在 `third_party/nlohmann/`，无需额外安装
- 运行时不需要 Python

> 目标架构固定为 `sm_75`（RTX 2080 Ti）；代码和 CMake 均不支持 `sm_80+` 特性，不要改成 `native` 或其他架构。

如果 CUDA 不在默认路径，可通过 `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` 显式指定（默认优先使用 `/usr/local/cuda/bin/nvcc`）。

### 配置与编译

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
```

也可以只构建指定目标：

```bash
cmake --build build --target lajilao -j          # CLI
cmake --build build --target lajilao-server -j   # HTTP 服务
```

构建产物输出到 `build/bin/`：

- `build/bin/lajilao`：CLI（交互 / 单次生成）
- `build/bin/lajilao-server`：HTTP / OpenAI 兼容服务
- `build/bin/lajilao-gguf`：GGUF 检查工具
- `build/bin/lajilao-tokenizer-bench`：Tokenizer 吞吐基准

配置会生成 `build/compile_commands.json`，便于 IDE / clangd 使用。

### 测试

```bash
ctest --test-dir build --output-on-failure
```

只跑单个测试（例如 INT8 KV kernel 测试）：

```bash
ctest --test-dir build -R kv_int8_test --output-on-failure
```

如果只想构建程序、不构建测试：

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DBUILD_TESTING=OFF
cmake --build build -j
```

说明：

- `kv_int8_test` 在无 CUDA 设备时自动跳过。
- `glimmer_test` / `glimmer_int8_test` 依赖本地模型文件；找不到模型时会跳过，模型路径可用 `LAJILAO_GLIMMER_MODEL`、`LAJILAO_DFLASH_MODEL` 指定。
- 双卡相关测试在 GPU 数量不足时会跳过。
- 修改代码后如需干净重建，删除 `build/` 后重新执行上面的配置和编译命令即可。

## 快速启动

### CLI

```bash
# 贪心 + DFlash2 投机解码（默认 TP 双卡）
./build/bin/lajilao \
  --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096 --max-tokens 128 \
  --prompt "The capital of France is" --dflash

# 直接喂 token id；禁用 DFlash 即普通单 token decode
./build/bin/lajilao \
  --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096 \
  --tokens 200000,954,7963,323,11698,373 --max-tokens 64
```

> 双卡张量并行（TP，`LAJILAO_SPLIT_MODE=tensor`，默认）运行支持 DFlash2 投机解码：`--dflash` 可直接与 `--gpus 0,1` 一起使用，无需切到 layer 模式。
>
> 上下文长度：示例使用 `--context 4096`；在双卡 22G、FP16 KV + DFlash2 并预留约 1 GiB 显存余量的配置下，`--context` 最大约 **394k**（393216）。

### HTTP 服务

```bash
./build/bin/lajilao-server --host 127.0.0.1 --port 8080 \
  --model ./models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --gpus 0,1 --context 4096

curl -N -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":128,"temperature":0}' \
  http://127.0.0.1:8080/v1/completions
```

接口：`/health`、`/api/status`、`/api/requests`、`/v1/models`、`/v1/completions`、`/v1/chat/completions`（支持 JSON / SSE，`temperature`、`top_p`、`max_tokens`/`max_completion_tokens`、`stop`、`tools`）。贪婪请求自动使用 DFlash2；非贪婪采样在 GPU 上完成 top-p/temperature 采样。

Chat Completions 支持 OpenAI 风格 `tools` 工具调用：请求里的工具定义按 Muse-Glimmer chat template 注入 prompt，模型输出的 `<atem:function_calls>` 会被解析为 `tool_calls`（JSON 与 SSE 流式均支持），也会把历史 `assistant.tool_calls`、`reasoning_content` 与 `role: "tool"` 结果还原进多轮 prompt。

常用调优开关：`LAJILAO_MAX_BATCH`（默认 256）、`LAJILAO_SPLIT_MODE=tensor|layer`（默认 tensor）、`LAJILAO_DFLASH_ADAPTIVE=0`、`LAJILAO_DFLASH_MAX_DRAFT`、`LAJILAO_DISABLE_SPLIT_KV=1`、`LAJILAO_DISABLE_P2P=1`、`LAJILAO_DISABLE_DIRECT_PEER=1`、`LAJILAO_KV_INT8=1`。

KV cache 默认使用 FP16（`--kv-int8` 或 `LAJILAO_KV_INT8=1` 可切换为运行时 INT8：per-(position, kv_head) 对称量化 + FP32 scale，数据显存约减半，默认 52 层/4096 上下文下约 208 MiB → 104 MiB + 约 3.3 MiB scale；计算仍在 `sm_75` 上使用 FP16/FP32，不支持磁盘保存/加载）。CLI 可用 `--kv-int8` 开启，server 可用环境变量 `LAJILAO_KV_INT8=1` 开启。

## 性能对比

2 × RTX 2080 Ti 22G，Muse-Glimmer 1.5 30B UD-Q4_K_XL + DFlash2 Q4_K，双卡 tensor parallel，单并发。

| 指标                                            |                                 基线 |                                  lajilao 当前 |               相对基线 |
| ----------------------------------------------- | -----------------------------------: | --------------------------------------------: | ---------------------: |
| 单 token decode（短上下文，贪心）               |          3.65 tok/s（早期 baseline） |                                    46.5 tok/s |                  12.7× |
| 非贪心采样 decode（短上下文，GPU 采样）         |                                    — |                                    45.2 tok/s |                      — |
| DFlash2 decode（短上下文，高接受率，128 token） |                                    — |                                    ~288 tok/s |                      — |
| DFlash2 draft / verify（每 block）              |                                    — |                              6.7 ms / 29.2 ms |                      — |
| 单 token 双卡 GPU 利用率                        |                                    — |                                          ~95% |                      — |
| e2e TTFT（pp=10240，llama.cpp TP 基线）         |                              15.92 s |                           9.50–9.86 s（3 次） |          快 1.62–1.68× |
| decode（tg=1024，llama.cpp TP 基线）            |         49.21 t/s（内部 eval 49.01） | 52.34 / 91.31 / 52.36 t/s（3 次，中位 52.36） | 最差 1.06×，最好 1.86× |
| prefill 吞吐（参考，llama.cpp TP 基线）         | ~638.5 t/s（内部 prompt processing） |        ~1,039–1,079 t/s（服务端 `prefill_s`） |            约 1.6–1.7× |

> 短上下文为固定 prompt 回归；长上下文为 `pp=10240, tg=1024`、llama-benchy / Sherlock 文本、llama.cpp `-sm tensor`。DFlash2 decode 速度随草稿接受率波动；固定 prompt 贪心输出与基线逐 token 一致。prefill 吞吐两列统计口径不同，e2e TTFT 为同口径对照。

## 许可

MIT License，见 [LICENSE](LICENSE)。第三方组件许可见 `third_party/` 下的 LICENSE 文件。
