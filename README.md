<table>
<tr>
<td width="210" align="center" valign="middle">
  <img src="docs/logo.png" alt="Lajilao logo" width="180" height="180">
</td>
<td valign="middle">
  <h1>Lajilao（垃圾佬）</h1>
  <p><strong>语言 / Language:</strong> 中文 | <a href="README_EN.md">English</a></p>
  <p>面向 <strong>2 × RTX 2080 Ti 22G（Turing <code>sm_75</code>）</strong> 的纯 C++17 / CUDA 本地推理引擎，运行时零 Python 依赖；默认 Qwen4-35B-A3B，支持官方与 AtomicChat 未审查权重；同时支持 MiniCPM-o 5.5（Thinker 文本 + AudioEncoder / Talker / Token2Wav 全双工语音后端）与 Cascade-3 30B-A3B（Nemotron-H Mamba2/MoE，独立后端、双卡 TP）。</p>
  <details>
    <summary><strong>硬件能力</strong></summary>
    <ul>
      <li>固定 <code>sm_75</code>：仅 FP16 / INT8 / INT4 Tensor Core、<code>mma.sync</code>、<code>__dp4a</code>、<code>ldmatrix</code>、<code>__shfl*</code>、<code>__ldg</code>；禁用 BF16 / TF32 / FP8 / <code>cp.async</code> / TMA / <code>wgmma</code></li>
      <li>单卡显存 ≤ 22GB；双卡 TP，P2P 不可用时支持 layer split / host 回退</li>
      <li>Linux x86-64、CMake ≥ 3.24、CUDA 12.x/13.x；依赖仅 <code>third_party/nlohmann</code></li>
    </ul>
  </details>
</td>
</tr>
</table>

## 模型（推荐下载）

| 用途 | 仓库 / 文件 |
|---|---|
| Cascade-3 30B-A3B（推荐） | [bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · `Q4_K_M` 单文件（约 24.7GB） |
| 默认模型 Qwen4 | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` shard 1 + 2 |
| 未审查 Qwen4 | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M` shard 1 + 2 |
| MiniCPM-o 5.5（全双工语音） | [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) · `MiniCPM-o-5_5-Q4_K_M.gguf` + `audio/` + `tts/` + `token2wav-gguf/` |

## 构建与测试

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## 快速开始

<details>
<summary><b>启动命令（Qwen4 / MiniCPM-o / Cascade-3）</b></summary>

```bash
# Cascade-3 30B-A3B（推荐；独立后端，默认 2 卡 TP）
./build/bin/lajilao-cascade3 --model "$CASCADE3_GGUF" \
  --gpus 0,1 --context 12000 --prompt "The capital of France is" --max-tokens 128
./build/bin/lajilao-server --backend cascade3 --model "$CASCADE3_GGUF" \
  --gpus 0,1 --context 12000 --api-key "$LAJILAO_API_KEY"

# 未审查权重（AtomicChat AD-Q4_K_M）
./build/bin/lajilao-server --host 0.0.0.0 --port 7999 \
  --model "$QWEN4_UNCENSORED_DIR/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf" \
  --ple "$QWEN4_UNCENSORED_DIR/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf" \
  --gpus 0,1 --context 4096 --api-key "$LAJILAO_API_KEY"

# 官方权重（Unsloth UD-Q4_K_XL）
./build/bin/lajilao-server --host 0.0.0.0 --port 7999 \
  --model "$QWEN4_DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --ple "$QWEN4_DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" \
  --gpus 0,1 --context 4096 --api-key "$LAJILAO_API_KEY"

# MiniCPM-o 5.5（全双工语音后端，/v1/duplex/*）
./build/bin/lajilao-server --backend minicpm_o \
  --model "$MINICPM_O_DIR/MiniCPM-o-5_5-Q4_K_M.gguf" \
  --audio "$MINICPM_O_DIR/audio/MiniCPM-o-5_5-audio-F16.gguf" \
  --tts "$MINICPM_O_DIR/tts/MiniCPM-o-5_5-tts-F16.gguf" \
  --tts-projector "$MINICPM_O_DIR/tts/MiniCPM-o-5_5-projector-F16.gguf" \
  --token2wav "$MINICPM_O_DIR/token2wav-gguf" \
  --gpus 0,1 --context 4096 --api-key "$LAJILAO_API_KEY"
```

</details>

## 演示

![Lajilao Qwen4 本地对话演示](docs/demo.gif)

## Cascade-3 30B-A3B

<details>
<summary><b>Cascade-3 模型卡片（下载 / 支持范围 / 实测）</b></summary>

推荐下载：[bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · `Q4_K_M` 单 GGUF（约 24.7GB，混合 Q5_0 / Q8_0 / Q4_K / Q5_K）。架构 `nemotron_h_moe`：52 层 = 23 Mamba2 + 23 relu² MoE（128 专家 top-6 + 共享专家）+ 6 层 NoPE GQA 注意力。

- **速度**（2×RTX 2080 Ti 22G，280W，10,000 token prompt，context 12000，原始 GGUF 权重精度）：prefill **7,008 tok/s**、decode **243 tok/s**；同机 `llama.cpp` 约 4,418 / 140 tok/s，即 **prefill 约 1.6×、decode 约 1.7×**；双卡峰值显存约 12.4GB/卡。
- **支持**：CLI `lajilao-cascade3` / `lajilao --backend cascade3`、server `--backend cascade3`；双卡默认 TP，`--pp` 回退 layer split。
- **适用场景**：适合**一个人用一个 agent**的串行对话；自动复用最长 prompt 前缀 KV cache，命中信息见 `usage.prompt_tokens_details.cached_tokens` / `cache_hit_rate`。
- **正确性**：固定提示 `The capital of France is` 贪心输出与 llama.cpp 一致（` Paris. The capital of Japan is Tokyo`）；`lajilao_cascade3_test`、`lajilao_cascade3_kernels_test` 通过。

</details>

## Qwen4-35B-A3B

<details>
<summary><b>Qwen4 模型卡片（下载 / pp-tg 对比）</b></summary>

推荐下载：基座 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)；GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL`（revision `252c8a4e...`）；未审查权重 [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`。lajilao 直接读取 shard 1 作为 `--model`，shard 2 直接作为 `--ple`。

### llama-benchy pp / tg 对比（2026-12-27）

2×RTX2080Ti 22G，280W，`--no-cache --pp 10000 --tg 1000 --runs 2`，每次仅运行一个引擎：

| 引擎 | decode `tg1000` | e2e TTFT (`pp10000`) | 真实 prefill | 相对 Strata |
|---|---:|---:|---:|---:|
| **lajilao Qwen4 TP** | **200.68 ± 1.50 tok/s** | **2511.67 ± 97.31 ms** | **≈ 3.54k tok/s** | 比无 draft 快 2.11× / 比 MTP 快 1.47× |
| **Strata 无 draft** | 95.01 ± 0.59 tok/s | 5039.70 ± 14.97 ms | ≈ 1.83k tok/s | — |
| **Strata MTP** | 136.63 ± 28.23 tok/s | 5433.37 ± 2.71 ms | ≈ 1.69k tok/s | — |

> `pp10000 t/s` 列受 Qwen4 首个 SSE 空 delta 的 `ttfr` 影响会虚高，真实 prefill 以 `e2e_ttft` 估算；`tg512` 参考值 **206.66 tok/s**；固定 10000 token 纯模型 prefill 约 **4073 tok/s**。

</details>


## MiniCPM-o 5.5

<details>
<summary><b>MiniCPM-o 5.5 模型卡片（下载 / 支持范围）</b></summary>

推荐下载：官方 GGUF [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)；需要 `MiniCPM-o-5_5-Q4_K_M.gguf`（Thinker，约 21GB）、`audio/MiniCPM-o-5_5-audio-F16.gguf`、`tts/MiniCPM-o-5_5-tts-F16.gguf`、`tts/MiniCPM-o-5_5-projector-F16.gguf` 和 `token2wav-gguf/`（`encoder.gguf`、`flow_matching.gguf`、`flow_extra.gguf`、`causal_hift.gguf`、`prompt_cache.gguf`）。所有文件直接读取。

### 与 llama.cpp 速度对比（2×RTX 2080 Ti 22G，280W，同模型）

| 项目 | lajilao MiniCPM-o | llama.cpp / llama.cpp-omni | 对比 |
|---|---:|---:|---:|
| Thinker 文本 decode | **170–190 tok/s** | llama-omni `--no-tts` ~135 tok/s；`llama-cli` 102–108 tok/s | **约 1.3–1.4× / 1.6–1.8×** |
| 1s 音频编码 | **19.17 ms** | llama-omni audio prefill ~65 ms | **约 3.4×** |
| Token2Wav（94 tokens → 3.92s 音频） | **~0.36 s**（~10× 实时） | llama.cpp-omni GPU 参考 infer ~0.42 s | **约 1.18×** |

> Token2Wav 与 llama.cpp-omni GPU 参考输出 waveform correlation `0.999999885`，RMS diff `1.27 LSB`。

- **Thinker**：Qwen3.5-35B-A3B MoE（Q4_K_M，双卡 TP + CUDA Graph + 融合 allreduce），文本 decode 约 **170–190 tok/s**（同机 llama.cpp-omni 约 135 tok/s、llama-cli 约 102–108 tok/s）；greedy 输出与参考前缀一致。
- **全双工语音后端**：AudioEncoder（Whisper encoder + projector，1s 音频约 19ms）→ Thinker（1s unit、LISTEN/SPEAK 决策）→ Talker（20 层，25Hz audio codes）→ Token2Wav（24kHz mono PCM16，整段约 0.36s / 约 10× 实时）；与 llama.cpp-omni GPU 参考 waveform correlation `0.999999885`。
- **接口**：CLI `lajilao-minicpm-o` / `lajilao-minicpm-o-duplex`，以及服务端 `POST /v1/duplex/session`、`POST /v1/duplex/unit?session_id=<id>`、`POST /v1/duplex/close?session_id=<id>`。`/v1/duplex/unit` 输入 1 秒 16kHz mono PCM16，返回文本、audio codes 和 base64 24kHz PCM16。纯 C++17/CUDA，运行时零 Python，`sm_75` only。
- **当前限制**：仅支持默认 `prompt_cache.gguf` 音色；视觉/视频输入、任意参考音频声纹、Web 文本聊天接入尚未实现；MiniCPM-o 默认通过 `/v1/duplex/*` 使用，`/v1/chat/completions` 会返回提示；全双工服务一次只支持一个活动会话。

</details>

## 友情链接

- [nlzy/turing-unlock](https://github.com/nlzy/turing-unlock)：RTX 2080 Ti 22G Tensor Core 解锁内核模块；⚠️ 功耗与硬件风险自负，lajilao 不依赖它。

## 许可

MIT License，见 [LICENSE](LICENSE)；第三方许可见 `third_party/`。
