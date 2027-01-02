<table>
<tr>
<td width="210" align="center" valign="middle">
  <img src="docs/logo.png" alt="Lajilao logo" width="180" height="180">
</td>
<td valign="middle">
  <h1>Lajilao（垃圾佬）</h1>
  <p><strong>语言 / Language:</strong> 中文 | <a href="README_EN.md">English</a></p>
  <p>面向 <strong>2 × RTX 2080 Ti 22G（Turing <code>sm_75</code>）</strong> 的纯 C++17 / CUDA 本地推理引擎，运行时零 Python 依赖；默认 Qwen4，另支持 MiniCPM-o 5.5 与 Cascade-3 30B-A3B，持续更新支持前沿模型。</p>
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

模型卡片：[Cascade-3 30B-A3B](docs/models/cascade3.md) · [Qwen4-35B-A3B](docs/models/qwen4.md) · [MiniCPM-o 5.5](docs/models/minicpm_o.md)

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

## 性能（实测）

2 × RTX 2080 Ti 22G（`sm_75`，280W），Qwen4-35B-A3B `UD-Q4_K_XL`，默认 2 卡 TP：

| 指标 | 实测 |
|---|---:|
| `llama-benchy --pp 10000` e2e TTFT | **1451.73 ± 2.83 ms** |
| `llama-benchy --tg 1000` decode | **208.02 ± 0.25 tok/s** |
| 固定 10k prompt prefill | **1.491–1.492 s（约 6702–6708 tok/s）** |
| 3000-token prompt prefill | **0.447 s（约 6710 tok/s）** |
| 3000 prompt + 64 greedy decode | **0.301 s（约 209 tok/s）** |
| 常驻服务显存 | **≤ 21062 MiB/卡** |

> 数值为当前构建的同机实测；GPU 温度、随机 prompt slice 与采样配置会造成波动。

## 演示

![Lajilao Qwen4 本地对话演示](docs/demo.gif)

## 友情链接

- [nlzy/turing-unlock](https://github.com/nlzy/turing-unlock)：RTX 2080 Ti 22G Tensor Core 解锁内核模块；⚠️ 功耗与硬件风险自负，lajilao 不依赖它。

## 许可

MIT License，见 [LICENSE](LICENSE)；第三方许可见 `third_party/`。
