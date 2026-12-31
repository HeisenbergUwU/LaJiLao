## MiniCPM-o 5.5

推荐下载：官方 GGUF [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)；需要 `MiniCPM-o-5_5-Q4_K_M.gguf`（Thinker，约 21GB）、`audio/MiniCPM-o-5_5-audio-F16.gguf`、`tts/MiniCPM-o-5_5-tts-F16.gguf`、`tts/MiniCPM-o-5_5-projector-F16.gguf` 和 `token2wav-gguf/`（`encoder.gguf`、`flow_matching.gguf`、`flow_extra.gguf`、`causal_hift.gguf`、`prompt_cache.gguf`）。所有文件直接读取。

### 性能对比（2×RTX 2080 Ti 22G，280W，同模型）

| 指标 | lajilao MiniCPM-o | 对比主流引擎（llama.cpp 系） |
|---|---:|---:|
| Thinker 文本 decode | 170–190 tok/s | **~1.3–1.8×** |
| 1s 音频编码 | ~19ms | **~3.4×** |
| Token2Wav（94 tokens → 3.92s 音频） | ~0.36s（~10× 实时） | **~1.2×** |

### 智能能力（官方模型卡）

| 评测 | 分数 |
|---|---:|
| Omni-StreamingEval | **76.6** |
| FDB v1.5 | **86.4** |
| FDB v3 | **60.0** |
| AIME 2026 | **75.0** |
| GPQA-Diamond | **76.1** |
| MATH-500 | **98.4** |

- **接口**：CLI `lajilao-minicpm-o` / `lajilao-minicpm-o-duplex`，以及服务端 `POST /v1/duplex/session`、`POST /v1/duplex/unit?session_id=<id>`、`POST /v1/duplex/close?session_id=<id>`。`/v1/duplex/unit` 输入 1 秒 16kHz mono PCM16，返回文本、audio codes 和 base64 24kHz PCM16。纯 C++17/CUDA，运行时零 Python，`sm_75` only。
- **官方推荐采样**：Thinker 文本 温度 `0.6` / Top-p `0.95` / Top-k `20`（服务端默认）；全双工 Talker 语音 温度 `0.8` / Top-p `0.85` / Top-k `25`。
- **当前限制**：仅支持默认 `prompt_cache.gguf` 音色；视觉/视频输入、任意参考音频声纹、Web 文本聊天接入尚未实现；MiniCPM-o 默认通过 `/v1/duplex/*` 使用，`/v1/chat/completions` 会返回提示；全双工服务一次只支持一个活动会话。

---

[返回 README](../README.md)
