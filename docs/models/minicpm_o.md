## MiniCPM-o 5.5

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

---

[返回 README](../README.md)
