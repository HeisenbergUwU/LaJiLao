## MiniCPM-o 5.5

Recommended downloads: official GGUF [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf); required files are `MiniCPM-o-5_5-Q4_K_M.gguf` (Thinker, ~21GB), `audio/MiniCPM-o-5_5-audio-F16.gguf`, `tts/MiniCPM-o-5_5-tts-F16.gguf`, `tts/MiniCPM-o-5_5-projector-F16.gguf`, and `token2wav-gguf/` (`encoder.gguf`, `flow_matching.gguf`, `flow_extra.gguf`, `causal_hift.gguf`, `prompt_cache.gguf`). All files are read directly.

### Speed vs. llama.cpp (2×RTX 2080 Ti 22G, 280W, same model)

| Metric | lajilao MiniCPM-o | llama.cpp / llama.cpp-omni | Comparison |
|---|---:|---:|---:|
| Thinker text decode | **170–190 tok/s** | llama-omni `--no-tts` ~135 tok/s; `llama-cli` 102–108 tok/s | **~1.3–1.4× / 1.6–1.8×** |
| 1s audio encoding | **19.17 ms** | llama-omni audio prefill ~65 ms | **~3.4×** |
| Token2Wav (94 tokens → 3.92s audio) | **~0.36 s** (~10× realtime) | llama.cpp-omni GPU reference infer ~0.42 s | **~1.18×** |

> Token2Wav waveform correlation `0.999999885` vs. the llama.cpp-omni GPU reference; RMS diff `1.27 LSB`.

- **Thinker**: Qwen3.5-35B-A3B MoE (Q4_K_M, dual-GPU TP + CUDA Graph + fused allreduce), text decode ~**170–190 tok/s** (same host llama.cpp-omni ~135 tok/s, llama-cli ~102–108 tok/s); greedy output matches the reference prefix.
- **Full-duplex audio backend**: AudioEncoder (Whisper encoder + projector, ~19ms per 1s audio) → Thinker (1s units, LISTEN/SPEAK decision) → Talker (20 layers, 25Hz audio codes) → Token2Wav (24kHz mono PCM16, ~0.36s per segment / ~10× realtime); waveform correlation `0.999999885` vs. the llama.cpp-omni GPU reference.
- **Interfaces**: CLI `lajilao-minicpm-o` / `lajilao-minicpm-o-duplex`, plus server `POST /v1/duplex/session`, `POST /v1/duplex/unit?session_id=<id>`, `POST /v1/duplex/close?session_id=<id>`. `/v1/duplex/unit` takes 1s of 16kHz mono PCM16 and returns text, audio codes and base64 24kHz PCM16. Pure C++17/CUDA, zero Python at runtime, `sm_75` only.
- **Current limits**: only the default `prompt_cache.gguf` voice is supported; vision/video input, arbitrary reference-audio voice cloning, and Web text-chat integration are not implemented yet; MiniCPM-o is served via `/v1/duplex/*` and `/v1/chat/completions` returns a hint; the full-duplex server supports one active session at a time.

---

[Back to README](../README_EN.md)
