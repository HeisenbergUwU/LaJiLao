## MiniCPM-o 5.5

Recommended downloads: official GGUF [openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf); required files are `MiniCPM-o-5_5-Q4_K_M.gguf` (Thinker, ~21GB), `audio/MiniCPM-o-5_5-audio-F16.gguf`, `tts/MiniCPM-o-5_5-tts-F16.gguf`, `tts/MiniCPM-o-5_5-projector-F16.gguf`, and `token2wav-gguf/` (`encoder.gguf`, `flow_matching.gguf`, `flow_extra.gguf`, `causal_hift.gguf`, `prompt_cache.gguf`). All files are read directly.

### Performance vs. mainstream engines (2×RTX 2080 Ti 22G, 280W, same model)

| Metric | lajilao MiniCPM-o | vs. llama.cpp family |
|---|---:|---:|
| Thinker text decode | 170–190 tok/s | **~1.3–1.8×** |
| 1s audio encoding | ~19ms | **~3.4×** |
| Token2Wav (94 tokens → 3.92s audio) | ~0.36s (~10× realtime) | **~1.2×** |

### Intelligence (official model card)

| Benchmark | Score |
|---|---:|
| Omni-StreamingEval | **76.6** |
| FDB v1.5 | **86.4** |
| FDB v3 | **60.0** |
| AIME 2026 | **75.0** |
| GPQA-Diamond | **76.1** |
| MATH-500 | **98.4** |

- **Interfaces**: CLI `lajilao-minicpm-o` / `lajilao-minicpm-o-duplex`, plus server `POST /v1/duplex/session`, `POST /v1/duplex/unit?session_id=<id>`, `POST /v1/duplex/close?session_id=<id>`. `/v1/duplex/unit` takes 1s of 16kHz mono PCM16 and returns text, audio codes and base64 24kHz PCM16. Pure C++17/CUDA, zero Python at runtime, `sm_75` only.
- **Official sampling defaults**: Thinker text temperature `0.6` / Top-p `0.95` / Top-k `20` (server default); full-duplex Talker speech temperature `0.8` / Top-p `0.85` / Top-k `25`.
- **Current limits**: only the default `prompt_cache.gguf` voice is supported; vision/video input, arbitrary reference-audio voice cloning, and Web text-chat integration are not implemented yet; MiniCPM-o is served via `/v1/duplex/*` and `/v1/chat/completions` returns a hint; the full-duplex server supports one active session at a time.

---

[Back to README](../README_EN.md)
