<table>
<tr>
<td width="210" align="center" valign="middle">
  <img src="docs/logo.png" alt="Lajilao logo" width="180" height="180">
</td>
<td valign="middle">
  <h1>Lajilao（垃圾佬）</h1>
  <p><strong>语言 / Language:</strong> 中文 | <a href="README_EN.md">English</a></p>
  <p>面向 <strong>2 × RTX 2080 Ti 22G（Turing <code>sm_75</code>）</strong> 的纯 C++17 / CUDA 本地推理引擎，运行时零 Python 依赖；默认 Qwen4-35B-A3B，支持官方与 AtomicChat 未审查权重。</p>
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
| 默认模型 Qwen4 | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL` shard 1 + 2（直接使用，无需转换） |
| 未审查 Qwen4（推荐） | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M` shard 1 + 2（直接使用，无需转换） |

```bash
# 将 $QWEN4_DIR / $QWEN4_UNCENSORED_DIR 替换为任意本地模型目录
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --revision 252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c --local-dir "$QWEN4_DIR"
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf \
  --local-dir "$QWEN4_UNCENSORED_DIR"
```

## 构建与测试

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## 快速开始

```bash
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
```

## 演示

![Lajilao Qwen4 本地对话演示](docs/demo.gif)

2 × RTX 2080 Ti 22G，本地 Qwen4-35B-A3B，实时录屏无加速。完整画质：[docs/demo.mp4](docs/demo.mp4)。

## Qwen4-35B-A3B（qwen4exp）

<details>
<summary><b>Qwen4 模型卡片（下载 / pp-tg 对比 / 架构 / 限制）</b></summary>

推荐下载：基座 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)；GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `UD-Q4_K_XL`（revision `252c8a4e...`）；未审查权重 [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · `AD-Q4_K_M`。lajilao 直接读取 shard 1 作为 `--model`，shard 2 直接作为 `--ple`，无需转换或其他中间文件。

### llama-benchy pp / tg 对比（2026-12-27）

2×RTX2080Ti 22G，280W，`--no-cache --pp 10000 --tg 1000 --runs 2`，每次仅运行一个引擎：

| 引擎 | decode `tg1000` | e2e TTFT (`pp10000`) | 真实 prefill | 相对 Qwen4 |
|---|---:|---:|---:|---:|
| **lajilao Qwen4 TP** | **200.68 ± 1.50 tok/s** | **2511.67 ± 97.31 ms** | **≈ 3.54k tok/s** | — |
| **Strata 无 draft** | 95.01 ± 0.59 tok/s | 5039.70 ± 14.97 ms | ≈ 1.83k tok/s | 慢 2.11× |
| **Strata MTP** | 136.63 ± 28.23 tok/s | 5433.37 ± 2.71 ms | ≈ 1.69k tok/s | 慢 1.47× |

> `pp10000 t/s` 列受 Qwen4 首个 SSE 空 delta 的 `ttfr` 影响会虚高，真实 prefill 以 `e2e_ttft` 估算；`tg512` 参考值 **206.66 tok/s**；固定 10000 token 纯模型 prefill 约 **4073 tok/s**。

### 固定 prompt 回归基准（2026-12-28）

2×RTX2080Ti 22G，`sm_75`，280W；固定 3000-token prompt（`760,6511,314,9338,369` × 600）+ 64 token decode，`--no-ple-preload --quiet --benchmark --spec 0 --no-lookup`：

| Run | Prefill | Decode |
|---|---:|---:|
| 1 | 0.599 s / 5006.8 tok/s | 0.298 s / 211.3 tok/s |
| 2 | 0.586 s / 5123.7 tok/s | 0.298 s / 211.7 tok/s |
| 3 | 0.592 s / 5070.3 tok/s | 0.298 s / 211.1 tok/s |

### 实现与限制

- 未审查权重：支持 AtomicChat `AD-Q4_K_M`（`token_embd/output` Q8_0、PLE 表 Q5_0、PLE 层 Q8_0/BF16），与 Unsloth `UD-Q4_K_XL` 量化布局并存。
- 双卡 TP：GDN/QSA 按头切分、MoE 按专家内 F/2 切分、LM head 词表对半；融合 HC update/read、router、GDN conv/prepare 与 P2P 双缓冲 allreduce。
- Prefill：`kPrefillChunk=1024`，INT8 Tensor Core 稠密/MoE/router，FP16 WMMA PLE/indexer，QSA indexer 支持长上下文。
- Decode：Q4_K 稠密/PLE/LM head 副本，QSA top-k/split-KV/merge，eager aux stream overlap，PLE 页缓存常驻；跨请求 prefix cache 可用。
- 正确性：固定 prompt 前 5 token 与 Strata 一致（`11751 13 561 6511 314`，`lajilao_qwen4_test` PASS）；近 tie token 6/8 因量化分歧为 `9564 ... 19241`。
- 限制：PP/串行路径长上下文 QSA（>2048）未支持，TP 批量路径支持到 `--context`；CLI 仅贪心；MTP 尚未达标；context 262144 常驻约 18596 MiB/card，524288 会 OOM。

- 完整优化教程：[docs/qwen4_optimization_tutorial.md](docs/qwen4_optimization_tutorial.md)；源码快照在 `playground/qwen4_optimization/`。

</details>

## 友情链接

- [nlzy/turing-unlock](https://github.com/nlzy/turing-unlock)：RTX 2080 Ti 22G Tensor Core 解锁内核模块；⚠️ 功耗与硬件风险自负，lajilao 不依赖它。

## 许可

MIT License，见 [LICENSE](LICENSE)；第三方许可见 `third_party/`。
