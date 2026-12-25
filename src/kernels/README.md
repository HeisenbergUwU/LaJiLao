# kernels/ 目录约定 / Directory conventions

按模型分目录，与 `src/models/<model_dir>/` 同名，供该模型的实现内部使用。
Group by model directory matching `src/models/<model_dir>/`; headers here are
implementation-internal.

```
src/kernels/<model_dir>/
  <model>_*.cu / *.cuh   # 模型专用 CUDA kernel / model-specific CUDA kernels
```

- 只放模型相关的 CUDA kernel；与模型无关的基础封装放 `src/core/`。
  Model-specific kernels only; shared primitives belong in `src/core/`.
- 新 kernel 必须附数值正确性测试（见 `tests/`）。Baseline 的 kernel 已随 baseline
  移到 `playground/glimmer_1_5_baseline/`。
  Every new kernel needs numerical correctness tests (see `tests/`). Baseline
  kernels moved with the baseline to `playground/glimmer_1_5_baseline/`.

当前目录 / Current contents：

- `glimmer_1_5/`：优化版模型内核（sm_75）：融合算子、Q4_K/Q6_K 量化 GEMV/GEMM、
  批量 attention、DFlash2 drafter、embedding/普通算子。
  Optimized model kernels (sm_75): fused ops, Q4_K/Q6_K quantized GEMV/GEMM,
  batched attention, DFlash2 drafter, and embedding/basic ops.
