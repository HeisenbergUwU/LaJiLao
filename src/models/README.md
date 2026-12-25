# models/ 目录约定 / Directory conventions

按「模型族」分目录，公共头文件镜像到 `include/lajilao/models/<同名目录>/`。
Group by model family; public headers mirror into `include/lajilao/models/<same-dir>/`.

```
src/models/<model_dir>/          include/lajilao/models/<model_dir>/
  <model>_model.cpp                <model>.hpp          # 配置、权重映射、推理入口 / config, weights, API
```

当前目录 / Current contents：

- `glimmer_1_5/`：主仓唯一模型实现，优化版 Muse-Glimmer 1.5 30B（sm_75）：
  Q4_K/Q8_1 DP4A + Turing INT8 TC MMQ、批量融合算子、GQA HMMA attention、
  双卡流水线、DFlash2 speculative decoding。
  The only model implementation in the main tree, optimized Muse-Glimmer 1.5 30B
  (sm_75): DP4A/TC quantized kernels, fused ops, GQA attention, dual-GPU pipeline,
  and DFlash2 speculative decoding.
  头文件在 `include/lajilao/models/glimmer_1_5/`。
- baseline 已移到 `playground/glimmer_1_5_baseline/`，只作正确性参考；
  通用 tokenizer 仍在 `src/core/tokenizer.cpp`。
  The baseline moved to `playground/glimmer_1_5_baseline/` as a reference only;
  the shared tokenizer remains in `src/core/tokenizer.cpp`.
