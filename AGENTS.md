# AGENTS.md — Lajilao Collaboration Rules

This file is for AI coding agents and human contributors working in the lajilao repository. Read it and the target-hardware constraints in `README.md` before making changes.

## One-Line Summary

Lajilao is a pure C++/CUDA local LLM inference engine and application suite for **2 × RTX 2080 Ti 22G (Turing, `sm_75`, 22GB VRAM each)**, including an inference runtime, dual-GPU tensor parallelism, an OpenAI-compatible server, and a CLI app.

## Current State & Metrics

Hardware: 2 × RTX 2080 Ti 22G (`sm_75`), 280W power limit per card, dual-GPU TP (`gpus: [0, 1]`).

Latest measured baseline — **2027-01-01**, resident `lajilao-server` Qwen4:
- Model: Qwen4-35B-A3B UD-Q4_K_XL (`--models /tmp/opencode/models-qwen4-q4kxl-lookup.json`, context 409600, `spec: 15`, `lookup: true`; `llama-benchy` omits temperature so the Qwen4 official sampling default temperature 1.0 / top_p 0.95 / top_k 20 is used).
- Tool: `llama-benchy 0.4.0 --no-cache --skip-coherence --latency-mode none` (tokenizer falls back to `gpt2` approximation).
- `--pp 10000`: cool-state **e2e TTFT 1448.51–1782.59 ms** (latest 1451.73 ± 2.83 ms at 53/57 °C start after GDN step loop unroll4 + QSA indexer b-loop unroll8; previous 1448.51 ± 26.43 ms after MoE down QT13 dual rowgroup + scale-register preload and MoE gate/up paired scale loads, 1466.98 ± 19.41 ms after QSA indexer split4 key layout, 1467.61 ± 1.00 ms after N=1024 double-row gemm dispatch, 1467.51 ± 18.73 ms after MoE down QT14 MAXM32->48 tile, 1450.66 ± 9.50 ms after MoE down QT13 MAXM32->64 tile, 1476.91 ± 18.26 ms after removing dead `moe_act_stats` launch + unused `slot_dest` store, 1457.49 ± 2.70 ms after QSA indexer scores tail-check move, 1450.02 ± 19.39 ms after QSA indexer topk barrier trim + PLE conv block-128 spread, 1492.96 ± 1.01 ms after HC-down split-K reduce + act-quant fusion, 1477.62 ± 27.93 ms after dynamic HC-down split-K (2 for T>=1600, 4 otherwise), 1469.84 ± 0.17 ms after GDN norm/quant barrier+shared cleanup, 1477.41 ± 3.76 ms after GDN conv/prepare fusion, 1467.44 ± 26.95 ms after GDN step `s_beta/s_decay` float2 shared-load packing, 1528.11 ± 7.50 ms after QSA sparse unified kvbuf K prefetch, 1489.13 ± 8.13 ms after MoE down QT13 3-block occupancy (`sw` stride 176B + `launch_bounds(256,3)`) and gate/up QT12 `s_sch` stride 12, 1472.60 ± 9.53 ms at 55/58 °C after gdn_step batch split4 contiguous-float4 lane mapping, 1492.56 ± 5.62 ms after b-based s_xq swizzle in MoE gate/up + down + `gemm_q8_0_tc`, pair-swizzled s_dx/s_sx in gate/up + down + s_dx word swizzle in gemm + s_acts stride36 in gate/up + qsa indexer qs chunk swizzle; previous 1472.38 ± 9.17 ms at 54/57 °C after `XQ_STRIDE=256` in MoE down and `hc_up_finalize_tc_batch`, 1539.43 ± 2.16 ms at 56/57 °C after hc_up 24-token tile + `launch_bounds(128,7)`, 1515.88 ± 9.43 ms after dense QSA shared-layout swizzle + split-K compact 10-warp grid for N=260 HC projections, 1541.44 ± 5.19 ms after QSA sparse shared-layout swizzle + QSA indexer 16-lane scores + `hc_up_finalize_tc_batch` WriteX skip, 1568.31 ± 6.77 ms after MoE gate/up token-tile parallel grid, 1703.45 ± 7.53 ms and 1680.83 ± 2.17 ms; 1802.43 ± 1.49 ms; random Sherlock Holmes prose slice, ~9.1k server tokens; do not trust the `pp10000` t/s column under `--latency-mode none`). Earlier 1762–1922 ms values used different random prompt slices and GPU temperatures, so compare TTFT only alongside prompt token count/thermal state.
- `--tg 1000` (after `pp10000`): **193.75–207.56 tok/s** depending on sustained thermal/prompt-lookup state (cool ≈207, hot ≈194; latest 208.02 ± 0.25 / peak 208.50 from 53/57 °C start to 66/73 °C end, earlier 206.53 ± 0.06 / peak 207.00, 203.42 ± 0.25 / peak 204.00, 207.07 ± 0.28 / peak 207.50, 207.03 ± 0.34 / peak 207.50, 203.60 ± 0.22 / peak 204.00, 207.09 ± 0.28 / peak 207.50, 203.76 ± 0.49 / peak 204.50, 206.96 ± 0.35 / peak 207.50, 207.18 ± 0.30 / peak 207.50, 206.94 ± 0.31 / peak 207.50, 207.16 ± 0.46 / peak 207.50, 203.12 ± 0.28 / peak 203.50, 206.85 ± 0.40 / peak 207.50, 206.66 ± 0.27 / peak 207.00, 203.70 ± 0.08, 206.54 ± 0.10 / peak 207.00, 203.55 ± 0.39 and 207.36 ± 0.13 / peak 208.00, 206.81 ± 0.20 / peak 207.50, 203.41 ± 0.41 and 204.40 ± 0.66 / 206.98 ± 0.42; earlier 206.74/207.15/206.87/206.97 and 204.03 with 69/75 °C ending state; best measured 207.56 ± 0.52, peak 208.50; decode path unchanged this round). Short `--pp 128 --tg 1000`: **216.85–217.44 tok/s**; `--pp 128 --tg 256`: **218.66 tok/s**. Pre-session baseline on the same config was 168.28 ± 0.22 tok/s.
- Peak VRAM observed: **21062 MiB/card** (both cards), server loaded after adding Q8 TC prefill copies for PLE BF16 weights and QSA indexer projections (+84 MiB/card); 280W power limit retained.

CLI regression checks after the same optimization pass (context 16384, `--no-ple-preload`, `--spec 0 --no-lookup`, thermal-throttled values):
- 3000-token prompt + 64 greedy tokens: decode **0.300–0.307 s = 205.5–210.0 tok/s** (latest 0.301 s / 209.3 tok/s), prefill **0.447 s (6710 tok/s)** (latest GDN step unroll4 + QSA indexer unroll8 + MoE down QT13 dual rowgroup + scale-register preload + gate/up paired scale loads + QSA indexer split4 key layout + N=1024 double-row gemm + MoE down QT14 MAXM48 + MoE down QT13 MAXM64 + dead moe_act_stats/slot_dest removal + QSA indexer scores tail-check move + QSA indexer topk barrier trim + PLE conv block-128 spread + HC-down split-K reduce + act-quant fusion + dynamic HC-down split-K + GDN norm/quant cleanup + GDN conv/prepare fusion + GDN step `s_beta/s_decay` float2 packing + QSA sparse unified kvbuf K prefetch + MoE down QT13 3-block occupancy + gate/up QT12 s_sch stride12 + gdn_step split4 float4 lane mapping + b-based s_xq swizzle + s_dx/s_sx pair swizzle + s_acts stride36 + gemm s_dx word swizzle + indexer qs swizzle + `XQ_STRIDE=256` in MoE down/hc_up + `hc_up_finalize_tc_batch` 24-token tile + dense QSA swizzle + split-K compact 10-warp grid + QSA sparse swizzle + QSA indexer 16-lane scores + hc_up WriteX + MoE gate/up token-tile parallel grid + QSA sparse V-preload/acc2 + GDN step float2 + hc_up_finalize quantized-xn + MoE gate/up QT12/QT13 predecoded scales + MoE down QT13 s_sx + QSA sparse cell-id reuse + half-scale `gemm_q8_0_tc` + Q8 TC PLE/indexer + two-token TC dense QSA + multi-token indexer scores).
- 9546-token Sherlock prose + 257 greedy tokens: decode **1.257 s = 203.6 tok/s**, prefill 1.969 s (4849 tok/s).
- Fixed 10000-token repeated prompt prefill: cool-state **1.491–1.492 s = 6702–6708 tok/s** after GDN step `gdn_step_tp_batchf2_kernel` t-loop `#pragma unroll 2->4` (bit-identical random dump T2048/T257; microbench T2048 1044->1034 us -1.0%, T1000 511.5->507.0 us -0.9%, 64 regs 16B spill but net win) and `qsa_indexer_scores_l16_kernel` main b-loop `#pragma unroll 8` (bit-identical score dump; 101 regs; microbench T2048 base8192 1143->1130 us -1.1%, T1000 547->540.6 us -1.2%, T256 191->177 us -7.1%; cooled 55/58 °C A/B pre 1.493–1.494 vs new 1.491–1.492 s ~ -1.5 ms), MoE down QT13 groups warps as 2 rowgroups x 4 token groups (each warp computes two 16-row fragments x 16 tokens, halving activation shared loads; skew microbench T2048 494->452 us -8.4%, T1000 267->238 us -10.7%, T512 143.4->135.7 us -5.4%, dump bit-identical), MoE down QT13/QT14 preload Q4_K/Q6_K scales into registers per chunk (QT13 3 uint32 per row, QT14 uint2 per row per n) instead of scalar shared reads (skew microbench QT13 515->494 us -4.1%, QT14 527->505 us -4.1%, dump bit-identical), and MoE gate/up pair adjacent scale entries in per-j uint32/uint2 shared loads (QT13 929->894 us -3.8%, QT12 neutral, bit-identical; fixed-10k same-temp alternating pre 1.511–1.515 vs new 1.497–1.503 s ~ -10 ms; combined end-to-end fixed-10k ~ -9–12 ms), `qsa_indexer_scores_l16_kernel` splits each 16-lane key load into two contiguous 4-float chunks at dims `l16*4..+3` and `64+l16*4..+3` (matching q_idx chunks `h*32+l16` / `+16`; halves global L1 sectors per instruction 16->8 with same load/FMA/shuffle counts; FP sum order changes but qwen4_test PASS and 3000-token 64-token greedy output identical; microbench T2048 base8192 1288->1143 us -11.2%, T1000 612->547 us -10.7%; same-temp fixed-10k alternating pre 1.520–1.521 vs new 1.514–1.517 s ~-3–7 ms), `gemv_q8_0_batch` dispatches a new `gemm_q8_0_tc_dbl_kernel<false>` for `N==1024 && T>1600` (each warp handles two rt groups =32 output rows x64 tokens, halving shared xq/dx activation loads; 128 regs 0 spill, 17408B smem, 2 blocks/SM; random N=1024 T=1792 dump bit-identical; greedy identical; microbench T2048 125->112 us -10.3%, T1808 119->111 us -7.1%; T<=1600 and other N keep original path since T1536 87 vs107 us, N6208 636->666 us / N4608 467->505 us; same-temp fixed-10k alternating pre 1.522 vs new 1.516–1.521 s ~-4 ms), `moe_down_tc_kernel<14>` raises token tile MAXM 32->48 (TG_TOK=24, NTILES=3, acc[3][4], shared 29376B, `launch_bounds(256,2)` 128 regs 0 spill / 2 blocks per SM; weight shared reloads per token -33%; QT14 dump bit-identical; skew microbench T2048 571->533 us -6.8%, T1000 314->288 us -8.4%, T512 174->166 us -4.5%; same-temp fixed-10k alternating pre 1.528–1.530 vs new 1.523–1.527 s ~-4–5 ms; MAXM64 rejected: shared 34048B / 1 block per SM, 571->740 us), `moe_down_tc_kernel<13>` doubles token tile MAXM 32->64 (TG_TOK=32, NTILES=4, acc[4][4], shared s_xq 64*256 + s_dx/s_sx 8*64 + s_src 64 = 32000B, `launch_bounds(256,2)` 126 regs 0 spill / 2 blocks per SM; halves per-token shared weight reloads; QT13/QT14 random dumps bit-identical; skew microbench T2048 545->517 us -5.2%, T1000 283->280 us, T512 154->149 us; A/B pre 1.520 s @54/58°C, new 1.524 s @61/68°C, same-temp alternating pre 1.534–1.538 vs new 1.528–1.532 s ~-6 ms), removing the unused `moe_act_stats` launch per MoE layer (stats output was never read by `moe_expert_down_grouped`; ~4.2 ms GPU sum in nsys) and dropping the dead `slot_dest` store in `moe_csr_kernel` (final cooled A/B: pre 1.525 s @55/58°C; same-temp alternating pre 1.531–1.532 vs new 1.528 s @64–70°C and pre 1.532–1.535 vs new 1.532–1.533 s @67–71°C, no regression; refreshed nsys confirms `moe_act_stats` is gone and `gemv_q8_0_splitk_reduce_act_quant` averages 15.3 us/call), `qsa_indexer_scores_l16_kernel<4>` moves the `t0+tk>=T` guard from skipping the dot-product loop to predicated score store `if (lane==0 && t0+tk<T)` (bit-identical outputs at T=257/1000/2048; microbench T2048 base8192 1305->1287 us -1.4%, T1000 622->613 us; alternating fixed-10k within noise), QSA `qsa_indexer_topk_batch_kernel` removes the per-pass hist-zero barrier + trailing barrier (zero next-pass hist by warps 8..15 while warp0 scans; `TOPK_BIT_IDENTICAL`, microbench T2048 base8192 365.0->360.9 us -1.1%) and `ple_conv_update_batch_kernel` launches 64 blocks x128 threads instead of 32x256 to use 64 SMs (`ple_apply_batch` T2048 2016->1957 us -2.9%; alternating fixed-10k 1.530–1.541 vs 1.531–1.538 within noise), HC-down splits `gemv_q8_0_batch_splitk_act_quant` fuses split-K `gemm_splitk_reduce_kernel` + `hc_up_act_quant_batch` into one 256-thread block per token (8 warps = 8 x32 blocks; writes only the 4 `raw_off` inject floats to `lo_raw`, skipping the first-256 write/read; bit-identical q/d/last4 random dump; microbench T2048 167.3->157.0 us -6.1%, T1808 164.2->154.2 us, T1000 split4 90.4->84.0 us, T512 split4 64.6->61.2 us; same-temp fixed-10k alternating 1.539–1.541 -> 1.535–1.536 s; greedy tokens identical), HC-down `gemv_q8_0_batch_splitk` uses `split_k=2` for `T>=1600` and 4 otherwise (N=260 K=8192 microbench T2048 split4 165.6->153.0 us -7.6%, T1808 159.3->149.3 us -6.3%, while T<=1536 keeps split4/8 where 4/8 best; changes K summation order but 3000-token 64-token greedy output identical and both test suites pass; same-temp fixed-10k alternating A/B 1.543–1.546 -> 1.540–1.542 s), GDN `gdn_norm_quant_batch_kernel` drops redundant `buf` shared staging, `inv` broadcast and 2 of 3 `__syncthreads` (each thread reads warp `red` directly and passes register `v` to `write_split_block_from_warp`; bit-identical random dump; microbench T2048 80.1->77.2 us -3.7%, T1000 40.5->39.1 us; end-to-end alternating A/B 1.537–1.549 s within thermal noise), GDN `gdn_conv_tp_batch_kernel` fuses `gdn_prepare_tp_batch` normalization for q/k heads (one warp reduction per head per token inside conv; skips writing q/k conv_out and the separate prepare kernel, saving ~33.5 MB/call traffic; qn/kn/conv_v/hist random dump bit-identical; microbench T2048 202.9->140.1 us -31%, T1000 101.5->71.2 us, T512 53.5->36.8 us; cool fixed 10k A/B 1.538->1.529 s, hot alternating 1.551–1.556 -> 1.545–1.547 s), GDN step `gdn_step_tp_batchf2_kernel` packs `s_beta`/`s_decay` into `float2 s_bd[1024]` (one LDS.64 per token instead of two LDS.32; bit-identical; microbench T2048 1072->1037 us -3.3%; cool A/B 1.539->1.534 s, hot alternating A/B +1–4 ms), QSA sparse unified `kvbuf[8]` register prefetch of next tile K overlapped with PV, K staging `__syncwarp()` instead of block barrier, `__launch_bounds__(128,3)` (168 regs 0 spill; bit-identical; microbench T2048 2938->2882 us -1.9%, T1000 1443->1417 us; hot alternating 10k A/B +1–4 ms), MoE down QT13 template `sw` row stride 240->176B + `__launch_bounds__(256,3)` (bit-identical; 80 regs 0 spill, occupancy 49.7%->74.5% = 3 blocks/SM, skew microbench T2048 560->545 us -2.4%, T1000 297->283 us, T512 163->154 us), gate/up QT12 `s_sch` row stride 8->12 uint32 (+1KB to 32768B shared, bit-identical; store conflicts 0.82M->0.10M, QT12 T2048 892->886 us), `gdn_step_tp_batchf2_kernel` split4 lane mapping (each lane owns two contiguous float4 key spans `lane*4..+3` and `64+lane*4..+3`; state load/store 4×float2→2×float4, per-token q/k 8×LDG.64→4×LDG.128; microbench T=2048 1102->1079 us -2.1%, 64 regs; summation order changed, qwen4_test prefix and long-prompt greedy output identical, 10k same-temp A/B 1.554->1.543 s), quarter-warp-aware b-based s_xq swizzle `sw=((b>>2)&1)<<4` in MoE gate/up QT12/QT13, MoE down QT13/QT14 and `gemm_q8_0_tc` (all bit-identical; gate/up store conflicts 2.97M->0.82M, microbench QT12 909->886 us, QT13 954->934 us; down store conflicts 1.2M->153k, QT14 572->560 us, QT13 570->555 us; gemm store conflicts 3.4M->1.73M->0.48M, N6208 T2048 660->640 us), pair-swizzled `s_dx`/`s_sx` layouts `pair*16 + ((b^(pair&7))*2) + bit` in gate/up and down (store conflicts gate/up 7.0M->3.0M, down 2.15M->1.2M; bit-identical), `s_acts` token stride 36 in gate/up (QT12 +acts 927->915 us, bit-identical), `s_dx` word XOR swizzle in gemm, QSA indexer `qs` chunk XOR swizzle (load conflicts 262k->0, 1322->1305 us), `XQ_STRIDE` 272->256 in MoE down (`moe_down_tc_kernel` QT14/QT13 bit-identical, T2048 skew microbench 637->591 us -7.2% / 658->597 us -9.2%, T1000 344->323 / 343->314 us) and `hc_up_finalize_tc_batch` (bit-identical, T2048 260->237 us -8.6%, T1808 233->213 us, T1000 133->120 us; end-to-end 10k 1.584->1.565 s -19 ms), `hc_up_finalize_tc_batch` 24-token CTA tile + `__launch_bounds__(128,7)` (bit-identical, microbench T2048 292->258 us -11.3%, T1808 256->233 us, T1000 150->133 us; full nsys avg 315->296 us, total 245.8->231.1 ms), dense QSA `qsa_attention_dense_tc2_batch_kernel` swizzled sP/sS/V shared layout + paired uint32 V staging (bit-identical, microbench 1541->1390 us -9.8%), `gemm_q8_0_tc` split-K template WARPS=10 compact grid when it reduces y-blocks (N=260 HC down: bit-identical, T2048 188->164 us -12.6%, T1000 119->87 us -27%), QSA sparse attention swizzled sP/sS/V shared layout with conflict-free PV loads and uint32 paired V staging (bit-identical, microbench 3458->2965 us -14%), QSA indexer scores 16-lane two-head interleaved reduction (1847->1323 us at base=8192 -28%), `hc_up_finalize_tc_batch` template `WriteX` skipping unused batched-prefill x_out write (-5% kernel, 309->294 us T=2048), MoE gate/up token-tile parallel grid (`tile_offsets` prefix from `moe_csr`; grid x=8 row blocks, y=512 one CTA per (expert,64-token tile), persistent loop for >512 tiles; observed routing skew max=1635 tokens/32 hot experts; skew microbench QT12 1439->982 us -32%, QT13 1503->1022 us -32%), QSA sparse attention `mma_acc2` + all-8-cell V prefetch before softmax (regs 168->150, microbench 3544->3473 us), GDN step float2 coalesced row-pair layout (-9.6%), `hc_up_finalize_tc_batch` quantized-xn path (-18–19% microbench, T>=64), MoE gate/up QT12 half2 + QT13 balanced xq/predecoded scales, MoE down QT13 `s_sx`, QSA sparse cell-id prefetch, half-scale `s_dx` in `gemm_q8_0_tc`, Q8 TC prefill copies for PLE BF16 and QSA indexer, multi-token indexer score tiling, two-token TC dense QSA, vectorized batch HC update/norm/quant (81% DRAM-bandwidth bound; 15.0% local-DRAM-oriented phase-B/C merge rejected because hc_update is NVLink P2P-bound at ~41 GB/s per direction; MoE down weight predecode tested and rejected (shared-wavefront bound); `gemm_q8_0_tc` xq-staging half-XOR swizzle / split-lane shuffle rejected (extra address/shuffle cost outweighed store conflicts); MoE gate/up tail `nt` skip rejected (+2% branch overhead) and grid-y sweep no gain; `hc_up_finalize_tc_batch` 16/32/40/48/64-token tiles rejected (24-token + 7-block launch bounds best; VSTRIDE 66->64 slightly slower); MoE slot_reduce preload/`__ldcs`/`__ldg` rejected (already 81% DRAM, 91% occupancy); hc_up_finalize xq/s_dx swizzle reduced store conflicts (307k->159k) but no time change; QSA sparse/dense sO pair-swizzle rejected (fewer conflicts but 2942->2961 us); QSA sparse 4-block occupancy infeasible without restructuring (union+overhead shared 18.6KB >16.4KB threshold); QSA sparse K direct-global-load rejected (2970->3910 us due latency); QSA sparse V staging uint4 packing rejected (runtime lane permutation spilled 16B, 2897->3187 us); MoE gate/up MAXM32 3-block rejected (smaller tiles doubled weight/barrier overhead: QT12 886->1014 us, QT13 933->1241 us); MoE down 32-row CTA rejected (halved warp weight-decode amortization: QT14 567->786 us, QT13 545->779 us); MoE down QT14 split-half xq for 3 blocks rejected (extra barriers/staging halves: 567->617 us); MoE gate/up interleaved float4 s_dxsx rejected (QT12 neutral, QT13 926->954 us); GDN shared q/k tile staging rejected (L1TEX still 89%, 1072->1120 us); GDN 2-col 32-lane rejected (1072->1308 us); GDN 4-col/warp rejected (1070->1130 us); hc_up_finalize 2-stream c-pair activation reuse rejected (80 regs / 6-block occupancy, T2048 236->270 us); gemm_q8_0_tc double-row warp (32 output rows x64 tokens) rejected for N!=1024 / T<=1600 (N6208 636->666 us, N4608 467->505 us, N8192 832->876 us, N512 64->83 us, T1536 N1024 87->107 us; only N1024 T>1600 wins due 2-block grid wave effect); TC weight layout interleave (per-lane uint4 load replacing 4 scalar loads) rejected (fresh baseline N6208 634->633 us, hc_up 237->239 us; model unchanged); gemm_q8_0_tc warp 32rows x32tokens tiling rejected (weight reload doubles: fresh baseline N6208 634->672 us, N2048 223->234 us; registers 78 / smem 8.7KB); QSA indexer removing n_kv/n_bid arrays bit-identical but +0.5% only (1305->1298 us) not retained; QSA indexer 32-lane 4-head mapping rejected (halves key load sectors but doubles shuffles: T2048 1288->1842 us); QSA indexer KT8 shared-key double-buffer rejected (T2048 1143->1249 us, T1000 547->598 us, T256 191->341 us: fewer blocks underfill SMs and extra shared/barrier cost outweighs key reuse); GEMM small-shared per-b-block streaming 128-token kernel rejected (4352B smem, 128 regs 0 spill, 2 blocks/SM but per-b barriers 64x2 per CTA and scattered xq staging dominate: N6208 T2048 635->941 us, N4608 469->741 us, N8192 834->1231 us, N1024 T1536 87->140 us); GDN step `__launch_bounds__(256,1)` variant (96 regs 0 spill vs 64 regs 16B spill) microbench T2048 1032->1011 us / T1000 507->493 us but cooled fixed-10k A/B neutral (pre 1.491-1.508 s vs new 1.490-1.492 s), so reverted; QSA sparse further experiments rejected (PV loop ck0/nt swap to hoist sP a0 produced identical shared_ld 44.24M wavefronts/time because ptxas already CSEs a0; prefetching V loads before score caused 40B spill and T2048 2907->3335 us; moving V loads just before sS barrier 164 regs but T2048 2907->2913 us and T1000 slower; `__ldg` 2907->2945 us and `__ldcg` 2907->3010 us slower than default const-restrict LDG; gdn_conv_tp_batch V-branch unroll4 neutral 139.8 vs139.8 us; partial V prefetch j=1/2/4 before score 150 regs 0 spill but slower T2048 2915-2924 ->2948-2965 us; hc_update hoisting both peer_y float4 loads before h update P2P microbench T2048 377.9 ->397.4 us slower; hc_update h load/store streaming cache hints (`__ldcs`/`__stcs`) rejected (P2P T2048 377.8->377.9 us neutral, local 351->359 us slower; ncu shows h DRAM read/write 67MB each dominates 67% DRAM throughput); MoE gate/up packing s_dx/s_sx into float4 s_dxsx[256] rejected (QT12 T2048 881.6->888.4 us, QT13 893.2->896.3 us; LDS.128 broadcast does not reduce shared wavefront volume vs two LDS.64); QSA sparse bank-conflict targeting rejected (KSTRIDE 264->280 neutral T2048 2903 vs 2899-2915 us; writing K as STS.64/32 re-vectorized to STS.128 by ptxas; forcing V staging to a conflict-free dummy address did not reduce ncu bank-conflict count (6.64M->6.40M) and slowed T2048 2906->2959 us, so the metric is not an actionable time bottleneck); MoE gate/up coalesced xq staging rejected (8-lane/block cooperative word load T2048 QT13 929->1402 us, inst 215M->321M; padded 2176B/token 2-lane half-block layout with shfl exchange cut global sectors 78M->29M but QT13 894->935 us and QT12 neutral, confirming shared/instruction issue rather than xq global traffic); MoE down scale preload alone on uniform routing mixed at small T but skew hot-expert microbench wins and was kept with QT13 rowgroup; GEMM `gemm_q8_0_tc` 2-lane/block half-block shuffle staging rejected (N6208 T2048 635->648 us, N1024 T2048 111->120 us, N8192 836->855 us: weight-load bandwidth bound, xq sector reduction not limiting); hc_up_finalize adjacent-d pair `uint16` load lane permutation rejected (3000-token dump md5 mismatch: changed dloc mapping no longer matches pre row mapping; microbench gain invalid); MoE down QT14 dual rowgroup rejected (2 rowgroups x 3 token groups at 192 threads: 168 regs, 0 spill, T2048 skew 513->561 us, T1000 280->304 us, T512 165->177 us; 256-thread variant forced to 128 regs 614 us: QT14 activation loads were already CSE-hoisted by ptxas, only ~3% shared-load reduction while weight loads doubled and occupancy dropped 16->12 warps/SM); MoE down QT14 aligned-row weight preload split rejected (T2048 509->522 us, T512 163->172 us); GEMM 128-token-tile variant rejected (34816B smem -> 1 block/SM, N6208 T2048 635->1003 us, N4608 467->757 us, N8192 833->1330 us); GDN step 32-lane-per-column (4 dims/lane, grid 16x16) rejected (shuffle count 2.5x and 1.7ms vs 1044 us T2048); GEMM 112/72-token tiles rejected (112 tile 30720B smem drops occupancy 3->2 blocks and N6208 T2048 635->705 us; 72 tile keeps 3 blocks but launch_bounds(256,3) caps regs 80 and spills, 630->695 us); MoE gate/up row-half merged 128-thread/4-warp variant rejected (halves activation shared wavefronts and keeps total weight loads, but 254-255 regs and occupancy 8 warps/SM: QT12 T2048 882->1014 us, QT13 893->1160 us); QSA sparse sP packed uint32-store via shuffle rejected (T2048 2884->2900-2922 us; ncu shows shared-store bank conflicts 6.64M mostly from K store 2.21M and V store 3.23M); GEMM split-K WARPS9 rejected despite microbench +1.4% on N260 K8192 split2 T2048/1808 (153->151 us, 149->147 us) because cooled fixed-10k A/B was neutral (pre 1.489-1.491 s vs new 1.491-1.492 s); nsys prof12 confirms load-time repack/quant kernels span 0.6-30.5 s while prefill span 33.2-34.7 s (top prefill: gemm_q8_0_tc<0,8> 444.7ms, gdn_step 351.2ms, hc_update 319.6ms, QSA sparse 263.7ms, gate/up QT12 247.0+QT13 174.3ms, hc_up 211.4ms, down QT14 162.9+QT13 91.6ms, gemm<1,10> 134.8ms, slot_reduce 118.5ms, indexer scores 71.8ms, dbl gemm 51.7ms); QSA indexer KT=5/KT=6 rejected (KV register pressure/occupancy: T2048 1304->1386/1300 us, T1000 622->672/784 us); QSA norm/rope shared-buf removal rejected (+0.25% only, 128.5->128.2 us); hc_up c-loop `#pragma unroll 2/4` rejected (236->246/261 us); QSA sparse PV sP a0 hoist bit-identical but neutral (~2900 us); hc_update delayed phase-B h writeback not pursued (skipping h store in hc_update_norm_batch2_vec only 377.7->374.5 us despite -64 MB write, confirming P2P-bound; extra peer red_a read would regress); MoE down QT14 MAXM64 rejected (shared 34048B forces 1 block/SM, T2048 571->740 us); MoE down QT14 MAXM16 3-block occupancy rejected (weight decode repeated per m0 tile, 567->662 us); slot_reduce single 512-thread block per token no change (bandwidth bound); hc_up b-loop unroll ~0.5% / explicit prefetch slower (237->244 us); gemm `launch_bounds(256,4)` rejected (spills 112/136 B, smem >16KB blocks 4-block occupancy); gdn_step contiguous8-per-lane mapping rejected (uncoalesced 32B stride, 1102->1596 us); gate/up tail/nt/grid rejected; SASS shows `gemm_q8_0_tc` inner loop at 4 IMMA + 4 I2F + 4 FMUL + 4 FFMA per logical MMA floor); long-prompt greedy output verified identical after QSA indexer 16-lane reduction) (prior 1.541–1.556 s / 6428–6489 tok/s; before that 1.543–1.556 s / 6428–6482 tok/s; before that 1.544–1.556 s / 6427–6478 tok/s; before that 1.565–1.579 s / 6331–6390 tok/s; before that 1.582–1.597 s / 6262–6321 tok/s; before that 1.603–1.606 s / 6228–6238 tok/s; before that 1.589–1.599 s / 6252–6292 tok/s; before that 1.641–1.648 s / 6068–6094 tok/s; before that 1.766–1.783 s / 5609–5661 tok/s; before that 1.798–1.808 s / 5531–5562 tok/s and 1.988–1.997 s / 5008–5030 tok/s; historical cool reference 1.95 s / ~5.1k tok/s).
- Correctness: `lajilao_qwen4_test` **PASS**, `lajilao_server_test` **OK (369 checks, 0 failures)**; stable first 5 tokens `11751 13 561 6511 314`, first 16 `11751 13 561 6511 314 9564 369 19241 13 561 6511 314 14898 369 21047 13` (document near-tie Q4 divergences, do not hide them).

Reference measurements from earlier optimization rounds (context 16384, cool GPUs; useful as regression targets but not identical to the resident 409600-context config):
- 2026-12-27 `llama-benchy --pp 10000 --tg 1000 --runs 2`: e2e TTFT **1815–1867 ms** (best real prefill ≈ 5,009–5,137 tok/s), decode **208.6–211.9 tok/s**.
- Fixed 10k repeated-prompt CLI prefill: **~1.95 s (5.11–5.13k tok/s)**; repeated-prompt lookup `--spec 15`: **~541.6 tok/s**.
- Strata same-host reference (different date/config): no MTP **95.01 ± 0.59 tok/s**, MTP **136.63 ± 28.23 tok/s**; e2e TTFT ~5039.7 ms / ~5433.4 ms.
- Re-measure after every optimization round; GPU temperature, background processes, tokenizer mismatch and speculative/lookup/sampling settings can cause large run-to-run differences.

## Default Startup: Qwen4

- `lajilao` 和 `lajilao-server` **默认启动都走 Qwen4**（默认 `--backend qwen4`）。
- 默认上下文 **400k**（400,000 tokens），默认使用 **FP16** KV cache 格式（不是 INT8 KV）。
- 模型路径不得硬编码，启动时通过参数或环境变量提供：
  - `--model <trunk40.gguf>` / `--ple <ple-shard.gguf>`
  - 或 `LAJILAO_QWEN4_MODEL` / `LAJILAO_QWEN4_PLE`
- Glimmer 1.5 仅在显式选择时启用：
  - CLI：`lajilao --backend glimmer ...` 或 `lajilao glimmer ...`
  - Server：`lajilao-server --backend glimmer ...`，或 models JSON 中写 `"backend": "glimmer"`
- `lajilao-qwen4` 保留为等价于 `lajilao --backend qwen4` 的独立入口。
- Qwen4 性能/基准测试的固定入口仍是 `lajilao-qwen4` 或 `lajilao`（默认均为 Qwen4）；
  `lajilao_qwen4_test` 需要先设置 `LAJILAO_QWEN4_MODEL` / `LAJILAO_QWEN4_PLE`，缺失时 SKIP。

## Hard Constraints (Violations Are Bugs)

1. **Only `sm_75`-available features are allowed.** Do not introduce instructions/APIs requiring `sm_80+`, such as:
   - `cp.async` / `cuda::memcpy_async`, TMA, `wgmma`
   - BF16 arithmetic (`__nv_bfloat16` math), TF32, FP8
   - `__reduce_add_sync` and other architecture-dependent intrinsics (check PTX/CUDA docs when unsure)
   - Allowed: FP16/INT8/INT4 Tensor Cores (`mma.sync` / WMMA), `__shfl_*`, `ld.global.nc`, `__ldg`, and other Turing-supported features.
2. **Compile architecture is fixed at `75`**: use `-DCMAKE_CUDA_ARCHITECTURES=75` in builds/CI/docs; never switch to `native` or add 80+ architectures.
3. **Hard VRAM budget**: no single-card allocation may exceed **22GB**; always reserve safety headroom for context/KV cache/workspaces; never assume more than 22GB per card.
4. **Dual-GPU environment only**: code must explicitly support both GPUs 0/1; never hard-code single-GPU assumptions. NVLink may be absent; there must be a PCIe/host-memory fallback when P2P is unavailable.
5. **No Python at runtime**: the engine and binaries under `src/` must not depend on a Python interpreter; offline scripts under `tools/` are exempt.
6. **Bounded host memory**: prefer `mmap` or chunked loading and upload for weights; never copy an entire model into host memory at once.
7. **Never commit weights, model files, or build artifacts** to the repository.

## Qwen4 Optimization Directives

**Primary target**: keep the local Qwen4-35B-A3B engine decisively faster than Strata v0.2.42 on this 2×RTX 2080 Ti 22G (`sm_75`, 280W) host.

1. **TP is the main path, and we have NVLink.** Split each layer's computation evenly across both GPUs and overlap them over P2P/NVLink. Eliminate per-layer load imbalance and spin-wait bubbles (do not split MoE by expert IDs 128/128; prefer intra-expert width/chunk splitting so both ranks always do equal work). Minimize cross-GPU synchronization points, fences, and small launch bubbles; keep allreduce fused with residual update/RMSNorm/quantization where possible.
2. **PP (layer-split) must also improve.** Add graph capture / persistent cross-GPU handoff, remove redundant per-layer kernels and per-token copies, and reuse bandwidth/fusion wins. PP remains the fallback when P2P is unavailable (`QWEN4_LAYER_SPLIT=1`), but should not regress and should get faster.
3. **Iterate in rounds.** Each completed new code version is one iteration round; run the fixed correctness test + benchmark after every round, keep before/after numbers, and do not stop early. Correctness gate: fixed prompt `760,6511,314,9338,369` must keep matching Strata's stable prefix; document any near-tie greedy divergence instead of hiding it.
4. **Hardware/benchmark discipline** follows the Qwen4 vs Strata Benchmark Procedure below: sm_75 only, 22GB/card, explicit devices, 280W power limit, stop `lajilao-server` only while benchmarking and restore it afterwards, never commit weights/build artifacts/temp files.

## Coding Conventions

- **Language standard**: C++17 (avoid C++20 unless necessary); separate compilation of CUDA and host code; keep heavy CUDA internals out of public headers.
- **Naming**: `PascalCase` for types, `snake_case` for functions/variables, trailing `_` for member variables (or follow the module's existing style); CUDA kernels use `snake_case` with an explicit suffix (e.g. `_kernel`).
- **Ownership & resources**: wrap CUDA resources (device buffers, streams, events, graphs, contexts) in RAII; no scattered raw `cudaMalloc`; go through the allocator/wrappers in `core/`.
- **Error handling**: check every CUDA call via a unified macro such as `CUDA_CHECK` / `TORCH_CHECK` style (project-local `LAJILAO_CUDA_CHECK`); never fail silently.
- **Device context**: never rely on implicit `cudaSetDevice` state. Multi-GPU functions must take an explicit `device_id` or `Device` object, and ensure every launch/allocation runs on the right device.
- **Streams & sync**: no unjustified `cudaDeviceSynchronize()`; use per-device streams and explicit event dependencies for cross-GPU transfers.
- **Readability first**: write code for clarity and easy review; avoid over-encapsulation or over-abstraction, and do not compress code just to reduce line count. Extract a helper or macro only when it removes meaningful duplication or makes intent clearer; keep kernel math and control flow straightforward to inspect.
- **Kernels**: watch coalesced access, vectorization (`float4`/`int4`), shared-memory bank conflicts, and register pressure; every new kernel needs a numerical correctness test.
- **Formatting**: follow `.clang-format` if present; otherwise 4-space indent, 100-column width. Keep diffs minimal; do not reformat unrelated code.
- **Logging**: use the unified log macros; no logging on hot paths; error messages include device id, size, and operation type.

## Architecture and Module Responsibilities

| Directory | Responsibility |
|---|---|
| `src/core/` | Device management, streams, allocator, tensor views, error checks, CUDA Graph wrapper |
| `src/kernels/` | Hand-written CUDA kernels: GEMM, attention, RMSNorm, RoPE, softmax, SiLU, quant/dequant |
| `src/model/` | GGUF/Safetensors parsing, quantization formats, model layers, weight sharding |
| `src/runtime/` | Scheduler, continuous batching, paged KV cache, sampling, tokenizer/detokenizer |
| `src/parallel/` | Tensor-parallel sharding, AllReduce, P2P/host fallback communication |
| `src/server/` | OpenAI-compatible HTTP API, SSE streaming, request parsing |
| `src/app/` | CLI/TUI applications |
| `tests/` | Unit tests, numerical comparisons, dual-GPU integration tests |
| `benchmarks/` | Latency/throughput/VRAM benchmarks |

When changing cross-module interfaces, update related headers and docs in sync; new modules must have a matching place in the README architecture section.

### Directory layout conventions

- `src/models/<model_dir>/` and `include/lajilao/models/<model_dir>/` group by model family with matching names (`src/models/<model_dir>/<model>_model.cpp`, `include/lajilao/models/<model_dir>/<model>.hpp`). Shared tokenizer stays in `src/core/tokenizer.cpp`.
- `src/kernels/<model_dir>/` mirrors `src/models/<model_dir>/` and holds model-specific CUDA kernels only (`<model>_*.cu` / `*.cuh`); model-agnostic primitives belong in `src/core/`; every new kernel needs a numerical correctness test under `tests/`.
- **Split operator files finely**: organize `src/kernels/<model_dir>/` by operator/domain into focused, reasonably small `.cu` files (e.g., attention, GEMM/GEMV, quantization, MoE, HC, GDN, QSA/indexer, PLE, sampling, MTP/DFlash); avoid catch-all mega-files. Launch declarations `.hpp` live under `include/lajilao/kernels/<model_dir>/`, while device-only helpers stay in `.cuh` next to the kernels.
- **No Markdown files inside code directories** (`src/`, `include/`, `tests/`, `web/`, etc.). Directory conventions live in this `AGENTS.md`; long-form docs belong under `docs/`.

## Build and Test

> Commands below follow the CMake targets once scaffolding lands; confirm actual target names in `CMakeLists.txt` before relying on them.

```bash
# Configure and build (must target sm_75)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j

# Unit tests
ctest --test-dir build --output-on-failure

# Qwen4 correctness test (needs model env)
LAJILAO_QWEN4_MODEL=<trunk40.gguf> LAJILAO_QWEN4_PLE=<ple-shard.gguf> \
  ./build/bin/lajilao_qwen4_test

# Server checks
./build/bin/lajilao_server_test

# Benchmark (example)
./build/bin/lajilao-bench --model <path> --gpus 0,1 --tp 2
```

Testing requirements:

- Numerical kernel tests must compare against a reference implementation (CPU/FP64 or naive CUDA) within reasonable tolerance.
- Dual-GPU tests must explicitly `GTEST_SKIP()` or skip on hosts with 1 or 0 GPUs instead of crashing.
- Changes to scheduling, KV cache, parallel communication, or quantization must add corresponding tests or benchmark verification.
- Before submitting, at minimum build and run non-GPU unit tests locally; run the dual-GPU smoke test when possible.
- After server queue/cancel/UTF-8 changes, rebuild and run `./build/bin/lajilao_server_test` (must report `OK (N checks, 0 failures)`).

## Performance Workflow

- Measure before optimizing: use `nsys` / `ncu` (or the project benchmark) to locate bottlenecks and record baselines.
- Every performance change needs before/after numbers (tokens/s throughput, first-token latency, peak per-card VRAM).
- Prioritize decode-phase hotspots: GEMM, attention, RMSNorm/RoPE, sampling, and kernel launch overhead.
- On dual GPUs, watch communication share: try fusing or reducing small-message AllReduce syncs; never let the host fallback become the hot path.
- Prefer fused dequant+GEMM for quantized compute; avoid materializing intermediate FP16 weights, which wastes VRAM and bandwidth.
- Keep temperature/power state controlled and note warmup, temperature, and clock/power throttling when reporting results.

## Qwen4 vs Strata Benchmark Procedure

Use this flow for any Qwen4/Strata performance or correctness comparison on the 2×2080 Ti host:

1. **Prepare the host**
   - Check GPU clock/power state and keep both cards at the 280W limit:
     `nvidia-smi -i 0 -pl 280`, `nvidia-smi -i 1 -pl 280`.
   - Stop the resident `lajilao-server` before benchmarking when needed (it holds ~19.5GB VRAM/card), but record its exact command/config (`ps -ef | grep lajilao-server`) so it can be restored afterwards. Do not leave the server stopped.
   - Never use `pkill -f <pattern>` when the pattern also appears in the current shell command: it kills the shell itself. Record server PIDs in `/tmp/*.pid` files and kill by PID.
2. **Build and run correctness first**
   - `cmake --build build --target lajilao lajilao-qwen4 lajilao_qwen4_test -j 6`
   - `LAJILAO_QWEN4_MODEL=<trunk40.gguf> LAJILAO_QWEN4_PLE=<ple-shard.gguf> ./build/bin/lajilao_qwen4_test`
     must print `PASS` (or explicitly `SKIP` if model/GPUs absent or env paths unset).
   - Builds must keep `-DCMAKE_CUDA_ARCHITECTURES=75`.
3. **Measure local Qwen4**
   - Fixed prompt token ids: `760,6511,314,9338,369` ("The capital of France is").
   - CLI: run 3 times with `--no-ple-preload --quiet --benchmark`, discard the first (cold) run, record prefill ms, decode tok/s, per-card peak VRAM (`nvidia-smi --query-gpu=memory.used`) and model load time.
   - Server: `llama-benchy --base-url http://127.0.0.1:7999/v1 --api-key "$LAJILAO_API_KEY" --model qwen4 --pp 10000 --tg 1000 --runs 2 --no-cache --skip-coherence --latency-mode none` (or `--tg 512` for a shorter run). Record `e2e_ttft` for prefill and `tg` t/s for decode; ignore the bogus `pp` t/s column under `--latency-mode none`.
   - Also record longer prompts (e.g. 256/1024 tokens) to expose prefill/context gaps.
   - Verify repeat-run token output is deterministic (md5 of generated token line).
4. **Measure Strata (same machine, same model)**
   - Baselines: `/tmp/strata_q4_2gpu.json` (no MTP sidecar) and `/tmp/strata_q4_2gpu_mtp.json` (`--mtp .../mtp-rt --spec 3 --spec-min-p 0.5`).
   - Start from `~/strata`:
     `PYTHONPATH=terminal nohup python3 terminal/serve/server.py --engine strata --config <json> --port <8091|8092> --host 127.0.0.1 > /tmp/<log> 2>&1 & echo $! > /tmp/<pid>`
   - Wait for `GET /health` to report `"loaded": true` (usually 30–35s), then send `/v1/completions` with `temperature=0`, `top_p=1`, discard one warmup request, record HTTP wall time and the engine log `done: N tokens ... (X tok/s)` for 64/128 tokens. Prefill is measured with `max_tokens=1` (or compare prefill time separately).
   - Measure peak VRAM while the server is loaded; stop it with `kill -TERM $(cat /tmp/<pid>)`.
5. **Compare fairly and record honestly**
   - Report engine decode throughput, end-to-end/HTTP time, prefill, load time, per-card VRAM, and feature gaps (context limit, batched prefill, MTP, server API) in the same table.
   - Note token divergences explicitly; near-tie greedy tokens can flip from accumulation order.
   - Keep results in `README.md`/`docs/`; do not commit temp configs, logs, weights or build artifacts.
6. **Restore the host**
   - Confirm no Strata/benchmark processes remain and GPUs are free (`nvidia-smi`).
   - Restart `lajilao-server` with its recorded original command/config (this host's currently observed resident launch:
     `./build/bin/lajilao-server --backend qwen4 --host :: --port 7999 --models /tmp/opencode/models-qwen4-q4kxl-lookup.json --default-model qwen4 --api-key-file /tmp/opencode/lajilao-api-key`;
     `/tmp/opencode/models-long.json` is an alternative model config), verify `/health`, and leave the 280W power limit in place. Never leave the server stopped.

## Server / Sampling / Docs Conventions (agreed)

### Request queue & cancellation
- `lajilao-server` strictly processes **one request at a time in FIFO order** (single worker, no concurrent model execution).
- Maximum outstanding requests = **256** (running + queued). Additional requests must fail immediately with HTTP **429** (`request queue full (max 256 outstanding requests)`).
- Client disconnect must cancel queued or running requests promptly:
  - queued jobs are removed so they never start and free their slot;
  - running requests stop at the next token / prefill chunk;
  - Qwen4 calls `reset()` and Glimmer calls `reset_sequence()` before finishing, so the next request works normally;
  - monitor record ends as `error`, `http_status = 499`, `"client disconnected"` — never leave a stuck `decode`/`prefill` or nonzero `queued`.
- Disconnect checks must not depend on event arrival: poll the peer socket (`peer_disconnected()`) on every wait-loop iteration (including active non-stream requests and long prefill chunk callbacks).

### UTF-8 & monitor detail
- Streaming output must split only on complete UTF-8 codepoints (`utf8_safe_prefix_len` holdback); deltas, tool fields, errors, and monitor detail strings are sanitized (`utf8_sanitize`) before JSON serialization.
- `/api/requests?id=<id>` must never return HTTP 500 because of malformed token bytes (e.g. token splitting mid Chinese/emoji codepoint).

### Sampling defaults & API
- Server per-model official sampling defaults (used when a request omits the field, and exposed via `/v1/models` + `/api/status` `sampling`; override per model in models JSON with `temperature`/`top_p`/`top_k`):
  - Qwen4 (thinking mode): **temperature 1.0, top_p 0.95, top_k 20** (`temperature 0` = greedy).
  - Cascade-3: **temperature 1.0, top_p 0.95, top_k 0** (disabled).
  - Glimmer 1.5: **temperature 1.0, top_p 0.95, top_k 64**.
  - MiniCPM-o 5.5 Thinker text: **temperature 0.6, top_p 0.95, top_k 20** (full-duplex Talker speech already uses 0.8 / 0.85 / 25).
- Explicit request values (including `temperature 0`) always take precedence over model defaults.
- OpenAI-compatible request accepts `top_k` in `[0, 1024]` (`0` disables top-k); invalid values return HTTP 400. UI exposes temperature, top-p, top-k and sends all three; values persist with conversation settings.
- Both CPU/fallback and Qwen4 GPU sampling paths must implement the same top-k + top-p semantics.

### Web UI
- Default dark theme uses a **pure black (`#000`) background** with layered dark surfaces (panel/card gradients, borders, soft shadows) and restrained colored accents (cyan/violet primary accents, green/yellow/red status, colored monitor icons/pixel art, colored logo/favicon). Light theme remains available via toggle but is not the default.
- Chat Markdown renderer supports headings, lists, blockquotes, tables, inline code, links, and fenced code blocks with a language label; preserve single line breaks for chat/poetry.
- LaTeX math is rendered client-side to native MathML (no external CDN): inline `$...$` / `\(...\)` and display `$$...$$` / `\[...\]`, supporting fractions, roots, scripts, Greek/operators, `\left/\right`, accents, and basic matrix environments. Code blocks/inline code are never math-parsed.
- Every fenced code block has a click-to-copy button; clipboard writes must include a non-secure-context fallback (`textarea` + `execCommand("copy")`) so copying works over LAN HTTP. Monitor detail copy uses the same fallback.

### README / model cards
- Qwen4 and Glimmer 1.5 model cards must stay at the same level: collapsed `<details>` cards in `README.md` and `README_EN.md`, compact and factual (we document an inference engine, not a model brochure). Keep both language versions in sync.
- README demo media lives under `docs/` (whitelisted in `.gitignore`: `docs/demo.gif` inline, `docs/demo.mp4` full-quality link); keep the GIF under GitHub's 10 MB limit and sync both README languages.

## Workflow for Agents

1. **Understand before changing**: read the relevant modules and tests; confirm constraints (especially `sm_75` and VRAM budget).
2. **Small steps**: solve one clear problem at a time; avoid unrelated refactors and formatting noise.
3. **Verify before claiming done**: actually run the build and relevant tests and cite real output; state environment limitations clearly if something cannot run.
4. **Keep docs in sync**: update `README.md` or `docs/` when interfaces, build options, or supported models/formats change.
5. **Do not invent capabilities**: mark unimplemented features as planned or TODO; never claim something is "supported" when it is not.

## Definition of Done

- [ ] Code compiles with `sm_75` as the only target architecture
- [ ] Relevant tests pass (or explicitly state what could not run due to missing GPUs)
- [ ] New CUDA code has numerical correctness verification and error checking
- [ ] No assumptions exceeding 22GB per card; multi-GPU paths have fallbacks
- [ ] No unchecked CUDA errors and no hot-path syncs/logging
- [ ] Docs, comments, and interfaces are consistent

## Common Pitfalls

- Copying `sm_80+` FlashAttention / CUTLASS configs verbatim: fails to compile or hits illegal instructions at runtime; use Turing-compatible paths or hand-written kernels.
- Using BF16 for accumulation or storage: unsupported on 2080 Ti; use FP16 storage/accumulation (FP32 accumulation where needed).
- Implicit current-device dependence: easily allocates/launches on the wrong GPU in multi-GPU setups; pass devices explicitly and test with both GPUs.
- Loading the full model into host memory at once: OOM on large models; use `mmap` or chunked streaming upload.
- Frequent `cudaDeviceSynchronize()` or graph rebuilds in the decode loop: severely hurts throughput.
- Assuming NVLink is present: probe P2P capability at runtime (`cudaDeviceCanAccessPeer`) and keep a host-staging fallback.
- Reporting `llama-benchy` `pp` t/s under `--latency-mode none`: that column uses `ttfr` (~1ms) and is meaningless; use `e2e_ttft` plus server `usage.prompt_tokens` for real prefill.
