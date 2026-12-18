# Results

Canonical numbers for this repository. Every table carries its own scope in its caption; a
number quoted elsewhere in this repo or outside it should be taken from here.

**Table 1. Measurement protocol.**

| item | value |
|---|---|
| Device | 1 × NVIDIA L40S (sm89, 142 SMs, 864 GB/s HBM, 96 MB L2), single process |
| Model shapes | Qwen3-30B-A3B-like: hidden 2048, expert FFN 768, 128 experts, top-8, bf16 |
| Tokens / rank | 4096 → 32 768 token–expert rows; routing random, ±30 % expert-load jitter, torch seed 0 |
| EP | number of local experts = 128 / EP, so rows per expert = 256 · EP; total rows are invariant |
| What is timed | one MoE layer (expert MLP, or the whole block where marked), forward only or forward + backward, weights + activation + gradient; no optimizer step |
| Timing | CUDA events around 20 iterations after 5 warm-up iterations; value = elapsed / 20; one run per cell, no repeat-run variance |
| CPU issue | host wall time to enqueue the same 20 iterations, divided by 20 |
| Reference | `loop` baseline; max abs difference of our forward vs it is reported in `bench/data/*` (≤ 6.9e-5 ours, ≤ 1.3e-4 DeepSpeed Triton, bf16) |
| Env **prod** | NGC 25.06 container: torch 2.8.0a0+5228986c39.nv25.06, triton 3.3.0, TransformerEngine 2.4.0, DeepSpeed 0.19.6, transformers (only box where TE imports) |
| Env **dev** | vtraining dev container: torch 2.8.0+cu126, triton 3.4.0, DeepSpeed 0.19.6; our kernels agree with prod within 2 % |

**Table 2. Expert MLP, per layer, forward + backward, milliseconds (env prod, EP = 1 / 4 / 8).**
Lower is better. "vs loop" and "vs TE" are the same-run ratios.

| EP | rows/expert | per-expert cuBLAS loop | TE `GroupedLinear` | DeepSpeed Triton | **ours** | vs TE | vs loop | vs DeepSpeed |
|---|---|---|---|---|---|---|---|---|
| 1 | 256 | 24.15 | 15.81 | 14.70 | **7.69** | **2.06×** | 3.14× | 1.91× |
| 4 | 1024 | 9.16 | 7.31 | 9.91 | **5.84** | 1.25× | 1.57× | 1.70× |
| 8 | 2048 | 8.06 | 6.67 | 9.14 | **5.49** | 1.21× | 1.47× | 1.66× |

*Backends: `loop` = per-expert `torch.mm` with `split`/`unbind` on one stream; `TE` =
TransformerEngine 2.4 `GroupedLinear` ×2 + torch SwiGLU (on sm89 a 4-stream cuBLAS loop,
`m_splits.tolist()` host sync); `DeepSpeed Triton` = DeepSpeed 0.19.6 `group_gemm_triton` ×2 +
torch SwiGLU (single-kernel grouped GEMM, no activation fusion); `ours` = `moe_experts`
(single-kernel grouped GEMM, SwiGLU fused into fc1 forward and fc2-dgrad epilogues). The
EP = 1 win is launch-bound on sm89: TE's CPU issue time is 15.80 ms for 15.81 ms of GPU work
(36 864 cuBLAS launches per step at 128 experts). At EP ≥ 4 TE is no longer launch-bound and
our edge is single-kernel efficiency plus the two fusions.*

**Table 3. Expert MLP, per layer, forward only, milliseconds (env prod).**

| EP | loop | TE | DeepSpeed Triton | **ours** | vs TE |
|---|---|---|---|---|---|
| 1 | 6.40 | 4.10 | 5.21 | **2.46** | 1.67× |
| 4 | 2.78 | 2.17 | 3.45 | **1.80** | 1.21× |
| 8 | 2.55 | 1.98 | 3.15 | **1.71** | 1.16× |

**Table 4. CPU issue time, forward + backward, EP = 1, milliseconds (env prod).**
Issue ≈ GPU time means the path is CPU launch-bound.

| backend | GPU time | CPU issue |
|---|---|---|
| loop | 24.15 | 24.00 |
| TE `GroupedLinear` | 15.81 | 15.80 |
| DeepSpeed Triton | 14.70 | 0.87 |
| **ours** | **7.69** | **0.66** |

**Table 5. Whole MoE block (argsort routing + permute + experts + weighted top-k merge), per
layer, forward + backward, milliseconds (env prod).**
"fused glue" replaces the torch permute/merge with two kernels (gather-sum, scale-gather);
"graph" is the same captured as one CUDA graph and replayed.

| EP | torch glue | **fused glue** | fused glue, CUDA-graph replay | CPU issue, eager → graphed |
|---|---|---|---|---|
| 1 | 12.38 | **10.58** | 10.54 | 1.45 → 0.01 |
| 4 | 10.08 | **8.36** | 8.25 | 1.33 → 0.01 |
| 8 | 9.87 | **8.06** | 8.00 | 1.26 → 0.01 |

*At EP = 1 the 10.58 ms is 7.49 ms six GEMM kernels + 1.2 ms glue kernels + sort/harness
overhead. The block has no host sync anywhere (routing counts use `scatter_add_`, not
`bincount`), which is what makes graph capture possible.*

**Table 6. Per-kernel breakdown vs roofline, EP = 1, milliseconds (env dev, v0.2).**
Floor = max(bytes / 864 GB/s, flops / 268 TFLOPS), where 268 TFLOPS is the measured dense
`torch.mm` 4096³ rate on L40S (not the 362 TFLOPS datasheet peak). "100 %" means "as fast as
cuBLAS on a large dense GEMM".

| kernel | v0.1 | **v0.2** | floor | % of floor (v0.2) |
|---|---|---|---|---|
| fc1 forward + SwiGLU epilogue | 2.91 | **1.55** | 1.26 | 81 % |
| fc2 forward | 0.96 | **0.87** | 0.68 | 78 % |
| fc2 dgrad + SwiGLU-backward epilogue | 1.65 | **1.06** | 0.85 | 81 % |
| fc2 wgrad | 1.62 | **0.88** | 0.68 | 77 % |
| fc1 dgrad | 2.81 | **1.47** | 1.20 | 82 % |
| fc1 wgrad | 3.28 | **1.57** | 1.20 | 77 % |
| **total forward + backward** | 13.24 | **7.39** | 5.87 | |

*At EP = 4 / 8 the same six kernels reach 64–76 % of floor (compute-bound regime, total 5.08 /
5.04 ms). v0.1 → v0.2 changed no tile shapes: a 1D group-major program order (N tile fastest
inside a group) replaced a 2D grid with the M tile fastest, which had been re-streaming the
`[M, K]` activation 12–16× from a 96 MB L2; see [BENCHMARK.md](BENCHMARK.md) §6.*

*Two different quantities share the name "ours" in older tables, do not mix them: Table 6 is the
sum of six kernels timed individually with uniform expert counts (`bench_kernels.py`) — the v0.2
number in [DESIGN.md](DESIGN.md) (8.34 ms) is the same six kernels inside a full `moe_experts`
graph and is neither. Table 2 is the end-to-end `moe_experts` module fwd+bwd (`bench_backends.py`),
the number to quote. The prod six-kernel total (7.44 ms) agrees with dev's 7.39 ms within 1 %.*

**Table 7. Scope — what is NOT measured.**

| axis | tested | not tested |
|---|---|---|
| GPU | L40S only | L40, RTX 4090 / 4080 / 4070 family, any card below sm89 or above (sm90 / sm100) |
| dtype | bf16 | fp16 is supported but unbenchmarked; fp32 is not supported; fp8 out of scope |
| activation | SwiGLU (gated) | GeGLU, ReGLU, non-gated MLP |
| parallelism | single rank; EP only rescales local expert count | EP dispatch / combine (all-to-all), TP, FSDP, PP |
| workload | one MoE layer fwd / fwd+bwd | end-to-end training step, optimizer, checkpointing, token dropping |
| baselines | TE 2.4.0, DeepSpeed 0.19.6, torch 2.8.0 as listed in Table 1 | other library versions or nightly builds |
| statistics | 20 timed iterations, one run per cell | repeat-run variance, A/A baseline, confidence intervals |

## Provenance

| table | raw log |
|---|---|
| 2, 3, 4 | `bench/data/l40s_ngc2506_2026-09-10/run_tests_bench_profile.log` (section `bench_backends`) |
| 5 | same file, rows `full_torch_glue` / `full_fused_glue` / `full_fused_glue_graph` |
| 6 | `bench/data/l40s_2026-09-10/kernels_v2_grouped_order.log` (v0.1: `kernels_ep1_4_8.log`) |

Reproduce with the commands in [BENCHMARK.md](BENCHMARK.md) §8. The job spec is
`bench/data/l40s_ngc2506_2026-09-10/job_gg_1gpu.yaml`.
