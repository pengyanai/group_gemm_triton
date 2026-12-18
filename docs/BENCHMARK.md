# Benchmarks

> Headline numbers, their scope and the measurement protocol are kept in one place:
> [RESULTS.md](RESULTS.md). This file is the full record behind them (all backends, per-kernel
> tables, v0.1→v0.2 history).

All numbers are per MoE layer, per rank, in milliseconds, on **one NVIDIA L40S (sm89, 142 SMs,
864 GB/s, 48 GB)**, at **Qwen3-30B-A3B expert shapes**: hidden 2048, expert FFN 768, 128 experts,
top-8, **4096 tokens per rank = 32 768 token-expert rows**. "EP" only changes how many experts
live on this rank (128/EP) and therefore the rows per expert (256·EP); total rows are invariant.
Routing is random with ±30 % expert-load jitter. Timing is CUDA-event wall time over 20 iterations
after 5 warm-ups; "issue" is the CPU time spent enqueueing the same work.

For other sm89 GPUs (RTX 4090/4080/4070 family, L40) see [HARDWARE.md](HARDWARE.md) — the kernel
path is the same but absolute timings scale with SM count and bandwidth.

Raw logs and the job spec used are under `bench/data/`.

## 1. Environments

| name | where | stack | used for |
|---|---|---|---|
| **prod** | NGC 25.06-based container | torch 2.8.0a0+nv25.06, triton 3.3.0, TransformerEngine 2.4.0, DeepSpeed 0.19.6, transformers | the tables below unless marked; the only box where TE imports |
| dev | vtraining dev container, `pip --target` stack | torch 2.8.0+cu126, triton 3.4.0, DeepSpeed 0.19.6 | per-kernel roofline table and the v0.1→v0.2 history |

Both boxes give the same numbers for our kernels within 2 %.

## 2. Backends

| backend | what it is | sm89 reality |
|---|---|---|
| `loop` | per-expert `torch.mm` with `split`/`unbind`, single stream | the sane baseline; launch-bound at EP=1 |
| `te` | TransformerEngine 2.4 `GroupedLinear` ×2 + torch SwiGLU | 4-stream cuBLAS loop (`multi_stream_cublas_gemm`); `m_splits.tolist()` host sync |
| `ds_triton` | DeepSpeed 0.19.6 `group_gemm_triton` ×2 + torch SwiGLU | single-kernel Triton grouped GEMM, no fusion |
| `ours` | `group_gemm_triton.moe_experts` | fused fc1+SwiGLU, fused fc2-dgrad+SwiGLU-bwd, group-major program order |
| `full_*` | whole block: argsort routing + permute + experts + weighted top-k merge | `torch_glue` = plain torch permute/merge; `fused_glue` = gather-sum / scale-gather kernels; `_graph` = fwd+bwd captured into one CUDA graph |

## 3. Expert MLP, fwd+bwd (prod image)

| EP | rows/expert | loop | TE GroupedLinear | DeepSpeed Triton | **ours** | ours vs TE | ours vs loop |
|---|---|---|---|---|---|---|---|
| 1 | 256 | 24.15 | 15.81 | 14.70 | **7.69** | **2.06×** | 3.14× |
| 4 | 1024 | 9.16 | 7.31 | 9.91 | **5.84** | **1.25×** | 1.57× |
| 8 | 2048 | 8.06 | 6.67 | 9.14 | **5.49** | **1.21×** | 1.47× |

Forward only:

| EP | loop | TE | DeepSpeed Triton | **ours** | ours vs TE |
|---|---|---|---|---|---|
| 1 | 6.40 | 4.10 | 5.21 | **2.46** | 1.67× |
| 4 | 2.78 | 2.17 | 3.45 | **1.80** | 1.21× |
| 8 | 2.55 | 1.98 | 3.15 | **1.71** | 1.16× |

CPU issue time, fwd+bwd, EP=1: loop 24.00, **TE 15.80**, DeepSpeed 0.87, ours 0.66 ms. TE's issue time
equals its GPU time: the 4-stream cuBLAS loop is launch-bound (36 864 cuBLAS calls per step at
E=128), which is the failure mode the roofline analysis predicted for sm89. At EP≥4 TE stops being
launch-bound and our remaining edge is single-kernel efficiency plus the two SwiGLU fusions.

## 4. Whole MoE block, fwd+bwd (prod image)

| EP | torch glue | **fused glue** | fused glue, CUDA-graph replay | CPU issue (eager → graphed) |
|---|---|---|---|---|
| 1 | 12.38 | **10.58** | 10.54 | 1.4 → 0.01 ms |
| 4 | 10.08 | **8.36** | 8.25 | 1.3 → 0.01 ms |
| 8 | 9.87 | **8.06** | 8.00 | 1.3 → 0.01 ms |

Glue kernels at EP=1: gather-sum ×2 0.46, scale-gather 0.36, index_select 0.32, argsort 0.11 ms.
Of the 10.5 ms, 7.5 is the six GEMMs, 1.2 the glue, the rest is the harness's `cat` and
inter-kernel gaps. The block has no host sync anywhere (routing counts via `scatter_add_`, not
`bincount`), which is what makes the graph capture possible.

## 5. Per kernel vs roofline, EP=1 (dev box)

Floors use 864 GB/s and the *measured* dense-GEMM rate of 268 TFLOPS (`torch.mm` 4096³ on L40S),
so "100 %" means "as fast as cuBLAS on a large dense GEMM", not the 362 TFLOPS datasheet peak.

| kernel | v0.1 | **v0.2** | floor (max of bytes, flops) |
|---|---|---|---|
| fc1 fwd + SwiGLU epilogue | 2.91 (43 %) | **1.55 (81 %)** | 1.26 |
| fc2 fwd | 0.96 (71 %) | **0.87 (78 %)** | 0.68 |
| fc2 dgrad + SwiGLU-bwd epilogue | 1.65 (52 %) | **1.06 (81 %)** | 0.85 |
| fc2 wgrad | 1.62 (42 %) | **0.88 (77 %)** | 0.68 |
| fc1 dgrad | 2.81 (43 %) | **1.47 (82 %)** | 1.20 |
| fc1 wgrad | 3.28 (37 %) | **1.57 (77 %)** | 1.20 |
| **total** | 13.24 | **7.39** | 5.87 |

At EP=4 and EP=8 the same six kernels sit at 64–76 % (compute-bound regime, total 5.08 / 5.04 ms).

## 6. What moved the numbers (v0.1 → v0.2, same tiles)

| change | evidence | effect |
|---|---|---|
| 1D group-major program order, N tile fastest inside a group (was 2D, M tile fastest) | byte model predicted 2.9 / 2.8 ms for fc1 fwd / dgrad from the `[M,K]` activation being re-streamed 12× / 16×; trace measured 2.91 / 2.81 | GEMMs 13.24 → 7.39 ms |
| wgrad grid `(K, N, E)` so the expert is the slowest dimension | same re-streaming of the expert's rows per (n,k) tile | fc1 wgrad 3.28 → 1.57 |
| routing glue as two kernels (gather-sum, scale-gather) | glue was 3.9 ms: `index_copy → view → mul → sum` + `index_add_` | glue 1.2 ms |
| `torch.bincount` → `scatter_add_` | bincount reads `max()` back to the host; block issue time equalled GPU time | block capturable into a CUDA graph |

## 7. Two baselines to avoid

- **Indexing the parameter per expert** (`w1[e]`, which is what HF `Qwen3MoeExperts` does): each
  `SelectBackward` materialises a full `[E, 2F, H]` zero gradient. 0.9 s per layer at E=128 versus
  23 ms with `unbind`. `patch_qwen3_moe` removes it.
- **Slicing the activation per expert** (`x[s:e]`): `SliceBackward` does the same to the activation.
  Use `torch.split`.

## 8. Reproduce

```bash
pytest tests -q                                                    # 29 tests, ~7 min (autotune)
python bench/bench_backends.py --tokens 4096 --ep 1 4 8 \
    --backends loop te ds_triton ours full_torch_glue full_fused_glue full_fused_glue_graph
python bench/bench_kernels.py --ep 1 4 8                           # §5
python bench/profile_moe.py --ep 1                                 # torch.profiler table + autotune picks
```

In NGC containers whose system pytest plugins are broken, prefix `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
A sanitised reference job spec for the prod run (1 × L40S, 20 CPU, 240 GiB) is at
`bench/data/l40s_ngc2506_2026-09-10/job_gg_1gpu.yaml`.
