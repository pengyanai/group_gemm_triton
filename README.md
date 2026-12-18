# group_gemm_triton

Single-kernel grouped GEMM with a fused SwiGLU for MoE **training** on NVIDIA **sm89** (Ada
Lovelace). Pure Triton, no compilation step, no host synchronisation on routing results.
Built for Qwen3-30B-A3B-like models (128 experts, top-8, hidden 2048, expert FFN 768).

**Hardware:** works across the sm89 family — L40S / L40 datacenter cards and consumer GPUs
including RTX 4090 / 4090D, 4080 SUPER / 4080, 4070 Ti SUPER / 4070 Ti and 4070 SUPER / 4070.
Measurements below are on one L40S; see [docs/HARDWARE.md](docs/HARDWARE.md) for GPU specs,
what transfers, and the VRAM/L2 caveats.

## Why this exists

On sm89 every off-the-shelf "grouped GEMM" degrades to a multi-stream cuBLAS loop:
TransformerEngine's `GroupedLinear` (its CUTLASS path is Hopper-only, its cuBLASLt grouped path
needs cc ≥ 9.0), `fanshiqing/grouped_gemm` (its CUTLASS kernel is compiled out unless built for
exactly sm80) and `torch._grouped_mm` (errors on 2.8, per-group loop with a D2H sync on newer
builds). At Qwen3-30B-A3B shapes with 4096 tokens per rank that is 36 864 cuBLAS launches per
step whose individual GPU time is the size of one launch, so the loop is launch-bound. A single
kernel per GEMM removes the launches; fusing SwiGLU removes a `[M, 2F]` round trip in forward
and another in backward.

## Install

```bash
pip install git+https://github.com/pengyanai/group_gemm_triton   # or: pip install -e .
```

Requires `torch >= 2.4` with its bundled `triton` (>= 3.0). bf16 / fp16 only.

## API

Rows of the activation must be sorted by expert; `offs` is an int32 **device** tensor of
cumulative row counts (`offs[-1] == M`). Weights keep the HF `Qwen3MoeExperts` layouts:
`w1 = gate_up_proj [E, 2F, H]` (gate rows first) and `w2 = down_proj [E, H, F]`.

```python
from group_gemm_triton import moe_experts, moe_forward, grouped_gemm, grouped_gemm_swiglu

y = moe_experts(x_sorted, w1, w2, offs)            # fc1 + SwiGLU + fc2, 2 launches fwd / 4 bwd
y = moe_forward(x, topk_idx, topk_w, w1, w2)       # + argsort permute / weighted merge, no EP
out = grouped_gemm(a, w, offs)                      # out[m] = a[m] @ w[g(m)].T, w [E, N, K]
act = grouped_gemm_swiglu(a, w1, offs)              # silu(gate) * up in the GEMM epilogue
```

Drop-in for HuggingFace Qwen3-MoE (transformers ≥ 5, fused expert parameters):

```python
from group_gemm_triton.integrations import patch_qwen3_moe
patch_qwen3_moe(model)   # replaces Qwen3MoeExperts.forward on every layer
```

## Kernels

| kernel | grid | what |
|---|---|---|
| `_gg_fwd_kernel` EPILOGUE=0 | 1D, (⌈M/BM⌉+E)·N/BN | grouped `a @ w[g].T`; also dgrad via a transposed weight view |
| `_gg_fwd_kernel` EPILOGUE=1 | 1D, (⌈M/BM⌉+E)·F/BN | two accumulators (gate rows, up rows) over one A tile → `silu(g)*u`, optionally stores raw `h` |
| `_gg_fwd_kernel` EPILOGUE=2 | 1D, (⌈M/BM⌉+E)·F/BN | fc2 dgrad with SwiGLU backward in the epilogue → `dh = (dgate | dup)` |
| `_gg_wgrad_kernel` | (K/BK, N/BN, E) | `dw[e] = aₙ[rows e]ᵀ · aₖ[rows e]`, reduction over the group's rows, expert slowest |
| `_gather_sum_kernel` | (T, H/BH) | `out[t] = Σₖ w[t,k]·src[idx[t,k]]` — merge fwd / permute bwd |
| `_scale_gather_kernel` | (T·K,) | `dst[r] = w·src[t]`, `dw[slot] = ⟨src[t], aux[r]⟩` — merge bwd |

Programs are ordered group-major with the N tile fastest inside a group (1D grid), so one
expert's activation rows and weight slab stay L2-resident while all of its tiles run. Tile → group
lookup is one vectorised prefix sum over the group list inside the kernel: no per-group scalar
loop, no host-side tile table. Programs past the last real tile exit early; empty experts cost
nothing. The routing glue (`routing.py`) is two more kernels: gather-sum (merge forward, permute
backward) and scale-gather (merge backward + routing-weight gradient). Nothing in the path touches
the host, so fwd+bwd of a whole MoE layer captures into one CUDA graph.

## Performance

One L40S, NGC 25.06-based PyTorch environment (torch 2.8 / triton 3.3 /
TransformerEngine 2.4 / DeepSpeed 0.19.6), Qwen3-30B-A3B shapes, 4096 tokens per rank,
**per layer fwd+bwd in ms**. EP only changes the rows per local expert. Numbers for other
sm89 GPUs will differ; see [docs/HARDWARE.md](docs/HARDWARE.md).

| EP | rows/expert | per-expert cuBLAS loop | TE `GroupedLinear` | DeepSpeed Triton | **ours** | vs TE |
|---|---|---|---|---|---|---|
| 1 | 256 | 24.15 | 15.81 | 14.70 | **7.69** | **2.06×** |
| 4 | 1024 | 9.16 | 7.31 | 9.91 | **5.84** | 1.25× |
| 8 | 2048 | 8.06 | 6.67 | 9.14 | **5.49** | 1.21× |

The six kernels run at 77–82 % of the L40S roofline at EP=1; the whole block (routing +
experts + merge) is 10.6 ms with 1.4 ms of CPU issue, or 0.01 ms when replayed as a CUDA graph.
Canonical numbers with their scope, protocol and what is not tested: **[docs/RESULTS.md](docs/RESULTS.md)**.
Full tables, per-kernel analysis, the v0.1→v0.2 history and how to reproduce: [docs/BENCHMARK.md](docs/BENCHMARK.md).
Design rationale: [docs/DESIGN.md](docs/DESIGN.md).
SM89 GPU coverage and porting notes: [docs/HARDWARE.md](docs/HARDWARE.md).

## Tests and benchmark

```bash
pytest tests -q                                   # needs a CUDA GPU; HF test skips without transformers
python bench/bench_backends.py --tokens 4096 --ep 1 4 8 --backends loop te ds_triton ours \
    full_torch_glue full_fused_glue full_fused_glue_graph
python bench/bench_kernels.py --ep 1 4 8          # each of the six expert GEMMs vs its roofline
python bench/profile_moe.py --ep 1                # torch.profiler kernel table + autotune picks
```

In containers whose system `pytest` plugins are broken, run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.

The benchmark prints per-layer fwd and fwd+bwd milliseconds, the CPU issue time (issue ≈ GPU time
means launch-bound) and the max deviation from the per-expert loop, at EP = 1 / 4 / 8 local
expert counts.

## Scope

Single-rank expert compute. Expert parallelism, token dropping and FP8 are out of scope; the
permute/merge helpers are plain PyTorch on purpose so they compose with any dispatcher.
See [docs/DESIGN.md](docs/DESIGN.md) for the design analysis and
[docs/HARDWARE.md](docs/HARDWARE.md) for GPU support beyond L40S.
