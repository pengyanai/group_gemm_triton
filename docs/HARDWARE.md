# Supported hardware: the SM89 (Ada Lovelace) family

The kernels in this repo target **NVIDIA Compute Capability 8.9 (sm89, Ada Lovelace)**.
They use Triton `mma.sync` tensor cores, fp32 accumulation and bf16/fp16 I/O — nothing
is L40S-specific in the code. All measurements in [BENCHMARK.md](BENCHMARK.md) were taken
on one L40S, but the same binary should run anywhere sm89 is available, subject to the
memory and shape caveats below.

## GPUs in the SM89 family

| GPU | SMs | VRAM | Memory bandwidth | L2 | Typical segment |
|---|---|---|---|---|---|
| **L40S** | 142 | 48 GB GDDR6 ECC | 864 GB/s | 96 MB | datacenter / workstation |
| **L40** | 144 | 48 GB GDDR6 ECC | 864 GB/s | 96 MB | datacenter / workstation |
| **RTX 4090** | 128 | 24 GB GDDR6X | 1008 GB/s | 72 MB | consumer flagship |
| **RTX 4090D** | 128 | 24 GB GDDR6X | 1008 GB/s | 72 MB | consumer (China variant) |
| **RTX 4080 SUPER** | 80 | 16 GB GDDR6X | 736 GB/s | 64 MB | consumer high-end |
| **RTX 4080** | 76 | 16 GB GDDR6X | 717 GB/s | 64 MB | consumer high-end |
| **RTX 4070 Ti SUPER** | 66 | 16 GB GDDR6X | 672 GB/s | 48 MB | consumer upper-mid |
| **RTX 4070 Ti** | 60 | 12 GB GDDR6X | 504 GB/s | 48 MB | consumer high-end |
| **RTX 4070 SUPER** | 56 | 12 GB GDDR6X | 504 GB/s | 48 MB | consumer mid |
| **RTX 4070** | 58 | 12 GB GDDR6X | 504 GB/s | 44 MB | consumer mid |
| **RTX 4060 Ti 16 GB** | 34 | 16 GB GDDR6 | 288 GB/s | 32 MB | consumer mid (large VRAM) |

Cards below RTX 4060 Ti (4060 / 4060 Ti 8 GB) are technically sm89 but have little VRAM
and low bandwidth; they can run the kernels but MoE training at the benchmarked shapes is
not practical.

## What transfers from the L40S results, and what does not

The design rests on two properties that hold across the whole family:

1. **No CUTLASS/Hopper path.** On all sm89 cards, off-the-shelf "grouped GEMM" implementations
   (TransformerEngine `GroupedLinear`, `fanshiqing/grouped_gemm`, `torch._grouped_mm`) fall
   back to a cuBLAS loop or need a host sync. A single Triton kernel removes that launch
   overhead everywhere; the launch-bound regime at low rows/expert is architecture-level, not
   L40S-specific.
2. **Same instruction class.** `mma.sync` bf16 tensor cores are present on every sm89 part,
   so correctness and kernel structure are identical. fp32 accumulation and the fused
   SwiGLU epilogues are plain Triton, with no device-specific intrinsics.

What changes between cards:

- **Launch-bound advantage tracks CPU/GPU ratio.** The 2.06× win over TE at EP=1 comes from
  eliminating ~36 864 cuBLAS launches per step. On a fast consumer CPU the baseline loop is
  less launch-bound, so the ratio will differ — though the fused SwiGLU and no-host-sync
  (CUDA-graph-capturable) advantages remain.
- **L2 residency affects program order.** The group-major 1D grid keeps one expert's rows and
  weights L2-resident. Cards with a smaller L2 (e.g. 4080's 64 MB or 4070's 48 MB) may
  evict more between tiles; the order is still the right one, but the 77–82 % roofline
  fraction measured on L40S's 96 MB L2 is not guaranteed.
- **VRAM is the hard constraint.** The benchmark holds a Qwen3-30B-A3B layer's activations,
  weights and gradients on one device. The 24 GB RTX 4090 fits the kernels but not a full
  training step at the benchmarked token count; 48 GB L40S/L40 or sharding/EP is needed for
  that. 16 GB cards (4080 / 4070 Ti SUPER / 4060 Ti 16 GB) are suitable for correctness
  tests, smaller hidden sizes and inference, not the full training benchmark.
- **Absolute milliseconds scale with SM count and bandwidth.** The roofline floors in
  [BENCHMARK.md §5](BENCHMARK.md) use L40S's 864 GB/s and measured 268 TFLOPS; a 4090's
  1008 GB/s lifts the byte floor, while its 128 SMs lift the flop floor. Re-run the
  benchmark scripts on your card for exact numbers.

## Verifying your GPU

```bash
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
# -> should print (8, 9) for any card in this document
pytest tests -q     # needs a CUDA GPU; HF test skips without transformers
```

If `get_device_capability()` returns `(8, 9)`, the kernels and the benchmark scripts in this
repo work as-is. For other compute capabilities (Hopper sm90, Blackwell sm100, Ampere sm80),
these kernels are not validated — the grouped-GEMM landscape there is different (e.g.
TransformerEngine's CUTLASS path is enabled on Hopper) and the launch-bound rationale may
not apply.
