"""Single-kernel grouped GEMM + fused SwiGLU for MoE training on NVIDIA sm89.

Public API (all tensors CUDA, bf16/fp16, ``offs`` an int32 device tensor of
cumulative row counts per group with ``offs[-1] == M``):

    grouped_gemm(a, w, offs)                 out[m] = a[m] @ w[g(m)].T         (autograd)
    grouped_gemm_swiglu(a, w1, offs)         silu(gate) * up in the epilogue   (autograd)
    moe_experts(x, w1, w2, offs)             fc1 -> SwiGLU -> fc2, fused bwd    (autograd)
    moe_forward(x, topk_idx, topk_w, w1, w2) routing-sorted full MoE block     (autograd)
    group_offsets(counts)                    counts -> offs
"""

from . import layers
from .autograd import grouped_gemm, grouped_gemm_swiglu, moe_experts
from .moe import group_offsets, moe_forward, moe_permute, moe_unpermute
from .ops import grouped_gemm_fwd, grouped_gemm_swiglu_bwd, grouped_gemm_swiglu_fwd, grouped_wgrad

__version__ = "0.2.0"

__all__ = [
    "layers",
    "grouped_gemm",
    "grouped_gemm_swiglu",
    "moe_experts",
    "moe_forward",
    "moe_permute",
    "moe_unpermute",
    "group_offsets",
    "grouped_gemm_fwd",
    "grouped_gemm_swiglu_fwd",
    "grouped_gemm_swiglu_bwd",
    "grouped_wgrad",
]
