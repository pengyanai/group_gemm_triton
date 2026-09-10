"""autograd.Function wrappers.

Launch counts per MoE layer (any number of experts E):
    forward   2   fc1+SwiGLU fused, fc2
    backward  4   fc2-dgrad+SwiGLU-bwd fused, fc2-wgrad, fc1-dgrad, fc1-wgrad
A per-expert loop issues 6E GEMM launches for the same work.
"""

import torch

from .ops import grouped_gemm_fwd, grouped_gemm_swiglu_bwd, grouped_gemm_swiglu_fwd, grouped_wgrad, swiglu_bwd


class _GroupedGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        out = grouped_gemm_fwd(a, w, offs)
        ctx.save_for_backward(a, w, offs)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        a, w, offs = ctx.saved_tensors
        dout = dout.contiguous()
        da = dw = None
        if ctx.needs_input_grad[0]:
            # da[m, k] = sum_n dout[m, n] w[g, n, k]  ->  logical w' = [E, K, N]
            da = grouped_gemm_fwd(dout, w.transpose(1, 2), offs)
        if ctx.needs_input_grad[1]:
            dw = grouped_wgrad(dout, a, offs, w.shape[0])
        return da, dw, None


def grouped_gemm(a: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """out[m] = a[m] @ w[g(m)].T for rows sorted by group. w is [E, N, K]."""
    return _GroupedGemmFn.apply(a, w, offs)


class _GroupedGemmSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, w1: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        act, h = grouped_gemm_swiglu_fwd(a, w1, offs, save_h=True)
        ctx.save_for_backward(a, w1, offs, h)
        return act

    @staticmethod
    def backward(ctx, dact: torch.Tensor):
        a, w1, offs, h = ctx.saved_tensors
        dh = swiglu_bwd(dact, h)
        da = dw1 = None
        if ctx.needs_input_grad[0]:
            da = grouped_gemm_fwd(dh, w1.transpose(1, 2), offs)
        if ctx.needs_input_grad[1]:
            dw1 = grouped_wgrad(dh, a, offs, w1.shape[0])
        return da, dw1, None


def grouped_gemm_swiglu(a: torch.Tensor, w1: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """silu(a @ w1[g, :F].T) * (a @ w1[g, F:].T), computed in one kernel. w1 is [E, 2F, K]."""
    return _GroupedGemmSwiGLUFn.apply(a, w1, offs)


class _MoEExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
        act, h = grouped_gemm_swiglu_fwd(x, w1, offs, save_h=True)
        y = grouped_gemm_fwd(act, w2, offs)  # w2 [E, H, F]: out[m, hd] = sum_f act[m, f] w2[g, hd, f]
        ctx.save_for_backward(x, w1, w2, offs, h, act)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w1, w2, offs, h, act = ctx.saved_tensors
        dy = dy.contiguous()
        E = w1.shape[0]
        # d(act) = dy @ w2[g]  with the SwiGLU backward applied in the epilogue -> dh [M, 2F]
        dh = grouped_gemm_swiglu_bwd(dy, w2, offs, h)
        dw2 = grouped_wgrad(dy, act, offs, E) if ctx.needs_input_grad[2] else None
        dx = grouped_gemm_fwd(dh, w1.transpose(1, 2), offs) if ctx.needs_input_grad[0] else None
        dw1 = grouped_wgrad(dh, x, offs, E) if ctx.needs_input_grad[1] else None
        return dx, dw1, dw2, None


def moe_experts(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Full expert MLP on group-sorted rows: fc2(silu(gate) * up).

    x [M, H] sorted by expert, w1 [E, 2F, H] (gate rows first), w2 [E, H, F], offs int32 [E] device.
    """
    return _MoEExpertsFn.apply(x, w1, w2, offs)
