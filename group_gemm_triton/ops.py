"""Host-side launchers. No autograd here; see autograd.py."""

from typing import Optional, Tuple

import torch
import triton

from .kernels import _gg_fwd_kernel, _gg_wgrad_kernel, _swiglu_bwd_kernel

_SUPPORTED = (torch.bfloat16, torch.float16)


def _check_offs(offs: torch.Tensor, E: int) -> torch.Tensor:
    if offs.dim() != 1 or offs.numel() != E:
        raise ValueError(f"offs must be 1D with one entry per group (E={E}), got {tuple(offs.shape)}")
    if not offs.is_cuda:
        raise ValueError("offs must live on the GPU; a CPU offs would force a host sync")
    if offs.dtype != torch.int32:
        offs = offs.to(torch.int32)
    return offs.contiguous()


def _check_pair(a: torch.Tensor, w: torch.Tensor, k_dim: int) -> None:
    if a.dim() != 2 or w.dim() != 3:
        raise ValueError(f"expected a[M,K] and w[E,N,K], got {tuple(a.shape)} and {tuple(w.shape)}")
    if a.dtype not in _SUPPORTED or w.dtype != a.dtype:
        raise ValueError(f"a and w must share dtype in {_SUPPORTED}, got {a.dtype} / {w.dtype}")
    if a.shape[1] != w.shape[k_dim]:
        raise ValueError(f"contraction mismatch: a K={a.shape[1]} vs w K={w.shape[k_dim]}")
    if a.stride(1) != 1:
        raise ValueError("a must be row-major along K (stride(1) == 1)")


_INT32_MAX = 2**31 - 1


def _check_addressable(*tensors: torch.Tensor) -> None:
    """In-tile offsets are int32 (only the per-group base is int64); keep every operand under 2^31."""
    for t in tensors:
        if t.numel() > _INT32_MAX:
            raise ValueError(f"tensor with {t.numel()} elements exceeds int32 addressing; split the batch")


def _fwd_grid(M: int, E: int, N: int):
    def grid(meta):
        # 1D, group-major. Every group rounds up to at most one extra M tile; programs past the
        # true total exit immediately.
        return ((triton.cdiv(M, meta["BLOCK_M"]) + E) * triton.cdiv(N, meta["BLOCK_N"]),)

    return grid


def grouped_gemm_fwd(a: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """out[m, :] = a[m, :] @ w[g(m)].T  with w logically [E, N, K] (transposed views accepted)."""
    _check_pair(a, w, k_dim=2)
    E, N, K = w.shape
    M = a.shape[0]
    offs = _check_offs(offs, E)
    out = torch.empty((M, N), dtype=a.dtype, device=a.device)
    if M == 0 or N == 0:
        return out
    _check_addressable(a, out)
    _gg_fwd_kernel[_fwd_grid(M, E, N)](
        a, w, out, out, offs,
        M,
        a.stride(0), a.stride(1),
        w.stride(0), w.stride(1), w.stride(2),
        out.stride(0), out.stride(1),
        0, 0,
        N=N, K=K, E=E, E_POW2=triton.next_power_of_2(E), EPILOGUE=0, SAVE_H=False,
    )
    return out


def grouped_gemm_swiglu_fwd(
    a: torch.Tensor, w1: torch.Tensor, offs: torch.Tensor, save_h: bool = True
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused fc1 + SwiGLU.

    w1 is [E, 2F, K] with gate rows first (HF Qwen3-MoE ``gate_up_proj`` layout).
    Returns (act[M, F], h[M, 2F] or None). ``h`` holds the raw gate/up pre-activations the
    backward pass needs; pass save_h=False for inference.
    """
    _check_pair(a, w1, k_dim=2)
    E, N2, K = w1.shape
    if N2 % 2:
        raise ValueError("w1 must have an even second dim (gate rows then up rows)")
    F = N2 // 2
    M = a.shape[0]
    offs = _check_offs(offs, E)
    act = torch.empty((M, F), dtype=a.dtype, device=a.device)
    h = torch.empty((M, N2), dtype=a.dtype, device=a.device) if save_h else None
    if M == 0:
        return act, h
    h_arg = h if save_h else act
    _check_addressable(a, h_arg)
    _gg_fwd_kernel[_fwd_grid(M, E, F)](
        a, w1, act, h_arg, offs,
        M,
        a.stride(0), a.stride(1),
        w1.stride(0), w1.stride(1), w1.stride(2),
        act.stride(0), act.stride(1),
        h_arg.stride(0), h_arg.stride(1),
        N=F, K=K, E=E, E_POW2=triton.next_power_of_2(E), EPILOGUE=1, SAVE_H=save_h,
    )
    return act, h


def grouped_gemm_swiglu_bwd(
    dy: torch.Tensor, w2: torch.Tensor, offs: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    """fc2 data-gradient with the SwiGLU backward fused into the epilogue.

    dy is [M, H], w2 is [E, H, F] (natural layout), h is [M, 2F] from the forward pass.
    Returns dh[M, 2F] = (dgate | dup), i.e. the gradient w.r.t. the fc1 output.
    """
    if dy.dim() != 2 or w2.dim() != 3 or h.dim() != 2:
        raise ValueError("expected dy[M,H], w2[E,H,F], h[M,2F]")
    E, H, F = w2.shape
    M = dy.shape[0]
    if dy.shape[1] != H or h.shape != (M, 2 * F):
        raise ValueError(f"shape mismatch: dy {tuple(dy.shape)} w2 {tuple(w2.shape)} h {tuple(h.shape)}")
    if dy.dtype not in _SUPPORTED or w2.dtype != dy.dtype or h.dtype != dy.dtype:
        raise ValueError("dy, w2, h must share a bf16/fp16 dtype")
    if dy.stride(1) != 1:
        dy = dy.contiguous()
    offs = _check_offs(offs, E)
    dh = torch.empty((M, 2 * F), dtype=dy.dtype, device=dy.device)
    if M == 0:
        return dh
    # Logical w for this GEMM is [E, N=F, K=H]: w[e, f, hd] = w2[e, hd, f].
    _check_addressable(dy, dh)
    _gg_fwd_kernel[_fwd_grid(M, E, F)](
        dy, w2, dh, h, offs,
        M,
        dy.stride(0), dy.stride(1),
        w2.stride(0), w2.stride(2), w2.stride(1),
        dh.stride(0), dh.stride(1),
        h.stride(0), h.stride(1),
        N=F, K=H, E=E, E_POW2=triton.next_power_of_2(E), EPILOGUE=2, SAVE_H=False,
    )
    return dh


def grouped_wgrad(an: torch.Tensor, ak: torch.Tensor, offs: torch.Tensor, E: int) -> torch.Tensor:
    """dw[e, n, k] = sum_{m in group e} an[m, n] * ak[m, k].  Returns [E, N, K] in an.dtype."""
    if an.dim() != 2 or ak.dim() != 2 or an.shape[0] != ak.shape[0]:
        raise ValueError(f"expected an[M,N], ak[M,K] with equal M, got {tuple(an.shape)} {tuple(ak.shape)}")
    if an.dtype not in _SUPPORTED or ak.dtype != an.dtype:
        raise ValueError("an and ak must share a bf16/fp16 dtype")
    if an.stride(1) != 1:
        an = an.contiguous()
    if ak.stride(1) != 1:
        ak = ak.contiguous()
    M, N = an.shape
    K = ak.shape[1]
    offs = _check_offs(offs, E)
    dw = torch.empty((E, N, K), dtype=an.dtype, device=an.device)
    if M == 0:
        return dw.zero_()

    _check_addressable(an, ak)

    def grid(meta):
        # expert index slowest so one expert's rows stay L2-resident across its (n, k) tiles
        return (triton.cdiv(K, meta["BLOCK_K"]), triton.cdiv(N, meta["BLOCK_N"]), E)

    _gg_wgrad_kernel[grid](
        an, ak, dw, offs,
        an.stride(0), an.stride(1),
        ak.stride(0), ak.stride(1),
        dw.stride(0), dw.stride(1), dw.stride(2),
        N=N, K=K, E=E,
    )
    return dw


def swiglu_bwd(dact: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Standalone SwiGLU backward (used when fc1 is fused but fc2 is not ours)."""
    M, F = dact.shape
    if h.shape != (M, 2 * F):
        raise ValueError(f"h must be [M, 2F], got {tuple(h.shape)} for dact {tuple(dact.shape)}")
    dact = dact.contiguous()
    h = h.contiguous()
    dh = torch.empty_like(h)
    if M == 0:
        return dh
    block_f = min(1024, triton.next_power_of_2(F))
    _swiglu_bwd_kernel[(M, triton.cdiv(F, block_f))](
        dact, h, dh, M, F, dact.stride(0), h.stride(0), dh.stride(0), BLOCK_F=block_f
    )
    return dh
