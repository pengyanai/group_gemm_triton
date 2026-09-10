"""Fused routing glue: the permute / un-permute around the expert GEMMs without intermediates.

The torch composition (index_copy -> view -> mul -> sum, and index_add_ for the permute backward)
walks the [T*K, H] activation 3-4 times per direction and was ~23 % of the MoE block on L40S.
Two kernels replace it:

    gather_sum      out[t] = sum_k w[t, k] * src[idx[t, k]]          (unpermute fwd, permute bwd with w=1)
    scale_gather    dst[r] = w_flat[slot] * src[slot // K],  dw_flat[slot] = <src[slot // K], aux[r]>
                    with slot = order[r]                          (unpermute bwd: dy_sorted and d(weights))

Each reads every activation row exactly once and accumulates in fp32.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_sum_kernel(
    src_ptr,
    idx_ptr,
    w_ptr,
    out_ptr,
    H,
    s_src,
    s_out,
    K: tl.constexpr,
    HAS_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    cols = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in range(K):
        slot = t * K + k
        row = tl.load(idx_ptr + slot)
        v = tl.load(src_ptr + row.to(tl.int64) * s_src + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_W:
            v = v * tl.load(w_ptr + slot).to(tl.float32)
        acc += v
    tl.store(out_ptr + t.to(tl.int64) * s_out + cols, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _scale_gather_kernel(
    src_ptr,
    aux_ptr,
    order_ptr,
    w_ptr,
    dst_ptr,
    dw_ptr,
    H,
    s_src,
    s_aux,
    s_dst,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """dst[r] = w[slot] * src[slot // K];  dw[slot] = sum_h src[slot // K, h] * aux[r, h]."""
    r = tl.program_id(0)
    slot = tl.load(order_ptr + r)
    t = slot // K
    w = tl.load(w_ptr + slot).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        mask = cols < H
        s = tl.load(src_ptr + t.to(tl.int64) * s_src + cols, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(aux_ptr + r.to(tl.int64) * s_aux + cols, mask=mask, other=0.0).to(tl.float32)
        dot += s * a
        tl.store(dst_ptr + r.to(tl.int64) * s_dst + cols, (s * w).to(dst_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_ptr + slot, tl.sum(dot, axis=0).to(dw_ptr.dtype.element_ty))


def _block_h(H: int) -> int:
    return min(2048, triton.next_power_of_2(H))


def gather_sum(src: torch.Tensor, idx: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
    """out[t] = sum_k w[t, k] * src[idx[t, k]];  src [R, H], idx [T, K] (int), w [T, K] or None."""
    T, K = idx.shape
    H = src.shape[1]
    out = torch.empty((T, H), dtype=src.dtype, device=src.device)
    if T == 0:
        return out
    idx = idx.contiguous()
    w_arg = w.contiguous() if w is not None else idx
    block_h = _block_h(H)
    _gather_sum_kernel[(T, triton.cdiv(H, block_h))](
        src, idx, w_arg, out, H, src.stride(0), out.stride(0), K=K, HAS_W=w is not None, BLOCK_H=block_h
    )
    return out


def scale_gather(
    src: torch.Tensor, aux: torch.Tensor, order: torch.Tensor, w: torch.Tensor, K: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (dst [R, H], dw [T, K]) -- see module docstring."""
    R = order.shape[0]
    H = src.shape[1]
    dst = torch.empty((R, H), dtype=src.dtype, device=src.device)
    dw_flat = torch.empty((R,), dtype=w.dtype, device=src.device)
    if R == 0:
        return dst, dw_flat.view(w.shape)
    order = order.contiguous()
    w_flat = w.reshape(-1).contiguous()
    aux = aux.contiguous()
    block_h = min(1024, triton.next_power_of_2(H))
    _scale_gather_kernel[(R,)](
        src, aux, order, w_flat, dst, dw_flat, H, src.stride(0), aux.stride(0), dst.stride(0), K=K, BLOCK_H=block_h
    )
    return dst, dw_flat.view(w.shape)


class _PermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, order: torch.Tensor, inv: torch.Tensor, K: int) -> torch.Tensor:
        ctx.save_for_backward(inv)
        ctx.K = K
        return x.index_select(0, torch.div(order, K, rounding_mode="floor"))

    @staticmethod
    def backward(ctx, dx_sorted: torch.Tensor):
        (inv,) = ctx.saved_tensors
        T = inv.shape[0] // ctx.K
        return gather_sum(dx_sorted.contiguous(), inv.view(T, ctx.K), None), None, None, None


class _UnpermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_sorted: torch.Tensor, order: torch.Tensor, inv: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        T, K = w.shape
        ctx.save_for_backward(y_sorted, order, w)
        return gather_sum(y_sorted, inv.view(T, K), w)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        y_sorted, order, w = ctx.saved_tensors
        dy_sorted, dw = scale_gather(dy.contiguous(), y_sorted, order, w, w.shape[1])
        if not ctx.needs_input_grad[3]:
            dw = None
        return dy_sorted, None, None, dw


def permute(x: torch.Tensor, order: torch.Tensor, inv: torch.Tensor, K: int) -> torch.Tensor:
    return _PermuteFn.apply(x, order, inv, K)


def unpermute(y_sorted: torch.Tensor, order: torch.Tensor, inv: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return _UnpermuteFn.apply(y_sorted, order, inv, w)
