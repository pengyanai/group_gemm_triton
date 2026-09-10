"""Routing-side glue: sort tokens by expert, run the fused experts, merge back.

Everything stays on the device; there is no ``.tolist()`` / ``.item()`` on the token counts,
so the whole block is CUDA-graph safe and never stalls the CPU on routing results.
"""

from typing import Tuple

import torch

from . import routing
from .autograd import moe_experts


def group_offsets(counts: torch.Tensor) -> torch.Tensor:
    """Per-group row counts [E] -> cumulative int32 offsets [E] (offs[-1] == total rows)."""
    return counts.to(torch.int32).cumsum(0, dtype=torch.int32)


def sort_by_expert(topk_idx: torch.Tensor, num_experts: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Routing metadata, all on device.

    Returns (order [T*K]: sorted row r came from flat slot order[r]; inv [T*K]: flat slot s sits at
    sorted row inv[s]; offs [E] int32 cumulative rows per expert).
    """
    flat = topk_idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    # Not torch.bincount: it reads max(flat) back to the host to size its output, which is a
    # device sync every layer and breaks CUDA-graph capture. scatter_add_ is sync-free.
    counts = torch.zeros(num_experts, dtype=torch.int32, device=flat.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    return order, inv, group_offsets(counts)


def moe_permute(
    x: torch.Tensor, topk_idx: torch.Tensor, num_experts: int, fused: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replicate each token top-k times and sort the copies by expert.

    Returns (x_sorted [T*K, H], order, inv, offs). With fused=True the backward is one
    gather-sum kernel instead of index_add_.
    """
    K = topk_idx.shape[1]
    order, inv, offs = sort_by_expert(topk_idx, num_experts)
    if fused:
        x_sorted = routing.permute(x, order, inv, K)
    else:
        x_sorted = x.index_select(0, torch.div(order, K, rounding_mode="floor"))
    return x_sorted, order, inv, offs


def moe_unpermute(
    y_sorted: torch.Tensor, order: torch.Tensor, inv: torch.Tensor, topk_w: torch.Tensor, fused: bool = True
) -> torch.Tensor:
    """Inverse of moe_permute: scale each copy by its routing weight and sum the k copies."""
    if fused:
        return routing.unpermute(y_sorted, order, inv, topk_w)
    T, K = topk_w.shape
    y_flat = torch.empty_like(y_sorted).index_copy(0, order, y_sorted)
    y = y_flat.view(T, K, -1) * topk_w.to(y_flat.dtype).unsqueeze(-1)
    return y.sum(dim=1)


def moe_forward(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    fused_glue: bool = True,
) -> torch.Tensor:
    """Complete MoE expert block for one rank (no expert parallelism).

    x [T, H]; topk_idx [T, K] int; topk_w [T, K]; w1 [E, 2F, H]; w2 [E, H, F]. Returns [T, H].
    fused_glue=False keeps the plain-torch permute/merge for A/B comparisons.
    """
    E = w1.shape[0]
    x_sorted, order, inv, offs = moe_permute(x, topk_idx, E, fused=fused_glue)
    y_sorted = moe_experts(x_sorted, w1, w2, offs)
    return moe_unpermute(y_sorted, order, inv, topk_w, fused=fused_glue)
