"""Routing-side glue: sort tokens by expert, run the fused experts, merge back.

Everything stays on the device; there is no ``.tolist()`` / ``.item()`` on the token counts,
so the whole block is CUDA-graph safe and never stalls the CPU on routing results.
"""

from typing import Tuple

import torch

from .autograd import moe_experts


def group_offsets(counts: torch.Tensor) -> torch.Tensor:
    """Per-group row counts [E] -> cumulative int32 offsets [E] (offs[-1] == total rows)."""
    return counts.to(torch.int32).cumsum(0, dtype=torch.int32)


def moe_permute(
    x: torch.Tensor, topk_idx: torch.Tensor, num_experts: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replicate each token top-k times and sort the copies by expert.

    Returns (x_sorted [T*K, H], order [T*K] such that sorted row r came from flat slot order[r],
    offs [E] int32).
    """
    T, K = topk_idx.shape
    flat = topk_idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=num_experts)
    offs = group_offsets(counts)
    x_sorted = x.index_select(0, torch.div(order, K, rounding_mode="floor"))
    return x_sorted, order, offs


def moe_unpermute(
    y_sorted: torch.Tensor, order: torch.Tensor, topk_w: torch.Tensor
) -> torch.Tensor:
    """Inverse of moe_permute: scale each copy by its routing weight and sum the k copies."""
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
) -> torch.Tensor:
    """Complete MoE expert block for one rank (no expert parallelism).

    x [T, H]; topk_idx [T, K] int; topk_w [T, K]; w1 [E, 2F, H]; w2 [E, H, F]. Returns [T, H].
    """
    E = w1.shape[0]
    x_sorted, order, offs = moe_permute(x, topk_idx, E)
    y_sorted = moe_experts(x_sorted, w1, w2, offs)
    return moe_unpermute(y_sorted, order, topk_w)
