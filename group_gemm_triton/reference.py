"""Plain-PyTorch references (per-expert loops). Used by tests and as the baseline in benchmarks."""

import torch
import torch.nn.functional as F


def _bounds(offs: torch.Tensor):
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    return starts, ends


def grouped_gemm_ref(a: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    out = torch.empty((a.shape[0], w.shape[1]), dtype=a.dtype, device=a.device)
    for e, (s, t) in enumerate(zip(*_bounds(offs))):
        if t > s:
            out[s:t] = a[s:t] @ w[e].t()
    return out


def swiglu_ref(h: torch.Tensor) -> torch.Tensor:
    gate, up = h.chunk(2, dim=-1)
    return F.silu(gate) * up


def moe_experts_ref(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.shape[0], w2.shape[1]), dtype=x.dtype, device=x.device)
    for e, (s, t) in enumerate(zip(*_bounds(offs))):
        if t > s:
            out[s:t] = swiglu_ref(x[s:t] @ w1[e].t()) @ w2[e].t()
    return out


def moe_forward_ref(x, topk_idx, topk_w, w1, w2) -> torch.Tensor:
    """HF Qwen3MoeExperts-style loop."""
    T, K = topk_idx.shape
    E = w1.shape[0]
    out = torch.zeros_like(x)
    for e in range(E):
        pos, tok = torch.where(topk_idx == e)
        if tok.numel() == 0:
            continue
        h = swiglu_ref(x[tok] @ w1[e].t()) @ w2[e].t()
        out.index_add_(0, tok, (h * topk_w[tok, pos, None]).to(out.dtype))
    return out
