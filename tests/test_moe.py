import pytest
import torch

from group_gemm_triton import (
    grouped_gemm_swiglu,
    grouped_gemm_swiglu_bwd,
    grouped_gemm_swiglu_fwd,
    moe_experts,
    moe_forward,
)
from group_gemm_triton.ops import swiglu_bwd
from group_gemm_triton.reference import moe_experts_ref, moe_forward_ref, swiglu_ref

from .conftest import assert_close_bf16, make_offs, requires_cuda

pytestmark = requires_cuda


def _experts(E, H, F, dtype=torch.bfloat16):
    w1 = torch.randn(E, 2 * F, H, device="cuda", dtype=dtype) * (H**-0.5)
    w2 = torch.randn(E, H, F, device="cuda", dtype=dtype) * (F**-0.5)
    return w1, w2


@pytest.mark.parametrize("counts,H,F", [([12, 0, 300, 77], 128, 64), ([256] * 16, 2048, 768), ([1, 2, 3], 64, 32)])
def test_swiglu_fwd(counts, H, F):
    torch.manual_seed(0)
    M = sum(counts)
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
    w1, _ = _experts(len(counts), H, F)
    offs = make_offs(counts)
    act, h = grouped_gemm_swiglu_fwd(x, w1, offs, save_h=True)
    s = 0
    for e, c in enumerate(counts):
        h_ref = x[s : s + c].float() @ w1[e].float().t()
        assert_close_bf16(h[s : s + c], h_ref, H, f"h e={e}")
        assert_close_bf16(act[s : s + c], swiglu_ref(h_ref), H, f"act e={e}")
        s += c
    act2, h2 = grouped_gemm_swiglu_fwd(x, w1, offs, save_h=False)
    assert h2 is None
    torch.testing.assert_close(act2, act)


def test_swiglu_bwd_kernels_agree():
    """Fused fc2-dgrad+SwiGLU-bwd epilogue vs. plain grouped dgrad followed by the standalone kernel."""
    torch.manual_seed(1)
    counts = [64, 0, 129, 8]
    M, H, F = sum(counts), 256, 96
    w1, w2 = _experts(len(counts), H, F)
    offs = make_offs(counts)
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
    _, h = grouped_gemm_swiglu_fwd(x, w1, offs)
    dy = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)

    dh_fused = grouped_gemm_swiglu_bwd(dy, w2, offs, h)
    from group_gemm_triton import grouped_gemm_fwd

    dact = grouped_gemm_fwd(dy, w2.transpose(1, 2), offs)
    dh_two_step = swiglu_bwd(dact, h)
    # fp32 reference
    hf = h.float()
    gate, up = hf.chunk(2, dim=-1)
    sig = torch.sigmoid(gate)
    dact_ref = torch.empty(M, F, device="cuda")
    s = 0
    for e, c in enumerate(counts):
        dact_ref[s : s + c] = dy[s : s + c].float() @ w2[e].float()
        s += c
    dh_ref = torch.cat([dact_ref * up * sig * (1 + gate * (1 - sig)), dact_ref * gate * sig], dim=-1)
    assert_close_bf16(dh_fused, dh_ref, H, "fused")
    assert_close_bf16(dh_two_step, dh_ref, H, "two-step")


@pytest.mark.parametrize("counts,H,F", [([30, 0, 250, 77], 128, 64), ([200] * 8, 512, 192)])
def test_moe_experts_autograd(counts, H, F):
    torch.manual_seed(2)
    M = sum(counts)
    w1, w2 = _experts(len(counts), H, F)
    offs = make_offs(counts)
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)

    xs = [x.clone().requires_grad_(True) for _ in range(2)]
    w1s = [w1.clone().requires_grad_(True) for _ in range(2)]
    w2s = [w2.clone().requires_grad_(True) for _ in range(2)]
    y = moe_experts(xs[0], w1s[0], w2s[0], offs)
    y_ref = moe_experts_ref(xs[1], w1s[1], w2s[1], offs)
    assert_close_bf16(y, y_ref, F, "y")
    y.backward(dy)
    y_ref.backward(dy)
    assert_close_bf16(xs[0].grad, xs[1].grad, 2 * F, "dx")
    assert_close_bf16(w1s[0].grad, w1s[1].grad, max(counts), "dw1")
    assert_close_bf16(w2s[0].grad, w2s[1].grad, max(counts), "dw2")


def test_fused_fc1_alone_autograd():
    torch.manual_seed(4)
    counts = [50, 0, 70]
    M, H, F = sum(counts), 128, 64
    w1, _ = _experts(len(counts), H, F)
    offs = make_offs(counts)
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, F, device="cuda", dtype=torch.bfloat16)
    x1, w1a = x.clone().requires_grad_(True), w1.clone().requires_grad_(True)
    x2, w1b = x.clone().requires_grad_(True), w1.clone().requires_grad_(True)
    grouped_gemm_swiglu(x1, w1a, offs).backward(g)
    out_ref = torch.empty(M, F, device="cuda", dtype=torch.bfloat16)
    s = 0
    for e, c in enumerate(counts):
        out_ref[s : s + c] = swiglu_ref(x2[s : s + c] @ w1b[e].t())
        s += c
    out_ref.backward(g)
    assert_close_bf16(x1.grad, x2.grad, 2 * F, "dx")
    assert_close_bf16(w1a.grad, w1b.grad, max(counts), "dw1")


def test_moe_forward_routing_roundtrip():
    """Full block vs the HF-style loop, including routing weights and top-k merge."""
    torch.manual_seed(5)
    T, K, E, H, F = 512, 8, 32, 256, 96
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn(T, E, device="cuda")
    topk_w, topk_idx = torch.softmax(logits, -1).topk(K, dim=-1)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).to(torch.bfloat16)
    w1, w2 = _experts(E, H, F)
    w1.requires_grad_(True)
    w2.requires_grad_(True)

    y = moe_forward(x, topk_idx, topk_w, w1, w2)
    y_ref = moe_forward_ref(x, topk_idx, topk_w, w1, w2)
    assert_close_bf16(y, y_ref, F, "y")
    dy = torch.randn_like(y)
    gx, gw1, gw2 = torch.autograd.grad(y, (x, w1, w2), dy)
    rx, rw1, rw2 = torch.autograd.grad(y_ref, (x, w1, w2), dy)
    assert_close_bf16(gx, rx, 2 * F, "dx")
    assert_close_bf16(gw1, rw1, T * K // E * 3, "dw1")
    assert_close_bf16(gw2, rw2, T * K // E * 3, "dw2")


def test_zero_rows():
    w1, w2 = _experts(4, 64, 32)
    x = torch.empty(0, 64, device="cuda", dtype=torch.bfloat16)
    offs = make_offs([0, 0, 0, 0])
    y = moe_experts(x, w1, w2, offs)
    assert y.shape == (0, 64)
