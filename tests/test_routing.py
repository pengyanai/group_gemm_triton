import pytest
import torch

from group_gemm_triton.moe import moe_forward, moe_permute, moe_unpermute

from .conftest import assert_close_bf16, requires_cuda

pytestmark = requires_cuda


def _route(T, K, E, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(T, E, device="cuda", generator=g)
    w, idx = torch.softmax(logits, -1).topk(K, dim=-1)
    return idx, (w / w.sum(-1, keepdim=True)).to(torch.bfloat16)


@pytest.mark.parametrize("T,K,E,H", [(257, 8, 32, 128), (1024, 2, 8, 2048), (5, 1, 4, 96)])
def test_permute_unpermute_match_torch(T, K, E, H):
    idx, w = _route(T, K, E)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    xs_f, order_f, inv_f, offs_f = moe_permute(x, idx, E, fused=True)
    xs_t, order_t, _, offs_t = moe_permute(x, idx, E, fused=False)
    torch.testing.assert_close(xs_f, xs_t)
    torch.testing.assert_close(order_f, order_t)
    torch.testing.assert_close(offs_f, offs_t)
    assert (inv_f[order_f] == torch.arange(T * K, device="cuda")).all()

    ys = torch.randn(T * K, H, device="cuda", dtype=torch.bfloat16)
    y_f = moe_unpermute(ys, order_f, inv_f, w, fused=True)
    y_t = moe_unpermute(ys, order_f, inv_f, w, fused=False)
    assert_close_bf16(y_f, y_t, K, "unpermute fwd")


@pytest.mark.parametrize("T,K,E,H", [(300, 8, 16, 256), (64, 4, 8, 64)])
def test_glue_backward_matches_torch(T, K, E, H):
    idx, w = _route(T, K, E, seed=1)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    dy_sorted = torch.randn(T * K, H, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    grads = {}
    for fused in (True, False):
        xx = x.clone().requires_grad_(True)
        ww = w.clone().requires_grad_(True)
        xs, order, inv, offs = moe_permute(xx, idx, E, fused=fused)
        xs.backward(dy_sorted)
        torch.manual_seed(0)
        ys = torch.randn(T * K, H, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
        y = moe_unpermute(ys, order, inv, ww, fused=fused)
        y.backward(dy)
        grads[fused] = (xx.grad.clone(), ys.grad.clone(), ww.grad.clone())
    assert_close_bf16(grads[True][0], grads[False][0], K, "dx (permute bwd)")
    assert_close_bf16(grads[True][1], grads[False][1], 1, "dy_sorted")
    assert_close_bf16(grads[True][2], grads[False][2], H, "d routing weights")


def test_moe_forward_fused_vs_torch_glue():
    T, K, E, H, F = 512, 8, 32, 256, 96
    idx, w = _route(T, K, E, seed=2)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(E, 2 * F, H, device="cuda", dtype=torch.bfloat16) * H**-0.5
    w2 = torch.randn(E, H, F, device="cuda", dtype=torch.bfloat16) * F**-0.5
    dy = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    outs = {}
    for fused in (True, False):
        xx, ww = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        y = moe_forward(xx, idx, ww, w1, w2, fused_glue=fused)
        y.backward(dy)
        outs[fused] = (y.detach(), xx.grad, ww.grad)
    assert_close_bf16(outs[True][0], outs[False][0], F, "y")
    assert_close_bf16(outs[True][1], outs[False][1], F, "dx")
    assert_close_bf16(outs[True][2], outs[False][2], H, "dw_route")
