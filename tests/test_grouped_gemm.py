import pytest
import torch

from group_gemm_triton import grouped_gemm, grouped_gemm_fwd, grouped_wgrad
from group_gemm_triton.reference import grouped_gemm_ref

from .conftest import assert_close_bf16, make_offs, requires_cuda

pytestmark = requires_cuda

CASES = [
    # (counts, N, K) -- ragged sizes, empty groups, sizes below/above tile sizes
    ([5, 0, 130, 1, 64], 96, 64),
    ([256, 256, 256, 256], 128, 256),
    ([1000, 3, 0, 0, 17, 2048], 1536, 2048),
    ([0, 0, 0], 64, 64),
    ([33] * 128, 768, 2048),
]


@pytest.mark.parametrize("counts,N,K", CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_forward_matches_loop(counts, N, K, dtype):
    torch.manual_seed(0)
    E = len(counts)
    M = sum(counts)
    a = torch.randn(M, K, device="cuda", dtype=dtype)
    w = torch.randn(E, N, K, device="cuda", dtype=dtype) * 0.05
    offs = make_offs(counts)
    out = grouped_gemm_fwd(a, w, offs)
    assert out.shape == (M, N)
    if M:
        assert_close_bf16(out, grouped_gemm_ref(a, w, offs), K, "fwd")


def test_transposed_weight_view():
    """dgrad passes w.transpose(1, 2); the kernel must honour strides, not assume contiguity."""
    torch.manual_seed(1)
    counts = [100, 28, 0, 300]
    a = torch.randn(sum(counts), 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4, 256, 128, device="cuda", dtype=torch.bfloat16) * 0.05  # [E, K, N] storage
    offs = make_offs(counts)
    out = grouped_gemm_fwd(a, w.transpose(1, 2), offs)
    assert_close_bf16(out, grouped_gemm_ref(a, w.transpose(1, 2).contiguous(), offs), 256, "trans")


def test_wgrad_matches_loop():
    torch.manual_seed(2)
    counts = [7, 0, 513, 64]
    M = sum(counts)
    an = torch.randn(M, 96, device="cuda", dtype=torch.bfloat16)
    ak = torch.randn(M, 160, device="cuda", dtype=torch.bfloat16)
    offs = make_offs(counts)
    dw = grouped_wgrad(an, ak, offs, len(counts))
    s = 0
    for e, c in enumerate(counts):
        ref = an[s : s + c].float().t() @ ak[s : s + c].float()
        s += c
        assert_close_bf16(dw[e], ref, max(c, 1), f"wgrad e={e}")


def test_autograd_grads():
    torch.manual_seed(3)
    counts = [40, 0, 200, 9]
    M = sum(counts)
    a = torch.randn(M, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(4, 96, 128, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    offs = make_offs(counts)
    g = torch.randn(M, 96, device="cuda", dtype=torch.bfloat16)

    out = grouped_gemm(a, w, offs)
    out.backward(g)
    da, dw = a.grad.clone(), w.grad.clone()

    a.grad = None
    w.grad = None
    grouped_gemm_ref(a, w, offs).backward(g)
    assert_close_bf16(da, a.grad, 96, "da")
    assert_close_bf16(dw, w.grad, 200, "dw")
