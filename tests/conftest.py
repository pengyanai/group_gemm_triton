import pytest
import torch

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def make_offs(counts, device="cuda"):
    return torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)


def assert_close_bf16(got: torch.Tensor, ref: torch.Tensor, k: int, label: str = ""):
    """bf16 outputs of an fp32-accumulated GEMM: tolerance scales with the reduction length."""
    got = got.float()
    ref = ref.float()
    if ref.numel() == 0:
        assert got.numel() == 0, f"{label}: expected empty output"
        return
    scale = ref.abs().max().clamp_min(1e-3)
    atol = 2e-2 * scale * max(1.0, (k / 256) ** 0.5)
    err = (got - ref).abs().max()
    assert torch.isfinite(got).all(), f"{label}: non-finite values"
    assert err <= atol, f"{label}: max|err|={err.item():.4e} > atol={atol.item():.4e} (scale {scale.item():.3e})"
