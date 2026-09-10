"""Kernel-level trace of the full MoE block (routing glue + experts) fwd+bwd at Qwen3-30B-A3B shapes.

    python bench/profile_moe.py --ep 1 --tokens 4096
Prints the CUDA-time table grouped by kernel, the share of the Triton GEMMs vs glue, and the
autotune configs the grouped kernels settled on.
"""

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

from group_gemm_triton import moe_forward
from group_gemm_triton.kernels import _gg_fwd_kernel, _gg_wgrad_kernel

H, F_MOE, E_TOTAL, TOPK = 2048, 768, 128, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--ep", type=int, default=1)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.bfloat16
    torch.manual_seed(0)
    n_local = E_TOTAL // args.ep
    T = args.tokens * args.ep  # tokens whose top-k land on this rank's experts
    x = (torch.randn(T, H, device=dev, dtype=dt) * 0.1).requires_grad_(True)
    logits = torch.randn(T, n_local, device=dev)
    topk_w, topk_idx = torch.softmax(logits, -1).topk(TOPK, dim=-1)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).to(dt).requires_grad_(True)
    w1 = (torch.randn(n_local, 2 * F_MOE, H, device=dev, dtype=dt) * 0.02).requires_grad_(True)
    w2 = (torch.randn(n_local, H, F_MOE, device=dev, dtype=dt) * 0.02).requires_grad_(True)
    dy = torch.randn(T, H, device=dev, dtype=dt)

    def step():
        y = moe_forward(x, topk_idx, topk_w, w1, w2)
        y.backward(dy)
        for p in (x, topk_w, w1, w2):
            p.grad = None

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        for _ in range(args.steps):
            step()
        torch.cuda.synchronize()

    rows = []
    total = 0.0
    for ev in prof.key_averages():
        cuda_us = getattr(ev, "self_device_time_total", None)
        if cuda_us is None:
            cuda_us = getattr(ev, "self_cuda_time_total", 0.0)
        if cuda_us <= 0:
            continue
        rows.append((cuda_us / args.steps / 1e3, ev.count // args.steps, ev.key))
        total += cuda_us / args.steps / 1e3
    rows.sort(reverse=True)
    print(f"EP={args.ep} tokens={T} rows={T * TOPK}  total CUDA ms/step: {total:.3f}")
    print(f"{'ms':>8s} {'calls':>5s} {'share':>6s}  kernel")
    gemm_ms = 0.0
    for ms, n, key in rows[:25]:
        tag = "GEMM" if "_gg_" in key else "    "
        if tag == "GEMM":
            gemm_ms += ms
        print(f"{ms:8.3f} {n:5d} {ms / total * 100:5.1f}%  {tag} {key[:100]}")
    print(f"\ngrouped GEMM kernels: {gemm_ms:.3f} ms ({gemm_ms / total * 100:.0f}%), glue: {total - gemm_ms:.3f} ms")
    print("\nautotune picks:")
    for k in (_gg_fwd_kernel, _gg_wgrad_kernel):
        for key, cfg in k.cache.items():
            print(f"  {k.fn.__name__} key={key}: {cfg}")


if __name__ == "__main__":
    main()
