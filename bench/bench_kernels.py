"""Per-kernel timing of the six expert GEMMs at Qwen3-30B-A3B shapes, against their L40S roofline.

    python bench/bench_kernels.py --tokens 4096 --ep 1 4 8
"""

import argparse

import torch

from group_gemm_triton.ops import grouped_gemm_fwd, grouped_gemm_swiglu_bwd, grouped_gemm_swiglu_fwd, grouped_wgrad

H, F_MOE, E_TOTAL, TOPK = 2048, 768, 128, 8
L40S_BW, L40S_BF16 = 864e9, 268e12


def timeit(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def run_ep(ep, tokens):
    dev, dt = torch.device("cuda"), torch.bfloat16
    rows = tokens * TOPK
    n_local = E_TOTAL // ep
    counts = torch.full((n_local,), rows // n_local, dtype=torch.int32)
    offs = counts.cumsum(0, dtype=torch.int32).to(dev)
    x = torch.randn(rows, H, device=dev, dtype=dt) * 0.1
    w1 = torch.randn(n_local, 2 * F_MOE, H, device=dev, dtype=dt) * 0.02
    w2 = torch.randn(n_local, H, F_MOE, device=dev, dtype=dt) * 0.02
    dy = torch.randn(rows, H, device=dev, dtype=dt)
    act, h = grouped_gemm_swiglu_fwd(x, w1, offs)
    dh = grouped_gemm_swiglu_bwd(dy, w2, offs, h)
    wb1, wb2 = n_local * 2 * F_MOE * H * 2, n_local * H * F_MOE * 2
    fl1, fl2 = rows * 2 * 2 * F_MOE * H, rows * 2 * H * F_MOE
    act_bytes = rows * 2
    w1t = w1.transpose(1, 2)
    cases = [
        ("fc1 fwd+swiglu ->act,h", lambda: grouped_gemm_swiglu_fwd(x, w1, offs), wb1 + act_bytes * (H + 3 * F_MOE),
         fl1),
        ("fc2 fwd ->y", lambda: grouped_gemm_fwd(act, w2, offs), wb2 + act_bytes * (F_MOE + H), fl2),
        ("fc2 dgrad+swiglu_bwd ->dh", lambda: grouped_gemm_swiglu_bwd(dy, w2, offs, h),
         wb2 + act_bytes * (H + 4 * F_MOE), fl2),
        ("fc2 wgrad ->dw2", lambda: grouped_wgrad(dy, act, offs, n_local), wb2 + act_bytes * (H + F_MOE), fl2),
        ("fc1 dgrad ->dx", lambda: grouped_gemm_fwd(dh, w1t, offs), wb1 + act_bytes * (2 * F_MOE + H),
         fl1),
        ("fc1 wgrad ->dw1", lambda: grouped_wgrad(dh, x, offs, n_local), wb1 + act_bytes * (2 * F_MOE + H),
         fl1),
    ]
    total = 0.0
    for name, fn, nbytes, nflop in cases:
        ms = timeit(fn)
        total += ms
        bf, ff = nbytes / L40S_BW * 1e3, nflop / L40S_BF16 * 1e3
        print(f"{name:26s} {ep:3d} {ms:7.3f} {bf:11.3f} {ff:10.3f} {max(bf, ff) / ms * 100:5.0f}%")
    print(f"{'total fwd+bwd':26s} {ep:3d} {total:7.3f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--ep", type=int, nargs="+", default=[1, 4, 8])
    args = ap.parse_args()
    print(f"{'kernel':26s} {'EP':>3s} {'ms':>7s} {'bytes-floor':>11s} {'flop-floor':>10s} {'%roof':>6s}")
    for ep in args.ep:
        run_ep(ep, args.tokens)


if __name__ == "__main__":
    main()
