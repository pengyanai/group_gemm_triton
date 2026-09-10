"""Expert-MLP backends at Qwen3-30B-A3B shapes: fwd and fwd+bwd ms per layer per rank.

    loop       per-expert torch.mm on one stream (baseline)
    te         transformer_engine GroupedLinear (multi-stream cuBLAS on sm89)
    ds_triton  deepspeed.ops.triton_ops.group_gemm_triton + torch SwiGLU
    ours       group_gemm_triton.moe_experts (fused SwiGLU fwd + fused SwiGLU-bwd epilogue)

EP only changes the number of local experts (128 / EP) and rows per expert (256 * EP at T=4096).

    python bench/bench_backends.py --tokens 4096 --ep 1 4 8 --backends loop te ds_triton ours
"""

import argparse
import time

import torch
import torch.nn.functional as F

H = 2048
F_MOE = 768
E_TOTAL = 128
TOPK = 8
L40S_BW = 864e9
L40S_BF16 = 268e12  # measured torch.mm 4096^3 on L40S


def make_splits(rows, n_local, jitter, gen):
    base = torch.full((n_local,), rows / n_local, dtype=torch.float64)
    noise = (torch.rand(n_local, generator=gen, dtype=torch.float64) * 2 - 1) * jitter
    counts = (base * (1 + noise)).round().long().clamp_min(0)
    counts[-1] += rows - counts.sum()
    return counts.tolist()


def swiglu(h):
    gate, up = h.chunk(2, dim=-1)
    return F.silu(gate) * up


def run_loop(x, w1, w2, splits, offs):
    # Sane per-expert loop: torch.split / unbind give one CatBackward / StackBackward each.
    # Indexing ``w1[e]`` on the parameter (what HF's Qwen3MoeExperts does) instead creates a
    # SelectBackward per expert that materialises a full [E, 2F, H] zero gradient every time:
    # measured 0.9 s per layer at E=128 on L40S, two orders of magnitude above everything else.
    outs = []
    for xe, w1e, w2e in zip(x.split(splits), w1.unbind(0), w2.unbind(0)):
        outs.append(swiglu(xe @ w1e.t()) @ w2e.t())
    return torch.cat(outs)


def make_te(w1, w2):
    from transformer_engine.pytorch import GroupedLinear

    n_local = w1.shape[0]
    fc1 = GroupedLinear(n_local, H, 2 * F_MOE, bias=False, params_dtype=w1.dtype).cuda()
    fc2 = GroupedLinear(n_local, F_MOE, H, bias=False, params_dtype=w1.dtype).cuda()
    with torch.no_grad():
        for i in range(n_local):
            getattr(fc1, f"weight{i}").copy_(w1[i])
            getattr(fc2, f"weight{i}").copy_(w2[i])

    def run(x, _w1, _w2, splits, offs):
        return fc2(swiglu(fc1(x, splits)), splits)

    return run, list(fc1.parameters()) + list(fc2.parameters())


def run_ds_triton(x, w1, w2, splits, offs):
    from deepspeed.ops.triton_ops.group_gemm_triton import group_gemm_triton

    h = group_gemm_triton(x, w1, offs, trans_b=True)
    return group_gemm_triton(swiglu(h), w2, offs, trans_b=True)


def run_ours(x, w1, w2, splits, offs):
    from group_gemm_triton import moe_experts

    return moe_experts(x, w1, w2, offs)


def timeit(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    issue = (time.perf_counter() - t0) * 1e3 / iters
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters, issue


def roofline(rows, n_local):
    w_bytes = n_local * (2 * F_MOE * H + H * F_MOE) * 2
    a_bytes = rows * (H + 2 * F_MOE + F_MOE + H) * 2
    flops = rows * 2 * (2 * F_MOE * H + H * F_MOE)
    return (w_bytes + a_bytes) / L40S_BW * 1e3, flops / L40S_BF16 * 1e3


def bench_one(run, params, x, w1, w2, splits, offs, ref, iters, warmup):
    """Forward numerics vs the loop reference, forward timing, forward+backward timing."""
    with torch.no_grad():
        out = run(x, w1, w2, splits, offs).float()
        max_diff = (out - ref).abs().max().item()
        fwd_ms, fwd_issue = timeit(lambda: run(x, w1, w2, splits, offs), iters, warmup)
    xg = x.detach().clone().requires_grad_(True)
    for p in params:
        p.requires_grad_(True)
    grad_out = torch.randn_like(x)

    def step():
        run(xg, w1, w2, splits, offs).backward(grad_out)
        xg.grad = None
        for p in params:
            p.grad = None

    fb_ms, fb_issue = timeit(step, iters, warmup)
    for p in params:
        p.requires_grad_(False)
    return fwd_ms, fwd_issue, fb_ms, fb_issue, max_diff


BACKENDS = {"loop": run_loop, "ds_triton": run_ds_triton, "ours": run_ours}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--ep", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--backends", nargs="+", default=["loop", "te", "ds_triton", "ours"])
    ap.add_argument("--jitter", type=float, default=0.3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    gen = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"device={torch.cuda.get_device_name()} cc={torch.cuda.get_device_capability()} torch={torch.__version__}")
    rows = args.tokens * TOPK
    cols = [("backend", 10), ("EP", 3), ("M/exp", 6), ("fwd ms", 8), ("issue", 7), ("fwd+bwd", 8), ("issue", 7),
            ("x loop", 7), ("max|d|", 9)]
    hdr = " ".join(f"{c:<{w}s}" if i == 0 else f"{c:>{w}s}" for i, (c, w) in enumerate(cols))
    print(hdr)
    print("-" * len(hdr))

    for ep in args.ep:
        n_local = E_TOTAL // ep
        splits = make_splits(rows, n_local, args.jitter, gen)
        offs = torch.tensor(splits, dtype=torch.int32, device=dev).cumsum(0, dtype=torch.int32)
        x = torch.randn(rows, H, device=dev, dtype=dtype) * 0.1
        w1 = torch.randn(n_local, 2 * F_MOE, H, device=dev, dtype=dtype) * 0.02
        w2 = torch.randn(n_local, H, F_MOE, device=dev, dtype=dtype) * 0.02
        b_ms, f_ms = roofline(rows, n_local)
        print(f"# EP={ep} localE={n_local} rows={rows} roofline fwd: bytes {b_ms:.2f} ms, flops {f_ms:.2f} ms")
        ref = run_loop(x, w1, w2, splits, offs).float()
        loop_fb = None

        for name in args.backends:
            try:
                if name == "te":
                    run, params = make_te(w1, w2)
                else:
                    run, params = BACKENDS[name], [w1, w2]
                fwd_ms, fwd_issue, fb_ms, fb_issue, max_diff = bench_one(
                    run, params, x, w1, w2, splits, offs, ref, args.iters, args.warmup
                )
            except Exception as exc:  # noqa: BLE001
                print(f"{name:10s} skipped: {type(exc).__name__}: {str(exc).splitlines()[0][:80]}")
                continue
            if name == "loop":
                loop_fb = fb_ms
            speed = f"{loop_fb / fb_ms:7.2f}" if loop_fb else f"{'n/a':>7s}"
            print(
                f"{name:10s} {ep:3d} {rows // n_local:6d} {fwd_ms:8.2f} {fwd_issue:7.2f} "
                f"{fb_ms:8.2f} {fb_issue:7.2f} {speed} {max_diff:9.3e}"
            )
        print()


if __name__ == "__main__":
    main()
