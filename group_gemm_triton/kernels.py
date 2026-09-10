"""Triton kernels.

Layout conventions (row-major, strides passed explicitly so transposed views work):

    a    [M, K]        activations, rows sorted by group; group g owns rows offs[g-1]:offs[g]
    w    [E, N, K]     per-group weights in the natural ``nn.Linear`` orientation
    out  [M, N]        out[m, n] = sum_k a[m, k] * w[g(m), n, k]

Three epilogues share the forward kernel (``EPILOGUE`` constexpr):

    0  plain          store acc
    1  swiglu fwd     w is [E, 2N, K]; two accumulators over the same A tile (gate rows n,
                      up rows N+n); store silu(gate)*up into out[M, N] and optionally the
                      raw gate/up into h[M, 2N] for the backward pass
    2  swiglu bwd     out is dh[M, 2N]; acc is d(act); read gate/up from h and write
                      dgate / dup -- fuses the SwiGLU backward into the fc2 data-gradient GEMM

The weight-gradient kernel reduces over each group's rows:

    dw[e, n, k] = sum_{m in group e} a_n[m, n] * a_k[m, k]
"""

import triton
import triton.language as tl


# --------------------------------------------------------------------------- tile -> group
@triton.jit
def _locate_tile(pid, offs_ptr, tiles_n, E: tl.constexpr, E_POW2: tl.constexpr, BLOCK_M: tl.constexpr):
    """Map a 1D program index to (group, m_start, m_size, m_tile, n_tile, total_programs).

    Programs are ordered group-major, and inside a group the N tile runs fastest. Consecutive
    CTAs therefore share the same A rows and sweep the group's weight, and all CTAs of one group
    are co-resident: its activations and its weight slab are read from HBM once and hit L2 after
    that. (A 2D grid with the M tile fastest re-streams the whole activation matrix once per N
    tile -- measured 12-16x activation traffic at Qwen3-30B-A3B shapes.)

    One vectorised prefix sum over the padded group list replaces a per-group scalar loop.
    """
    gidx = tl.arange(0, E_POW2)
    gmask = gidx < E
    ends = tl.load(offs_ptr + gidx, mask=gmask, other=0)
    starts = tl.load(offs_ptr + gidx - 1, mask=gmask & (gidx > 0), other=0)
    mtiles = tl.where(gmask, (ends - starts + BLOCK_M - 1) // BLOCK_M, 0)
    ptiles = mtiles * tiles_n
    prefix = tl.cumsum(ptiles, axis=0)  # inclusive
    total = tl.sum(ptiles, axis=0)
    g = tl.sum(tl.where(gmask & (prefix <= pid), 1, 0), axis=0)
    g = tl.minimum(g, E - 1)
    m_start = tl.where(g > 0, tl.load(offs_ptr + tl.maximum(g - 1, 0)), 0)
    m_end = tl.load(offs_ptr + g)
    before = tl.sum(tl.where(gidx < g, ptiles, 0), axis=0)
    local = pid - before
    return g, m_start, m_end - m_start, local // tiles_n, local % tiles_n, total


# --------------------------------------------------------------------------- forward / dgrad
def _fwd_configs():
    cfgs = []
    for bm, bn, bk, nw, ns in (
        (64, 64, 64, 4, 4),
        (64, 64, 128, 4, 3),
        (64, 128, 32, 4, 5),
        (64, 128, 64, 4, 4),
        (128, 64, 64, 4, 4),
        (128, 64, 128, 4, 3),
        (128, 128, 32, 8, 4),
        (128, 128, 64, 4, 3),
        (128, 128, 64, 8, 3),
        (64, 256, 32, 8, 3),
        (128, 256, 32, 8, 3),
        (256, 64, 64, 8, 3),
        (256, 128, 32, 8, 3),
    ):
        cfgs.append(
            triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw, num_stages=ns)
        )
    return cfgs


@triton.autotune(configs=_fwd_configs(), key=["N", "K", "E", "EPILOGUE"])
@triton.jit
def _gg_fwd_kernel(
    a_ptr,
    w_ptr,
    out_ptr,
    h_ptr,
    offs_ptr,
    M,
    s_am,
    s_ak,
    s_we,
    s_wn,
    s_wk,
    s_om,
    s_on,
    s_hm,
    s_hn,
    N: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    EPILOGUE: tl.constexpr,
    SAVE_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    g, m_start, m_size, m_tile, n_tile, total = _locate_tile(pid, offs_ptr, tiles_n, E, E_POW2, BLOCK_M)
    if pid >= total:
        return

    rows = m_start + m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < m_start + m_size
    cols = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    ks = tl.arange(0, BLOCK_K)

    w_base = w_ptr + g.to(tl.int64) * s_we
    a_ptrs = a_ptr + rows[:, None] * s_am + ks[None, :] * s_ak
    w_ptrs = w_base + ks[:, None] * s_wk + cols[None, :] * s_wn
    # Second operand tile for the SwiGLU "up" half (rows N..2N of w); unused otherwise.
    w2_ptrs = w_ptrs + N * s_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        if K % BLOCK_K == 0:
            a = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0)
            if N % BLOCK_N == 0:
                w = tl.load(w_ptrs)
            else:
                w = tl.load(w_ptrs, mask=col_mask[None, :], other=0.0)
        else:
            k_mask = (k0 + ks) < K
            a = tl.load(a_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
        acc += tl.dot(a, w)
        if EPILOGUE == 1:
            if K % BLOCK_K == 0 and N % BLOCK_N == 0:
                w2 = tl.load(w2_ptrs)
            elif K % BLOCK_K == 0:
                w2 = tl.load(w2_ptrs, mask=col_mask[None, :], other=0.0)
            else:
                w2 = tl.load(w2_ptrs, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
            acc2 += tl.dot(a, w2)
        a_ptrs += BLOCK_K * s_ak
        w_ptrs += BLOCK_K * s_wk
        w2_ptrs += BLOCK_K * s_wk

    o_mask = row_mask[:, None] & col_mask[None, :]
    o_ptrs = out_ptr + rows[:, None] * s_om + cols[None, :] * s_on
    o_ty = out_ptr.dtype.element_ty

    if EPILOGUE == 0:
        tl.store(o_ptrs, acc.to(o_ty), mask=o_mask)
    elif EPILOGUE == 1:
        gate = acc
        up = acc2
        act = gate * tl.sigmoid(gate) * up
        tl.store(o_ptrs, act.to(o_ty), mask=o_mask)
        if SAVE_H:
            h_ptrs = h_ptr + rows[:, None] * s_hm + cols[None, :] * s_hn
            h_ty = h_ptr.dtype.element_ty
            tl.store(h_ptrs, gate.to(h_ty), mask=o_mask)
            tl.store(h_ptrs + N * s_hn, up.to(h_ty), mask=o_mask)
    else:
        # acc = d(act). Recover gate/up saved by the forward pass and emit dgate, dup.
        h_ptrs = h_ptr + rows[:, None] * s_hm + cols[None, :] * s_hn
        gate = tl.load(h_ptrs, mask=o_mask, other=0.0).to(tl.float32)
        up = tl.load(h_ptrs + N * s_hn, mask=o_mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu = gate * sig
        d_gate = acc * up * (sig * (1.0 + gate * (1.0 - sig)))
        d_up = acc * silu
        tl.store(o_ptrs, d_gate.to(o_ty), mask=o_mask)
        tl.store(o_ptrs + N * s_on, d_up.to(o_ty), mask=o_mask)


# --------------------------------------------------------------------------- weight gradient
def _wgrad_configs():
    cfgs = []
    for bn, bk, bm, nw, ns in (
        (64, 64, 32, 4, 4),
        (64, 64, 64, 4, 4),
        (64, 128, 32, 4, 4),
        (128, 64, 32, 4, 4),
        (128, 64, 64, 4, 3),
        (128, 128, 32, 8, 4),
        (128, 128, 32, 4, 4),
        (128, 128, 64, 8, 3),
        (64, 256, 32, 8, 3),
        (256, 64, 32, 8, 3),
    ):
        cfgs.append(
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "BLOCK_M": bm}, num_warps=nw, num_stages=ns)
        )
    return cfgs


@triton.autotune(configs=_wgrad_configs(), key=["N", "K", "E"])
@triton.jit
def _gg_wgrad_kernel(
    an_ptr,
    ak_ptr,
    dw_ptr,
    offs_ptr,
    s_nm,
    s_nn,
    s_km,
    s_kk,
    s_de,
    s_dn,
    s_dk,
    N: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """dw[e, n, k] = sum over rows m of group e of an[m, n] * ak[m, k].

    Grid is (K tiles, N tiles, E) so the expert index is the slowest-varying program id: all
    (n, k) tiles of one expert run back to back and its rows stay L2-resident instead of being
    re-streamed once per tile.
    """
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_e = tl.program_id(2)

    m_start = tl.where(pid_e > 0, tl.load(offs_ptr + tl.maximum(pid_e - 1, 0)), 0)
    m_end = tl.load(offs_ptr + pid_e)

    ns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    n_mask = ns < N
    k_mask = ks < K
    ms = tl.arange(0, BLOCK_M)

    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for m0 in range(m_start, m_end, BLOCK_M):
        rows = m0 + ms
        r_mask = rows < m_end
        an_ptrs = an_ptr + rows[:, None] * s_nm + ns[None, :] * s_nn
        ak_ptrs = ak_ptr + rows[:, None] * s_km + ks[None, :] * s_kk
        if N % BLOCK_N == 0:
            an = tl.load(an_ptrs, mask=r_mask[:, None], other=0.0)
        else:
            an = tl.load(an_ptrs, mask=r_mask[:, None] & n_mask[None, :], other=0.0)
        if K % BLOCK_K == 0:
            ak = tl.load(ak_ptrs, mask=r_mask[:, None], other=0.0)
        else:
            ak = tl.load(ak_ptrs, mask=r_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(tl.trans(an), ak)

    dw_ptrs = dw_ptr + pid_e.to(tl.int64) * s_de + ns[:, None] * s_dn + ks[None, :] * s_dk
    tl.store(dw_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=n_mask[:, None] & k_mask[None, :])


# --------------------------------------------------------------------------- elementwise SwiGLU bwd
@triton.jit
def _swiglu_bwd_kernel(
    dact_ptr,
    h_ptr,
    dh_ptr,
    M,
    F,
    s_dm,
    s_hm,
    s_om,
    BLOCK_F: tl.constexpr,
):
    """Standalone SwiGLU backward: dh[:, :F] = dgate, dh[:, F:] = dup. Row-major contiguous cols."""
    row = tl.program_id(0)
    pid_f = tl.program_id(1)
    cols = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    mask = cols < F
    d = tl.load(dact_ptr + row.to(tl.int64) * s_dm + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(h_ptr + row.to(tl.int64) * s_hm + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(h_ptr + row.to(tl.int64) * s_hm + F + cols, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    d_gate = d * up * (sig * (1.0 + gate * (1.0 - sig)))
    d_up = d * gate * sig
    ty = dh_ptr.dtype.element_ty
    tl.store(dh_ptr + row.to(tl.int64) * s_om + cols, d_gate.to(ty), mask=mask)
    tl.store(dh_ptr + row.to(tl.int64) * s_om + F + cols, d_up.to(ty), mask=mask)
