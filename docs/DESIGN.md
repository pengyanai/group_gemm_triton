# 设计说明

目标：Qwen3-30B-A3B 类 MoE（E=128, top-8, H=2048, F=768）在 L40S (sm89, 142 SM, 864 GB/s,
bf16 实测 268 TFLOPS) 上的专家 MLP 训练加速。只做 bf16/fp16，不做 EP/FP8。
设计面向整个 sm89（Ada Lovelace）家族：L40/L40S 以及 RTX 4090/4080/4070 系列消费卡，
详见 [HARDWARE.md](HARDWARE.md)（硬件清单、可迁移结论与显存/L2 注意事项）。

## 1. 为什么是单核 Triton 而不是现成库

sm89 上 TE `GroupedLinear`、fanshiqing `grouped_gemm`、`torch._grouped_mm` 三条路全部落到
cuBLAS 多流循环（源码证据见 CodexSpace `Research/2026_0909_l40s_grouped_gemm_moe_practice/`）。
EP=1、T=4096 时每专家只有 256 行，fc1 单 GEMM 访存下限 9.4 µs ≈ 一次 cublasLt launch 的 CPU
时间，每步 36 864 次 launch → launch 瓶颈。gemm_l40s 仓 2026-09 的实测（CUDA graph 下）也给出同一结
论：grouped 胜 gather+dense 1.5–4.4×，**收益来源是 launch 摊销，不是省 gather 的显存往返**
（gather 只占 1–6%）。

CUTLASS 2.x `Sm80` grouped kernel 在 sm89 能跑，但要 nvcc 编译且 fanshiqing 版只覆盖 fwd；
Triton 在 sm89 用 `mma.sync`，与 cuBLAS 同指令类，且零编译。DeepSpeed 0.19.6 已自带一个
Triton grouped GEMM，本仓在其结构上重写，加了三件它没有的东西。

## 2. 三处设计差异

**(a) tile→group 定位向量化。** DeepSpeed 在 prologue 里 `for g in range(NUM_GROUPS)` 展开 128
次标量 load + `tl.where`。这里把 E 个 `offs` 一次 load 成 `[E_POW2]` 向量，`tl.cumsum` 算各组
tile 前缀，`tl.sum(prefix <= pid_m)` 得到组号。E=128 时 prologue 从 128 次串行访存变成 1 次向量
访存 + 两次 reduction。

**(b) SwiGLU 融进 fc1 epilogue（双累加器）。** gate 在 w1 的行 [0,F)、up 在 [F,2F)，同一个
program 处理输出列 n 时同时加载 w1[g, n, :] 与 w1[g, F+n, :] 两块 B tile，共享一块 A tile，
得到 `acc_gate`、`acc_up` 两个累加器，epilogue 直接算 `silu(gate)*up` 写 `act[M,F]`。
代价：累加器寄存器翻倍，autotune 会自动选更小的 tile；收益：A tile 读取减半，省掉独立 SwiGLU
kernel 对 `h[M,2F]` 的一读一写。训练需要 `h` 给 bwd，所以 fwd 仍写一次 `h`（`save_h=False`
给推理）。gemm_l40s 里"epilogue 看不到配对列"的难点来自 blockwise scale 的 128 行契约；bf16
训练没有这个约束。

**(c) SwiGLU 反向融进 fc2 dgrad epilogue。** `d(act) = dy @ w2[g]` 的输出 tile 正好是
`[rows, n∈F]`，epilogue 读 `h[rows, n]`、`h[rows, F+n]`，原地算 `dgate = dact·up·σ'`、
`dup = dact·silu(gate)`，写 `dh[M,2F]`。省掉 `dact[M,F]` 的物化与一次 elementwise kernel。

每层 MoE 的 launch 数：fwd 2、bwd 4（+2 个 meta 级小核），与 E 无关；逐专家循环是 6E。

## 3. 每专家 M 决定收益大小（T=4096/rank）

| EP | 本地 E | M/专家 | 层 fwd 字节下限 | fc1 单 GEMM (compute/bytes) | cuBLAS launch/步 | 单核 grouped 预期增益 |
|---|---|---|---|---|---|---|
| 1 | 128 | 256 | 1.88 ms | 6.0 / 9.4 µs | 36 864 | 1.5–3×（launch 瓶颈） |
| 4 | 32 | 1024 | 0.83 ms | 24 / 15.8 µs | 9 216 | 1.1–1.3× |
| 8 | 16 | 2048 | 0.66 ms | 48 / 24 µs | 4 608 | <1.2× |

ridge（@268T，含激活流量）：fc1 ≈ 480 行/专家，fc2 ≈ 700 行/专家。EP=1/2 访存受限，EP≥4 计算
受限。**EP 是第一杠杆，本仓是第二杠杆**；两者叠加时本仓的剩余价值在 SwiGLU 融合（EP=1 时
`[M,2F]` 往返 ≈ 每层 0.2 GB ≈ 0.23 ms）和无主机同步（CUDA graph 可捕获）。

## 4. 已知限制 / 待做

- Triton 在 sm89 的单 GEMM 效率低于 cuBLAS（gemm_l40s 实测 Triton autotune 在 dense GEMM 上
  输 cuBLAS 13–100%）。本仓赢在 launch 数与融合，不赢在单 tile 效率；EP≥8 时可能与 TE 多流打平。
- wgrad 核每个 program 串行归约该组全部行，无 split-M。E 很小且 M/专家很大（EP=16）时并行度
  = E × tiles，对 [8, 2048×1536] 仍有 3 千 program，够用；再小要加 split-M + atomic 或两段归约。
- autotune 首次命中 (N, K, E, EPILOGUE) 需几秒；训练里形状固定，只付一次。
- L2 group swizzle 故意没做：gemm_l40s 实测 L40S 96 MB L2 装得下单专家权重，swizzle 无收益。
- FP8：Triton 在 sm89 的 fp8 `tl.dot` 可用性未核实；需要 FP8 请走 TE 多流路径。
- 数值：fp32 累加，bf16 输出；dh 以 bf16 落盘再进 dgrad/wgrad，与 TE/DeepSpeed 口径一致。

## 5. 实测（L40S，2026-09-10，dev 容器 torch 2.8.0+cu126 / triton 3.4.0）

> 本节是 dev 容器口径的 v0.2 记录（早期版本）；对外引用的 prod 口径数字以 [RESULTS.md](RESULTS.md) 为准。

| EP | rows/专家 | loop fwd+bwd | DeepSpeed Triton | ours | ours/loop |
|---|---|---|---|---|---|
| 1 | 256 | 22.84 ms | 14.72 | **13.27** | **1.72×** |
| 4 | 1024 | 9.33 | 9.91 | **8.55** | 1.09× |
| 8 | 2048 | 8.21 | 9.08 | **7.72** | 1.06× |

与 §3 的预测一致：EP=1 launch 瓶颈（loop 的 CPU issue 6.18 ms = GPU 6.19 ms），EP≥4 收益收敛到
单 tile 效率。六个 kernel 各自在 roofline 的 37–71%（fc2 fwd 最好 71%，fc1 wgrad 最差 37%），
总 fwd+bwd 13.2 ms 对 5.9 ms 字节下限 = 45%，tile 调优还有约 1.5× 空间。
相对 DeepSpeed 的 Triton grouped GEMM 稳定快 10–15%，来源是两处 SwiGLU 融合 + 向量化定位。

附带发现：HF `Qwen3MoeExperts` 那种 `self.gate_up_proj[e]` 逐专家取参数的写法，bwd 每个专家
都经 `SelectBackward` 物化一份整张 `[E,2F,H]` 零梯度，E=128 时单层 0.9 s；换 `unbind` 是 23 ms。

## 6. v0.2：trace 驱动的三处修正（同日）

`bench/profile_moe.py` 的 torch.profiler 表 + `bench_kernels.py` 的 roofline 表一起读：

**(1) 瓶颈是激活重读，不是 tile。** v0.1 的 2D grid 以 M tile 为最快维：相邻 CTA 扫过所有专家的同一
N 列，`[M,K]` 激活（134 MB > 96 MB L2）被每个 N tile 重读一遍：fc1 12×、dgrad 16×。字节模型预测
2.9 / 2.8 ms，实测 2.91 / 2.81 ms，严丝合缝。改成 **1D group-major、组内 N tile 最快**：一个专家的
激活行与权重片同时驻留 L2，所有 tile 跑完才换下一个专家；wgrad 把专家维放到最慢的 grid 维。
GEMM 总时长 13.24 → 7.39 ms（1.79×），六核全部到 roofline 的 63–82%。tile 形状一个没改。
**教训：gemm_l40s 里"L2 swizzle 无收益"的结论只对 B 装得进 L2 的 dense GEMM 成立；grouped
GEMM 的 A 装不进 L2，程序顺序就是第一杠杆。**

**(2) glue 占 23%，全是多遍物化。** `index_copy→view→mul→sum`（merge）与 `index_add_`（permute bwd）
各走 3–4 遍 `[T·K,H]`。换成两个 kernel：gather-sum（merge fwd / permute bwd）、scale-gather（merge
bwd，同时产出路由权重梯度）。glue 3.9 → 1.1 ms。

**(3) `torch.bincount` 是隐藏的 device sync。** 它 `max()` 回读主机定输出长度，使整块 CPU issue ≈ GPU
时间且无法 graph capture。换 `scatter_add_` 后 issue 1.1 ms，整层 fwd+bwd 可捕获进一张 CUDA graph
回放（issue 0.01 ms）。

**结果（EP=1，每层 fwd+bwd）**：专家段 13.27 → **8.34 ms**（vs loop 2.63×）；整块 torch glue 12.10 →
fused glue **10.39**，graph 回放 10.35。EP=4：6.29 / 8.33；EP=8：6.00 / 7.95。

**还剩什么**：六核 77–82% 已近 Triton/sm89 的实际上限（cuBLAS dense ~85–90%）；整块 10.4 中 GEMM
7.5 + glue 1.1 + sort 0.1，剩 ~1.7 ms 是 bench 里的 `cat` 与核间空隙。下一档收益在 EP≥4 的 wgrad
（68–71%，可试 split-M）与把 permute 的 gather 融进 fc1 的 A 读取（省一份 `x_sorted` 134 MB 往返）。

## 7. 生产环境里的 TE 对比（同日，NGC 25.06 / TE 2.4.0）

| EP | loop | TE GroupedLinear（4 流 cuBLAS） | DeepSpeed Triton | ours | ours/TE |
|---|---|---|---|---|---|
| 1 | 24.15 | 15.81 | 14.70 | **7.69** | **2.06×** |
| 4 | 9.16 | 7.31 | 9.91 | **5.84** | 1.25× |
| 8 | 8.06 | 6.67 | 9.14 | **5.49** | 1.21× |

TE 在 EP=1 的 CPU issue 15.80 ms = GPU 15.81 ms —— 4 流 cuBLAS 路径确实是 launch 瓶颈，与 §1 的推断一致；
EP≥4 它降到 loop 的 0.8×，此时我们的优势变成单核效率 + 融合（1.2×）。29 个测试在生产镜像全过
（含 HF Qwen3MoeForCausalLM 整模 patch 测试）。

## 8. 验证判据（事后看）

原判据：EP=1 ≥1.5×、EP=4 ≥1.1× 才值得进训练代码。对 TE 实测 **2.06× / 1.25× / 1.21×**（EP=1/4/8），两档都过线。
结论：任何 EP 都值得替换 TE GroupedLinear；EP≥4 时额外收益来自 glue 融合与无主机同步（整层可进 CUDA graph）。
