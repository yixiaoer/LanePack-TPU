# LanePack 技术报告：TPU v4 硬件微架构反演、无损 BF16 压缩算法与融合系统协同设计

**项目名称**：LanePack（Hardware-Aware Lossless Tensor Compression, Fused Computation, and Communication Acceleration on TPUs）
**实验硬件平台**：Google Cloud TPU v4-8（4 芯片，8 TensorCore，单芯片 32 GiB HBM，单芯片 128 MiB Megacore Shared CMEM，`2×2` 环形 ICI 互联）
**验证基准模型**：真实权重 `google/gemma-4-E2B-it`（全量 567 个 2D BF16 张量、4 芯片 GSM8K GRPO 闭环与单芯片 35 层自回归解码）及合成 14B / 27B / 70B 维度多层 MLP 堆叠与合成 `8k–32k` KV 基准
**代码与复现入口**：统一 Python 包 [`src/lanepack/`](../src/lanepack/)、四路径公平基准 [`benchmarks/`](../benchmarks/README.md)、微架构反演基准 [`benchmarks/microarch/`](../benchmarks/microarch/README.md) 与真机测试套件 [`tests/`](../tests/)

---

## 摘要与核心工程结论

大模型训练、强化学习（GRPO / PPO）与长上下文推理正日益受限于存储容量、片内 HBM 带宽、跨芯片 ICI 通信及主机 PCIe 传输。有损量化（INT8 / INT4 / FP8）虽然压缩比高，但会改变数值分布、引入校准依赖，在强化学习策略梯度更新与高精度推理链路中往往不可接受。另一方面，学术界与工业界现有的无损 BF16 压缩方案——如面向 GPU 稠密权重的 `DFloat11`（NeurIPS 2025）、`ZipServ`（ASPLOS 2026）、定长 12-bit 连续打包的 `NyoomFloat12`（`NF12`, 2026）与 Hopper SMEM 哈夫曼融合算子 `Unweight`（2026），以及面向 KV Cache 的 `GAAC`（arXiv:2610.38210）、`SplitZip`（arXiv:2605.01708）与 `ZipFusion`（arXiv:2610.33719）——普遍依赖离线哈夫曼查表、片上 SRAM LUT 或 GPU Warp 级分支回查，并未针对 TPU 独特的 128-lane VPU / 非对称双发射 VLIW / 32-VREG 约束进行指令级与异常值机制协同设计。

**LanePack**（Lane-aware Packing）从 TPU v4 的真实微架构特性出发，通过裸汇编探针（`tpuasm 0.3.0` + 硬件周期计数器 `KernelClock` LCC + 静态发射模型）与全栈系统实测，探索面向宽向量静态调度加速器的 **ISA 感知无损编码格式—异常值处理—执行流水线协同设计**。本报告记录 33 项真机实验（`Exp 1` – `Exp 13b`）以及面向公开仓库的安全加固、消融实验与四路径基准复现，严格区分硬件测试范围（单 TensorCore / 单芯片 2-TC Megacore / 4 芯片 TPU v4-8）、负载口径（合成维度 vs 真实权重）与三层级正确性（Codec 比特无损 / Kernel 比特一致 / 模型级等价），核心结论如下：

1. **硬件-编码帕累托分界**：在 TPU v4 上不存在“单一编码通吃所有数据路径”的方案。在单芯片 `~1 TB/s` HBM 算子层，解码预算约为 `<= 5.3 cyc/VREG`，在已探索的编解码设计空间内，定长 12-bit 零查表纵向布局 **`LanePack-F12 v2`** 具备最低解码成本与最优 HBM 隐藏能力；而在主机 PCIe、跨片 ICI 及零稀疏权重存储路径上，三层零查表列偏移编码 **`LanePack-HZ224`** 结合零尾数省略可进一步压低传输字节数。
2. **ISA 驱动的裸机微架构实测与 `NF12` 连续布局消融（`Exp 12a` + 8 内核实测）**：基于对 TPU v4 全部 573 条指令形态与 VLIW 发射模型的分析，确认了 `va0`/`va1` 槽位非对称性（移位仅限 `va1`）、`vcvt.f32.s32(T=0xffffffff)` 硬件截断取整以及 `vsetiar -> vld.iar` 精确 4 周期流水延迟规律。实测表明：在 TPU v4 上紧凑手调的**连续 96-bit `NF12` 风格解包**需要 39 条 VALU / 12 次移位 / 7 个常量 VREG = **`5.00 cyc/VREG/TC`（`1,720.3 GB/s/chip`）**（尚不含异常值回查）；纵向跨 4 VREG 打包 **`LanePack-F12 v1`** 降至 `4.00 cyc/VREG`，比特对齐 **`LanePack-F12 v2`** 进一步压至 28 条 VALU / 8 次移位 / 5 个常量 VREG = **`3.50 cyc/VREG/TC`（`2,457.6 GB/s/chip`，较连续 `NF12` 风格高 `1.43×`）**；配合 `F12 v2` 在线编码（`3.75 cyc`）、`F12 Z0`（`6.00 cyc`）、`Radix-11 v2`（`9.00 cyc`）、`HZ24 v2`（`39.00 cyc`）与 `HZ224 v2`（`62.00 cyc`），**全部 8 套手写内核在单 TC 真机上与静态周期模型偏差严格 `+0.00` 周期**；并验证了 128 MiB Megacore Shared `CMEM`（`0.500 cyc/KiB = 4,301 GB/s/chip`）与 `F12 v2` 的片上流式重叠（`99.1%` VPU 周期隐藏，等效容量 `170.7 MiB`）。
3. **提升有效权重带宽、寄存器溢出治理与 `InReg-VecHash` 离群稳健性（`Exp 11c, 12b, 12c, 13a` + 合成四路径复测）**：单芯片 2-TC 持久化融合算子 **`LanePack-GEMM`**（单核融合 `RMSNorm + Gate/Up + GeGLU + Down`）结合 `tpuasm` 溢出取证提出的连续布局 `VMEM((8, M, 128), f32)` 累加器（`Arch2`，14B `M=64` 削减 `-853` 条 `vld/vst`）、比特对齐 28-op **`LanePack-F12 v2`** 与单 DMA 寄存器内 1-Slot **`VecHash` (`v4`)**，在合成 14B/27B/70B 维度 MLP 堆叠（单芯片 2-TC、`0.03%` 离群对率、`max|v4 - Hand-Pallas| = 0.0e+00`、`78.91%` 权重占用）上实测达 **`1.16×–1.18×` (`M=16`)、`1.13×–1.15×` (`M=32`)、`1.03×` (`M=64`) vs XLA Native**，以及 **`1.22×–1.24×` / `1.20×–1.21×` / `1.08×–1.09×` vs 手写非压缩 Pallas**（`M=16` 下 Effective Weight Bandwidth `1,091–1,154 GB/s`，估算物理压缩权重读取流 `~861–911 GB/s`，逼近纯权重带宽理想模型 `1/0.7891 = 1.267×`），相对真实零转置两阶段基线 **`Unpack-to-HBM + Hand-Pallas GEMM`**（`diff = 0.0e+00`）提速 **`2.84×–3.35×`**；在 `0.15%` 离群对率下 `v4` 领先 `CSR-RMW (v3)` 达 **`2.37×`**（`M=16`）/ **`2.34×`**（`M=32`）。
4. **双槽寄存器内 `VecHash` 在线无损 KV、融合 FlashDecode、盈亏平衡与无损回退（`Exp 12d` + 四路径复测）**：针对初版 `LanePack-KV/Attention v1` 的标量停顿与 VMEM 读改写瓶颈，**2 槽 `(16, 128)` 寄存器内 `VecHash` + `F12 v2`**（`KV/Attention v2`）将单芯片片上在线无损 KV 压缩速率推升至 **`157.4–192.4 GB/s`**（`EXACT=True`, `78.92%` HBM），在合成 `32k` 上下文上相对同构手写非压缩 FlashDecode 稳定提速 **`1.198×` (`D=128`, 有效带宽 `868.5 GB/s` / 估算物理流 `685.5 GB/s`)** 与 **`1.170×` (`D=512`, `847.2 GB/s`)**（`max|v2 - Hand| = 0.0e+00`，相对 `Dec+XLA` 提速 `5.55×–7.78×`，相对无掩码 16-Q/head `einsum` XLA 为 `1.31×` [`D=128`] / `0.96×` [`D=512`]）。**盈亏平衡分析**表明，在线压缩开销在 **23–39 个解码步**（vs Hand-FD）或 **11–15 步**（vs XLA）即可回本；同时开源库新增 `compress_kv_v2_safe` / `decompress_kv_v2_safe` / `flash_decode_v2_safe`，在极端溢出下自动扩容重压或回退原始 BF16（`fallback_to_raw=False` 时拒绝返回截断结果），确保无损语义不依赖调用方手动判标。
5. **零尾数省略与条件联合熵（`Exp 10g` + TPU `HZ224` 生产解码器 + 稀疏 Bitmap 对照）**：当权重存在大量精确 `+0.0` 时，条件联合熵 `H(E,S,M) = H(E) + H(S,M|E)` 显著低于仅压指数下界 `(8+H(E))/16`。`LanePack-HZ224` 省略精确零值的 8-bit 符号与尾数，在 Audio 风格（`39.4%` 零）、`50% 2:4` 与 `70%` 剪枝负载上实现 `55.3% / 42.7% / 37.1%` 有效载荷（`SHA-256` 一致）、4 芯片端到端 **PCIe+TPU 解码 `2.13×–2.76×`**（稠密 `1.87×`）与 **4 芯片 ICI `AllGather` `1.75×–2.51×`**（稠密 `1.37×`），并与理论 `1-bit Bitmap + 非零 BF16/F12` 稀疏基线做客观量化对比（第 5.3 节）。
6. **真实 4 芯片 Gemma 4 E2B GRPO 容量悬崖与单芯片 35 层自回归解码闭环（`Exp 9d–9g, 13b`）**：在完整 4 阶段 GRPO 闭环中（`max|ref_logp_diff| = 0.0`），将迭代耗时从 Native `5.844 s` 压至 `3.037 s`（`1.924×`，含连续分桶 `1.723×` + 压缩净贡献 `1.117×`）；在 `full-core` `B=48/56` 容量悬崖点上，无损压缩使参考模型常驻 HBM（`ref_tr = 0.000 s`），相对最强可行未压缩方案净提速 **`1.20×–1.23×`** 并将常驻吞吐提升 **`+38.8%`**（`12.44 → 17.26 seq/s`）。在单芯片真实 `google/gemma-4-E2B-it` 35 层自回归解码中，实现 `512/512 (100%)` 贪婪生成逐 token 一致（`KL = 1.36×10^-4`），并在长上下文 `P=32k` 相对官方 XLA 提速 **`1.44×`**（`B=16`）、相对强手写非压缩 FlashDecode 提速 **`1.095×–1.133×`**（`B=16/32`，节省 `1.30–1.97 GB` 活跃 HBM；短上下文 `P=4k` 收益接近 `1.008×`）。

---

## 第 1 章 问题定义与硬件-编码协同设计动机

### 1.1 为何无损 BF16 压缩不能“一码通吃”

BFloat16（1 位符号 `S` + 8 位指数 `E` + 7 位尾数 `M`）是目前 TPU 大模型训练与推理的主力数值格式。对真实大模型权重进行香农熵审计（`Exp 1`）表明：其 7 位尾数与 1 位符号几乎服从均匀分布（合计约 `8.0 bit` 不可压缩随机熵），而 8 位指数高度集中在极少数数值上（香农熵仅 `2.63–2.80 bit`）。因此，常规稠密 BF16 张量的信息论无损极限在 `10.63 / 16 ≈ 66.4%` 左右（约 `1.50×` 体积压缩比）。

然而，在真实 TPU v4 系统上，“压缩率最高”并不等价于“端到端最快”。TPU v4 从片上计算单元到主机内存跨越了五个数量级的带宽梯度：

| 数据路径 / 存储层级 | TPU v4-8 实测有效带宽 | 4 KiB VREG 传输时间预算（`1.05 GHz` TC） | 主导瓶颈特征 | LanePack 推荐编码档位 |
|---|---:|---:|---|---|
| **TC VMEM → VREG** | `~4,300 GB/s/TC`（1 VREG/cyc） | `1.00 cyc/VREG` | 寄存器文件与 VLIW 发射槽位 | 原生打包 BF16（不压缩） |
| **Megacore Shared CMEM → VMEM** | `~2,150 GB/s/TC`（`0.50 cyc/KiB`） | `1.50–2.00 cyc/VREG` | 片上共享 SRAM 容量（128 MiB） | **`LanePack-F12 v2`**（`128 → 170.7 MiB`） |
| **HBM → VMEM（单芯片 Decode GEMM）** | `~890–975 GB/s/chip`（有效） | **`<= 5.3 cyc/VREG/TC`** | 解码必须 100% 隐藏于 DMA 流水 | **`LanePack-F12` / `F12 v2`**（`3.50–4.00 cyc`） |
| **4 芯片 ICI 环形互联（`AllGather`）** | `~75–100 GB/s/chip`（有效聚合） | `~40–55 cyc/VREG/TC` | 链路带宽与片上在线编解码延迟 | 稠密在线用 **`F12 + VecHash`**；稀疏/离线用 **`HZ24`/`HZ224`** |
| **主机 CPU → TPU PCIe / 跨机 DCN** | `~14–22 GB/s`（主机单向） | `~200–300 cyc/VREG/TC` | 极窄 I/O 带宽，优先压低字节数 | **`LanePack-HZ224`**（稠密 `68%–71%`，稀疏 `37%–54%`） |

这一带宽梯度直接决定了 LanePack 的核心设计哲学：**硬件-编码协同设计（Hardware–Codec Co-design）**——针对不同数据路径的周期预算，匹配不同信息密度与指令复杂度的零查表编解码器。

### 1.2 LanePack 统一命名与系统分层架构

```mermaid
flowchart TD
    A["原始 BF16 张量（权重 / KV Cache / 稀疏多模态）"] --> B{"目标 TPU 数据路径与带宽预算"}
    B -->|"片内 HBM 1 TB/s / CMEM / 实时 KV (<= 5.3 cyc/VREG)"| C["LanePack-F12 / F12 v2：定长 12-bit 交织 VREG (75.05%)，3.50-4.00 cyc/VREG，零查表"]
    B -->|"跨片 ICI / 主机 PCIe / 多模态稀疏 (50-200 cyc/VREG)"| D["LanePack-HZ24 / HZ224：每 lane 列偏移 + 多级前缀 + 零尾数省略，稠密 68%-71%，稀疏 37%-54%"]
    C --> E["LanePack-GEMM v3/v4：持久化融合 RMSNorm+MLP (InReg VecHash)，合成 14B-70B 1.16x-1.18x vs XLA / 1.22x-1.24x vs Hand"]
    C --> F["LanePack-KV & Attention v2：片上在线 KV (192 GB/s, -21.1% HBM)，1.17x-1.20x vs 手写 FlashDecode"]
    C --> G["VecHash 零 CPU 在线 Reshard：-1.91 GiB/chip，122 ms 持平 Native"]
    D --> H["4 芯片 PCIe+TPU 解码 & ICI AllGather：稀疏层 2.13x-2.76x PCIe / 1.75x-2.51x ICI"]
    C --> I["GRPO 容量悬崖缓解：B=48/56 常驻 HBM，吞吐 +38.8%"]
    D --> I
```

为便于工程复用与论文表述，本仓库统一使用以下模块命名体系：

| 模块名称 | 定位与适用路径 | 核心指标（真实 TPU v4-8 实测） |
|---|---|---|
| **`LanePack-F12`** | 固定 12-bit 交织 VREG 编解码器（HBM / CMEM / 在线通信） | `75.05%` 体积；裸机解码 `4.00`（v1）/ **`3.50`（v2，`2,457.6 GB/s/chip`）** `cyc/VREG`，在线编码 `3.75 cyc/VREG`，`0x70 Z0` `6.00 cyc/VREG` |
| **`LanePack-HZ24`** | 两层零查表列偏移编码（`2b+4b`，高吞吐 ICI / PCIe） | 稠密 `~70%` 体积；裸机解码 `50.0`（v1）/ **`39.0`（v2，`220.6 GB/s/chip`）** `cyc/VREG`；4 芯 ICI `1.397×` |
| **`LanePack-HZ224`** | 三层零查表列偏移 + 零尾数省略（`2b+2b+4b+Z`，PCIe / ICI / 稀疏） | 稠密 `67.5%–71.4%`，稀疏 `37.1%–55.3%`；裸机解码 `76.0`（v1）/ **`62.0`（v2，`138.7 GB/s/chip`）** `cyc/VREG`；4 芯 PCIe/ICI `1.75×–2.76×` |
| **`LanePack-GEMM`** | 持久化融合 `RMSNorm + Gate/Up + GeGLU + Down`（v3 CSR / v4 `InReg VecHash`） | 单芯片合成 14B/27B/70B 堆叠 `M=16`（`0.03%` 离群率，`max\|v4-Hand\|=0.0e+00`）：`1.16×–1.18×` vs XLA、`1.22×–1.24×` vs Hand（EffBW `1,091–1,154 GB/s`） |
| **`LanePack-KV`** | 片上零 CPU 在线无损 BF16 KV 压缩格式（v1 CSR / v2 双槽 `VecHash` + `compress_kv_v2_safe`） | v1 `28–32 GB/s`（`-24.6%` HBM）；**v2 `157–192 GB/s`（`-21.1%` HBM，SHA-256 一致，溢出可自动重压或无损回退）** |
| **`LanePack-Attention`** | 双 MXU 零转置在线解码 FlashDecode（v1 CSR / v2 寄存器内 `VecHash` + `F12 v2`） | `max\|v2-Hand\| = 0.0e+00`；**v2 相对手写原生 FlashDecode `1.198×` (`D=128 32k`) / `1.170×` (`D=512 32k`)，盈亏平衡 23–26 步** |

---

## 第 2 章 TPU v4 硬件微架构实测与反演

要设计出真正贴合 TPU 硅片的无损压缩算法，不能停留在 XLA 高层算子抽象，必须从 TPU v4 TensorCore（TC）的 VLIW 指令集、寄存器文件、访存队列与矩阵单元出发。本章基于我们在 `Exp 02`、`Exp 08`、`Exp 10d-B`、`Exp 10e`、`Exp 12a`、`Exp 12b` 中的真实 `tpuasm 0.3.0` 硅片探针实测（对应脚本 [`benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py`](../benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py)），系统梳理影响压缩算法设计的六大关键硬件事实。

### 2.1 VLIW 12 槽位架构与 `va0` / `va1` 非对称性

通过对 TPU v4 TensorCore 全部 573 条指令形态的完整解析，单颗 TensorCore（每芯片 2 颗 TC，运行在 `1.05 GHz`）每周期发射一条定长 **408-bit（51 B，10 bundles / 512 B）** 的 VLIW 指令束，包含 **12 个功能槽位**：`s0, s1`（标量双发射，其中 `sld`/`sst` 仅 `s1`，`dma.*` 仅 `s0`）、`va0, va1`（向量 ALU）、`vld, vst`（向量 VMEM 读写与 IAR 设置）、`cld`（CMEM 直接加载）、`vx0, vx1`（MXU 与 XLU 发射）、`vr0, vr1`（结果 FIFO 弹出 `vpop`）及 `misc`（同步标志与掩码逻辑）。同一指令束共享资源上限为 `6 × 16-bit` 立即数（最多 3 个不同 32-bit 立即数）与 `3` 个标量-向量读端口（`vs0..vs2`）。

对 `[va0]`（50 种助记符）与 `[va1]`（55 种助记符）的逐条比对揭示了三个直接支配无损编解码吞吐上限的硬性约束：

1. **无任何 `.u16` / `.s16` 整数向量算术指令，且无 `vbfi` / `vbitextract` 位域提取指令**：TPU v4 的向量 ALU 是纯粹的 32-bit `8×128` 引擎。若逐元素把 BF16 解包为 FP32 再做位操作，每个 VREG 仅承载 1,024 个元素，吞吐直接腰斩。因此，**将两行 BF16 打包进单个 32-bit 字的 SWAR（SIMD Within A Register）编码是在 TPU v4 上维持高吞吐的关键路径**（每 VREG 2,048 个 BF16 = 4 KiB）。
2. **`va0` 与 `va1` 槽位严格非对称**：
   - **仅 `va1` 支持**：全部移位指令（`vshll.8x128.s32`、`vshrl.8x128.s32`、`vshra.8x128.s32`、`vrshra.8x128.s32`）以及浮点加减（`vadd.8x128.f32`、`vsub.8x128.f32`）——这意味着 **每周期最多执行 1 条向量移位**；
   - **仅 `va0` 支持**：浮点乘法（`vmul.8x128.f32`）——它恰好可以与 `va1` 上的移位完全并行双发射；
   - **双槽 `va0` + `va1` 均支持**：按位逻辑（`vand`、`vor`、`vxor`）、32 位整数加减（`vadd.s32`、`vsub.s32`）、条件选择（`vsel`）、比较（`veq/vne/vlt/vgt/vle/vge`）、位计数（`vpcnt`、`vclz`，实测 `0.50 cyc/op`）、类型转换（`vcvt`）与打包解包（`vpack`/`vpackc`/`vunpackl`/`vunpacku`）。
3. **无原生 32 位向量整数乘法器**：如 `Exp 10e` 与 `Exp 12a` 所证，任何需要乘法或除模（如 `Radix-11` 混合基数解码）的方案都必须绕道 `vcvt.s32.f32 → vmul.f32 → vcvt.f32.s32`（每步 2 周期延迟）或移位加减链，从而在算子吞吐上天然劣于纯位运算编解码。

### 2.2 物理寄存器文件约束与 LSRAv2 溢出机理

TPU v4 每颗 TensorCore 仅有 **`32` 个标量寄存器（`s0..s31`）**、**`32` 个向量寄存器（`v0..v31`，每个 `8×128×4B = 4 KiB`）**、**`8` 个向量掩码寄存器（`vm0..vm7`，写入 `vm8..31` 会直接触发 `RuntimeUnexpectedCoreHalt`）** 与 `15` 个谓词寄存器（`p0..p14`）。

这一硬性约束在融合算子设计中影响极大：当 `LanePack-GEMM` 采用 `n_panels = 8` 个 128 列输出块并在寄存器中驻留 FP32 累加器时：
- `M = 16` 时，累加器占 `8 × (16/8) = 16` 个 VREG，剩余 `16` 个 VREG 足够容纳 `LanePack-F12` 的掩码常量与双缓冲解包临时变量，**零寄存器溢出**；
- `M = 32` 时，累加器暴增至 `8 × (32/8) = 32` 个 VREG，**100% 占满全部物理 VREG**，导致 Mosaic `LSRAv2` 寄存器分配器在每个 `k_sub` 循环步中被迫插入上千条 `vld`/`vst` 溢出访存指令（`Exp 12b` 通过 `tpuasm` 反汇编直接抓获该现象：`M=16 → M=32` 时静态 `vld+vst` 激增 `+1,056` 条，总指令束暴涨 `+1,571` 条）；
- `M = 64` 时，累加器需求达 `64` 个 VREG（物理容量的 2 倍），若不改为 VMEM 暂存，将引发灾难性溢出。

### 2.3 4-MXU 架构、非对称 MRF 延迟与硬件转置

每颗 TPU v4 TensorCore 内置 **4 个 `128×128` BF16 脉动阵列 MXU（单芯片共 8 个 MXU）**，支持两种关键硬件特性：
1. **打包 BF16 零开销硬件转置推入**：`vmatpush.packed.8x128.f16` 与 `vmatpush.packed.xpose.8x128.f16` 直接接收 8 个 `u32[8, 128]` VREG（按 `(2s, 2s+1)` 交织存放 128 行 BF16，即 `vpackc.8x128.f32.f16` 的规范布局），无需单独经由 XLU 执行转置。`LanePack-F12` 的解包输出精确对齐该 `(2s, 2s+1)` 布局，使解包结果零洗牌直通 MXU。
2. **非对称 MRF 结果延迟**：TPU v4 硬件实测表明，`MXU0/1 → MRF0/1` 延迟为 `83` 周期，而 `MXU2/3 → MRF2/3` 延迟为 `101` 周期（多出 `18` 周期），连续推入/弹出间隔均为 `8` 周期。在 `LanePack-GEMM` 的 `n_panels=4` 或 `8` 流水设计中，循环推进多个面板能将这 `83–101` 周期完全隐藏。

### 2.4 间接地址寄存器 `vsetiar` / `vld.iar` 与 `XLU` 查表瓶颈

1. **XLU 跨通道查表（`vperm.0`）的物理死锁**：虽然 TPU v4 的 `vx0/vx1` 槽位提供了 `vperm.0.8x128` 与 `vperm.0.packed.8x128` 跨通道重排指令，但全 TC 仅有 1 个 XLU 单元（编号 `.0`），裸汇编周期实测延迟高达 **`82` 周期**、稳态吞吐上限仅为 **`8.0 cyc/op`**。这从硬件机制上证明：**任何依赖 128-lane 跨通道 LUT 查表的压缩解码器在 TPU v4 上永远无法快于 `8.0 cyc/VREG`**，天然落后于纯 VALU 的 `LanePack-F12 v2`（`3.50 cyc/VREG`）2 倍以上。
2. **VMEM 按通道间接访存（`vsetiar.{raw,lane,sublane}` + `vld.iar0/1`）**：
   - `vsetiar.raw` 访问行号 `s + i[s, l]`：令 `i[s, l] = ptr[l] - s`，即可单条指令完成 **128 通道独立变长流聚合并向 8 个子通道广播**（`Exp 10d-B` 验证 `EXACT=True`）；
   - `vsetiar.lane` 访问行号 `s + i[0, l]`：单条指令从每条 lane 各自的起始偏移 `ptr[l]` 连续加载 8 行（`1` 个完整 VREG = 256 bit），**完全免除 `ptr - s` 减法**（`Exp 12a` 验证 `EXACT=True`）；
   - `vld.iar0/1` 与 `vst.iar` 稳态吞吐本身可达 **`1.00 cyc/op`**（16 条 `vld.iar0` 仅耗时 16 周期），前期 `Exp 08` 与 `Exp 10d-B` 中观察到的 `5.00 cyc/op` 瓶颈源于将 `vld.iar` 紧贴 `vsetiar` 之后发射所触发的流水线互锁。`Exp 12a` 通过对 `d = 0..8` 个间隔束的精确扫描（`d=0..3` 均恒为 `19` 周期，`d=4..8` 逐周期线性增至 `20..24` 周期）精确钉死了 **`vsetiar.raw → vld.iar0` 的硬件流水延迟为 4 周期（中间可免费填充 3 条无关指令束）**，据此通过软件流水将 `vsetiar` 提前 6 周期发射即可彻底消除 IAR 停顿。

### 2.5 `vcvt` 硬件舍入模式、128 MiB Shared `CMEM` 与 Host DMA 邮箱

1. **`vcvt.8x128.f32.s32` 第三操作数硬件舍入阈值**：TPU v4 ISA 行为分析表明，该指令第三操作数 `T` 为 32 位无符号随机舍入阈值——`T = 0x00000000` 为向无穷大舍入（`ceil`），而 **`T = 0xffffffff` 为精确向零截断（对非负数即严格 `floor`）**。`Exp 12a` 将其应用于 `Radix-11` 的 `divmod-11`，彻底消除了 `Exp 10e` 中的 `vadd.f32(+0.5/11)` 与 `vsub 1`。
2. **128 MiB Megacore Shared `CMEM`**：每芯片拥有 128 MiB 由双 TC 共享的片上高速 SRAM（8 倍于单 TC 16 MiB VMEM）。`CMEM → VMEM DMA` 实测斜率严格为 **`0.500 cyc/KiB`（`2,150 GB/s/TC = 4,301 GB/s/chip`，精确 `2×` HBM 带宽）**；而直接寄存器加载指令 `cld.8x128 crf, [cmem]` 延迟 53 周期（4 深流水实测 `11.33 cyc/load`）。`Exp 12a` 实测证明：`CMEM → VMEM DMA`（192 KiB 仅 409 周期，比 `cld/crf` 557 周期快 `1.36×` 且随突发增大逼近 `5.6×`）与 `LanePack-F12 v2` 解包（256 KiB BF16 仅 237 周期）同时重叠仅耗 **`411` 周期**（隐藏 **`222 / 224 = 99.1%`** VPU 解包时间），将 128 MiB CMEM 等效扩容为 **`170.7 MiB`** 无损 BF16 片上容量。
3. **Host DMA 邮箱与 VPU→Scalar 停顿定律**：
   - `pl.HOST` 传输通过 3-sflag 邮箱 + `vint 2` 主机中断实现（固定开销 `~125 µs` + 有效 `~15 GB/s`），且多次细粒度请求无法重叠——这从硬件根源解释了为何 `Exp 9d` 中将 540 个碎片参数聚合成 18 个连续大桶能单靠消除调度开销就带来 `1.723×` 提速；
   - `Exp 9e` 实测发现：TPU v4 上每次在 VPU 向量流中插入标量依赖的归约分支（`jnp.any(mask)` 经 `vpush → spop` 回传标量核），会造成固定约 **`~225 cycles`** 的跨核同步停顿（`Exp 9e` 的 `VecHash` 向量哈希即针对此硬件定律设计）。

### 2.6 单芯片 `1 TB/s` HBM 解码屋顶公式

单芯片 TPU v4 的双 TensorCore 共享约 `900–1,000 GB/s` 有效 HBM 读带宽，折合每颗 TC 约 `450–500 GB/s`。在 `1.05 GHz` 主频下，读取 1 个压缩后的 `LanePack-F12` 权重等价 VREG（`3 KiB` 压缩数据对应 `4 KiB` 原始 BF16 = 2,048 个权重）所需的 HBM DMA 时间窗口为：

$$T_{\text{DMA, F12}} = \frac{3{,}072\text{ B}}{450\text{–}500\text{ GB/s}} \times 1.05\text{ GHz} \approx 6.4\text{–}7.2\text{ cyc/VREG/TC}$$

扣除 MXU `vmatpush`、VMEM 双缓冲与异常值补丁的周期开销后，要使无损解码基本隐藏在 HBM DMA 流水背后（从而在有效权重带宽上超越未压缩读取），解码内核的纯 VPU 稳态周期需满足：

$$T_{\text{unpack}} \le 5.3\text{ cyc/VREG/TC}$$

这一简化带宽屋顶模型构成了 LanePack 双轨设计的定量约束：在已探索的编解码方案中，高于该预算的解码器（如 `Radix-11` 与变长熵编码）在单芯片 HBM Decode GEMM 上难以隐藏其计算开销。

---

## 第 3 章 面向 TPU 128-Lane 的双轨无损压缩算法体系

### 3.1 真实多模态大模型权重审计（`Exp 1`）

我们对 `google/gemma-4-E2B-it` 全部 567 个 2D BF16 张量（总计 `10.21 GB`）执行了逐元素位级审计（可使用 [`examples/real_checkpoint_end2end.py`](../examples/real_checkpoint_end2end.py) 在任意本地 `safetensors` 模型上流式复现）：

| 张量类别 | 张量数量 | 总体积 (MB) | 精确 `±0.0` 比例 | 子正规数比例 | 指数香农熵 (bit) | 仅压指数理论下界 |
|---|---:|---:|---:|---:|---:|---:|
| `embed / vocab`（含 PLE） | 2 | `5,502.9` | `0.0000%` | `0.0000%` | `2.629` | `66.43%` |
| `mlp_proj` | 153 | `3,340.8` | `0.1549%` | `0.0000%` | `2.644` | `66.53%` |
| `attn_proj` | 252 | `770.7` | `4.4058%` | `0.0000%` | `2.775` | `67.35%` |
| `multimodal`（Audio / Vision） | 88 | `514.7` | **`36.2779%`** | `0.0000%` | `1.920` | `62.00%` |
| `ple` 投影层 | 72 | `84.7` | `0.0000%` | `0.0000%` | `3.028` | `68.92%` |

审计揭示了三项关键事实：① 全模型 **子正规数为 0**；② 对稠密 LLM 线性层，`4-bit` 16 指数窗口可覆盖 **`99.984%–99.990%`** 的权重（平均每 2,048 元素 VREG 仅 `0.33` 个异常值，补丁开销 `< 0.05%`），而 `3-bit` 7 指数窗口会产生均值 `53.6–72.9` 个异常值/VREG，补丁后总体积反而膨胀至 `74.1%–76.0%`；③ 多模态 Audio / Vision 权重呈现显著的 **双峰精确零值分布**（Audio Conformer FFN 含 `38.7%–41.7%` 精确 `+0.0`，Vision ViT 含 `2.4%–2.5%` `+0.0`），普通连续指数窗口会将 `+0.0`（指数为 `0`）全部打成异常值导致严重膨胀。

### 3.2 `LanePack-F12` 与 ISA 驱动的比特对齐 `LanePack-F12 v2`

#### （1）`8×128` VREG 纵向交织布局（`LanePack-F12 v1`）
沿 GEMM 归约维 `K` 将连续 64 行 × 128 列 BF16（即 4 个打包 `u32[8, 128]` VREG：`w0, w1, w2, w3`，原始 `16 KiB`）在每条 lane 内部无跨通道洗牌地压缩为 **3 个 `u32[8, 128]` VREG**（`a0, a1, bb`，`12 KiB` = 精确 `75.00%`）：
- **`a0`, `a1`**：各自交织存放两组权重的 8-bit 符号+尾数；
- **`bb`**：每个 16-bit 半字存放 4 个连续 4-bit 相对指数偏移 `e_k = exp_k - base`（`e_k ∈ [0, 15]`）；
- **SMEM 稀疏异常值补丁表**：仅占 `~0.04%–0.05%` 字节，按 `(vreg_idx << 10) | (sublane << 7) | lane` 编码，并离线使用贪心图着色将冲突写入分离为无写后读依赖的 4 路展开组，消除补丁阶段 7 周期的 `vst → vld` 流水停顿。

在 `LanePack-F12 v1` 中，`a0` 将 `w0` 的 `[s0, m0]` 放在低字节 `[7:0]`、`w1` 的 `[s1, m1]` 放在高字节 `[15:8]`，解包 4 个 VREG 共需 **32 条 VALU 指令**（8 次移位 + 12 次 `vand` + 8 次 `vor` + 4 次 `vadd.s32`）。在双发射 VALU（`va0` + `va1`）上刚好达到 **`16.0 周期 / 4 VREG = 4.00 cyc/VREG/TC`（`2,150 GB/s/chip`）**。

#### （2）ISA 感知布局优化：`LanePack-F12 v2`（比特对齐 `a0/a1`，32 → 28 VALU 指令）与 `NF12` 连续布局对比
结合第 2.1 节的 `va0`/`va1` 槽位分析，在 `v1` 中 `w0` 的符号位 `s0` 被放在 bit 7，解包时必须额外执行 `((a0 << 8) & 0x80008000)` 和 `vor` 才能归位到 BF16 的 bit 15。改用 **比特对齐打包（Bit-Aligned Packing）** 后：
- 在 `a0` 的每个 16-bit 半字中，直接将 `w0` 的 `(s0, m0)` 放在其最终 BF16 位位置 **`bit 15` 与 `bits 6:0`（掩码 `0x807F807F`）**，将 `w1` 的 `(s1, m1)` 放在严格互补的 8 位 **`bits 14:7`（`s1` 在 bit 14，`m1` 在 `13:7`）**；`a1` 对 `(w2, w3)` 同理。
- 解包公式变为：
  - `w0 = (a0 & 0x807F807F) | (((bb << 7) & 0x07800780) + bp)` —— **仅 5 条 VALU 指令（较 v1 省去 3 条）**
  - `w1 = ((a0 << 1) & 0x80008000) | ((a0 >> 7) & 0x007F007F) | (((bb << 3) & 0x07800780) + bp)` —— 9 条指令
  - `w2` 同 `w0`（5 条），`w3` 同 `w1`（9 条）。
- 4 个 VREG 总指令数从 **32 条降至 28 条（`-12.5%`）**，其中 `va1` 独占移位仍为 8 条（`<= 14`），双槽排满 14 条 VLIW 指令束，将裸机解码实测推进至 **`3.50 cyc/VREG/TC`（`2,457.6 GB/s/chip`，较 v1 提速 `+14.3%`）**。与之对比，若将面向 GPU 的定长 12-bit 连续 96-bit 布局（如 `NyoomFloat12`/`NF12` 风格，连续 8 个 12-bit 元素跨越 3 个 32-bit 字边界）在 TPU v4 上做最优手调，即便不计分支异常值查表仍需 **39 条 VALU、12 次 `va1` 移位、7 个常量 VREG（20 指令束 = `5.00 cyc/VREG/TC`）**，`LanePack-F12 v2` 在纯解包吞吐上高 **`1.43×`** 且节省 2 个 VREG（实测对比见第 5.1 节）。

#### （3）`12-op 0x70 Z0` 无分支零值还原与 `VecHash` 3 槽片上在线编码
- **无分支 `0x70 Z0`（`Exp 05`）**：针对含大量 `+0.0` 的音频/视觉权重，将 4-bit 编码 `0` 保留给精确 `+0.0`（其余 `1..15` 映射 `base..base+14`）。利用 `0x70 = 112 = (8 - 1) × 16` 的位算术恒等式，只需 4 条额外指令即可无掩码、无分支将编码 `0` 的全部 16 位清零，实测 `6.02 cyc/VREG/TC`（`1,430 GB/s/chip`），在真实 Audio FFN 上实现 **0 异常值**。
- **`VecHash` 3 槽向量哈希在线编码（`Exp 9e`）**：在 100% 片上零 CPU 在线压缩时，传统做法用 XLA `jnp.nonzero`（耗 `64.3 ms`）或在 Pallas 内核中逐块检查标量 `jnp.any(out_mask)`（每块触发 `~225 cyc` 跨核同步停顿，全模型 47,210 次停顿）。`VecHash` 在 VPU 寄存器内维护 3 个 `(8, 128)` 向量哈希槽（`loc` 与 `val`），遍历完一整个 `2.1 MB` 大块后仅执行 **1 次** 标量回读检查，将全模型 8.62 GiB 重分片的跨核同步停顿从 47,210 次骤降至 **280 次（`-99.4%`）**，4.70 GB PLE 全表仅产生 26 次四重哈希碰撞回退。

### 3.3 `LanePack-HZ224` 与 `LanePack-HZ24`：零查表列偏移分层编码与零尾数省略

为在主机 PCIe、跨片 ICI 与稀疏权重存储上进一步压低至 75% 以下，同时避免哈夫曼树与受限的 8 cyc/op `vperm` 查表，`LanePack-HZ224` 与 `LanePack-HZ24` 将三大机制统一进纯 SIMD 位运算框架：

1. **每 lane 列偏移条件熵（`Col-Shift`, 1 字节/lane，`uint8`）**：
   - 传统方法为整个矩阵或大块选取单一全局基准指数，忽略了不同输出通道权重尺度的系统性差异。我们在每条 lane `l ∈ [0, 127]` 独立记录 1 字节最优 3-热点起始指数 `e0[l]`，使其覆盖频率最高的连续 3 个指数 `[e0[l], e0[l]+1, e0[l]+2]`。
   - 该设计带来双重收益：既将条件指数熵压到全局香农熵以下（如 `Attn_L15_q` 由 `2.697 b → 2.607 b`），又大幅收窄了 128 条 lane 之间变长流的最大尾长偏斜（`MLP_L15_down` 128-lane 对齐体积由 `73.82%` 降至 `70.01%`）。
2. **多级零查表前缀（`HZ24` vs `HZ224`）**：
   - **`LanePack-HZ24`（两层 `2b + 4b`）**：固定 `L0`（2-bit：`1,2,3` 编码热点指数，`00` 逃逸）+ 单条变长 `L1` 流（4-bit 相对指数窗口 `b16..b16+15`）+ 极稀疏 CSR。仅 1 条变长流，解码吞吐最高。
   - **`LanePack-HZ224`（三层 `2b + 2b + 4b`）**：在 `L0` 之后增设 2-bit 变长 `L1` 流（编码次热 3 指数 `{e0-2, e0-1, e0+3}`，`00` 逃逸至 4-bit `L2` 流）。稠密 LLM 权重在 128-lane 物理对齐后达 **`67.5%–71.4%`**，全程零查表、零哈夫曼树。
3. **零尾数省略（Zero-Mantissa Omission，利用条件联合熵 $H(E,S,M)=H(E)+H(S,M\mid E)$）**：
   - 在稠密训练权重上，符号与尾数近似服从均匀 8-bit 分布，仅压指数方法的下界为 $R_{\text{exp-only}} = (8 + H(E))/16$。然而当张量包含大量精确 `+0.0`（比例 $p_0 \ge 5\%$）时，条件熵 $H(S,M\mid E=0)=0$，因此完整 BF16 的联合熵下界降至 $R_{\text{joint}} \approx (H(E) + 8(1-p_0))/16$，远低于仅压指数下界（这并非打破香农定理，而是利用了精确零值的条件统计相关性）。
   - `LanePack-HZ224` 在 `ZeroZ` 模式下将 `L0` 的 `01` 码字专用于精确 `+0.0`，并将该元素的 **8-bit 符号+尾数一并从 `SM` 压缩流中剔除**（解码器遇 `01` 直接写 `0x0000`，其余非零元素的 `SM` 按通道紧凑打包）。其期望码长降至：
     $$R_{\text{HZ224-Z}} \approx \frac{2 \cdot p_0 + (1 - p_0) \cdot (8 + \bar{L}_{\text{nz}})}{16}$$
     在 `p_0 = 0.50` 时 4 芯片对齐实测 **`42.7%–46.2%`**（与理想零元数据 `1-bit Bitmap + 非零 F12` 的 `43.75%` 持平，优于 `1-bit Bitmap + 非零 BF16` 的 `56.25%`），在 `p_0 = 0.70` 时实测 **`37.1%–44.8%`**（与稀疏 Bitmap 基线的完整对比见第 5.3 节）。

### 3.4 `LanePack-HZ224 v2` 硬件协同优化：16 行统一 `w1_32` 与零停顿 IAR 流水

在 `Exp 10d-B` 中，每解码 1 个打包 BF16 VREG（包含 `lo16` 8 行与 `hi16` 8 行，共 16 行），`LanePack-HZ224` 分别对上下两半各执行一次 `L0` 掩码计算、一次 `L1` 64-bit 窗口拼接与一次 `vsetiar + vld.iar0` 补水，且 `vld.iar` 紧跟 `vsetiar`，导致总周期高达 `76.00 cyc/VREG`（`113.2 GB/s/chip`）。

在 `Exp 12a` 中，我们利用一条关键位宽不变量完成了算法与硬件的深度重排：
- **16 行统一 `L1` 窗口不变量**：因为 `L1` 是 2-bit 码流，任意通道的比特指针 `bpos1` 恒为偶数且满足 `bpos1 <= 30`；而 1 个完整打包 BF16 VREG 共 16 行，即使全部 16 行均从 `L0` 逃逸，最多消耗 `16 × 2 = 32` bit。于是最大读取终止位为 **`30 + 32 = 62 <= 64` bit**——**上下两半所需的全部 `L1` 码字 100% 落在当前的 64-bit 对 `(w1_cur, w1_nxt)` 内。**
- 因此，只需在每 16 行执行 **一次** `w1_32 = (w1_cur >> bpos1) | ((w1_nxt << 1) << (31 - bpos1))` 拼接、**一次** `esc1_all16` / `l1_zero_all16` 位掩码转换、以及 **一次** `L1` 的 `vsetiar.raw iar0` + `vld.iar0` 补水即可同时服务全部 16 行；再配合将全部 `vsetiar` 提前 `>= 6` 条指令束发射、将 `vld.iar` 提前 `>= 5` 条指令束发射，彻底消除 IAR 与 VMEM 读取停顿（`Exp 12a` 实测收益见第 5.1 节）。

### 3.5 Megacore 1,024 流片上并行在线编码器（`Exp 10f`）

为了证明 `LanePack-HZ224` / `HZ24` 不仅能离线压缩静态权重，也能在 TPU 片上实时压缩动态张量，我们在 `Exp 10f` 中构建了 Megacore 2-TC **1,024 流（`8 sublane × 128 lane`）零散射在线位打包器**（已合入 [`src/lanepack/hz.py`](../src/lanepack/hz.py)）：
- 将每个 VREG 的 `8 × 128` 单元作为 1,024 条完全独立的变长位流并行推进；
- 在寄存器中维护 `(lo_w, hi_w)` 64-bit 拆分累加器，每 8 步刷写一次 VMEM，彻底避开 TPU 缺乏向量位散射指令的瓶颈；
- 异常值收集采用 2 槽 `VecHash`，消除 `jnp.nonzero` 停顿。在 `201.3 MB` 真实 `LM_Head` 上实测单芯片在线编码速率达 **`40.9 GB/s`（`HZ24`）** 与 **`37.1 GB/s`（`HZ224`）**，相对 16 核 CPU 加速 **`400.5×` / `577.7×`**，100% SHA-256 严格一致。

---

## 第 4 章 片上融合算子与系统级工程架构

### 4.1 `LanePack-GEMM` 持久化融合 MLP 与寄存器溢出治理（`Exp 11a, 11c, 12b, 12c, 13a`）

在 `Exp 9c` 中，逐层替换非融合 Pallas MLP 算子会在每层打断 XLA 的 `RMSNorm + Gate/Up + GeGLU` 融合，产生 `~15 µs/次` 内核切换与激活张量 HBM 往返惩罚。`LanePack-GEMM`（[`src/lanepack/gemm.py`](../src/lanepack/gemm.py)）将整个 Transformer MLP 块融合进 **单个 Megacore 2-TC 持久化 Pallas 内核**：
1. **双核 `d_ff / 2` 零通信切分**：两颗 TC 各自在 VMEM 内独立完成 `Pre-FFN RMSNorm`、半数中间通道的 `Gate/Up` 解包融合矩阵乘与 `GeGLU` 激活，中间激活 `act_v` 全程驻留 VMEM（零 HBM 落盘）；
2. **跨阶段零气泡 DMA 交接**：在 `Gate/Up` 最后一个 K-Tile 的计算窗口内提前异步启动 `Down` 权重第 0 块的 HBM DMA；
3. **软件流水乒乓解包 + 寄存器内 `VecHash` (`v4`) / 图着色 4 路 CSR (`v3`)**：双缓冲 `w_even` / `w_odd` 与 MXU `jnp.dot` 严格交错；`v4 (vechash=True)` 将 `(16, 128)` 1-Slot `VecHash` 直接拼接到 `comp_u32` 尾部随同一次 DMA 进入 VMEM，在寄存器中以 `jnp.where(hl == tag, hv, w_q)` 原位吸收 `96%–99.5%` 异常值，仅极罕见碰撞进入受 `@pl.when(p0 < p_end)` 保护的图着色 4 路展开 CSR 回退。

针对 `Exp 11c` 暴露出的大 Batch（`M=32`）加速比衰减问题，`Exp 12b` 在 `tpuasm` 反汇编取证指导下系统对比了四种寄存器-DMA 架构（详实实测结果见第 5.2 节）：
- **`Arch0`（`Exp 11c` 基线）**：`n_panels=8`（`h_tile=512, n_dn=1024`），寄存器常驻累加器；
- **`Arch1`（4-MXU Big-K RegAcc）**：将输出面板数减半至 `n_panels=4`，同时将 `k_tile` 翻倍至 `4096/5120`；
- **`Arch2`（8p VMEM-Acc ZeroSpill，生产默认）**：保留 `n_panels=8` 大突发，当 `(M_kern // 8) * max_panels >= 32` 时自动将累加器暂存于连续形状的 `VMEM((max_panels, M_kern, 128), f32)`，从根源消除 `M=32` 与 `M=64` 的寄存器溢出；
- **`Arch3`（4-MXU Big-K VMEM-Acc）**：结合两者。

### 4.2 `LanePack-KV` 与 `LanePack-Attention` 长上下文融合解码（`Exp 11b, 12d`）

基于 `Exp 9a` 与 `Exp 10f` 对真实 Gemma 4 GSM8K Prefill KV Cache 的审计（4-bit 异常率 `0.029%–0.101%`，因 RoPE 通道方差大，定长 `F12` 比变长 `HZ224` 更稳健），我们在 [`src/lanepack/kv.py`](../src/lanepack/kv.py) 中构建了：
- **`LanePack-KV v2` 双槽 `VecHash` 片上在线压缩器**：零 CPU、零同步，在 Prefill/Decode 写入 KV 时直接按 2 槽 `(16, 128)` 寄存器内 `VecHash` + 28-op `F12 v2` 打包，单芯片实测 **`190.4–192.1 GB/s`**，100% SHA-256 严格一致，单层 `P=32k` KV 从 `1,073.7 MB` 降至 `847.4 MB`（`-21.1%` HBM）；
- **`LanePack-Attention v2` 双 MXU 融合 FlashDecode**：支持标准 `D=128` 与 Gemma 4 全局 `D=512` 两种头维度、动态 HBM 驻留 `bp_kv`（跨层 0 JIT 重编译）、SMEM 溢出安全截断以及精确自回归合并所需的 `return_lse=True`，将 `Q@K^T` 与 `V` 解压、`P@V` 与下一块 `K` 解压完全乒乓重叠。

### 4.3 真实 4 芯片 GRPO 系统集成与 2-Stage `reshard` 破局（`Exp 9d–9g`）

对照标准 4 阶段 GRPO 闭环（`reshard_for_rollout → rollout_generate → ref_logp → grpo_update`），LanePack 从三个系统层面重构了显存与传输路径：
1. **18 同构形状桶连续化**：将 540 个碎片参考模型参数按形状归并为 18 个连续缓冲区（前 9 桶覆盖 `98.78%` 权重），一次性消除 `pl.HOST` 540 次细粒度 PCIe 邮箱中断；
2. **HBM 压缩常驻参考模型**：当单芯片存在 `1.54–1.63 GiB` 剩余预算时，将无损压缩的参考模型直接常驻 HBM（`ref_tr = 0.000 s`），在 `ref_logp` 阶段零延迟片上解压（`21–39 ms`）并回收明文缓冲；
3. **2-Stage `reshard` 破除显存峰值死锁（`Exp 9g`）**：通过 XLA `compiled.memory_analysis()` 发现，`full-text` 开启 `remat=True` 后全局显存峰值已从 `update`（`23.62 GiB`）转移至单体 `reshard_for_rollout`（`TrainState 12.94 + out 8.62 + AllGather temp 8.71 = 30.27 GiB`）。将 `reshard` 拆分为 100% 比特等价的两阶段（先全收集 `4.38 GiB` PLE 表并释放临时缓冲，再全收集剩余 `4.25 GiB` 权重），立降峰值 `3.33 GiB`（`30.27 → 26.94 GiB`），打通 `full-text` `B=32` 的 HBM 常驻闭环。

### 4.4 统一可复用 Python 包 [`src/lanepack/`](../src/lanepack/) 架构

项目已将全部核心算法与真机核函数封装为标准化 Python 包 [`src/lanepack/`](../src/lanepack/)（附 [`pyproject.toml`](../pyproject.toml)、纯 CPU 穷举测试 [`tests/test_lanepack_cpu.py`](../tests/test_lanepack_cpu.py) 与 TPU 全模块验证套件 [`tests/test_lanepack_tpu.py`](../tests/test_lanepack_tpu.py)）：

| 模块文件 | 核心导出接口 | 功能覆盖与实测验证 |
|---|---|---|
| [`src/lanepack/f12.py`](../src/lanepack/f12.py) | `encode_f12_cpu`, `decode_f12_cpu`, `encode_f12_k_grouped`, `encode_f12_v4_vechash`, `build_vechash_online_encoder` | 默认 28-op 比特对齐 `F12 v2`（兼顾 v1 / `0x70 Z0`）、K-grouped 图着色 CSR、1-Slot `VecHash` 编码、`VecHash` 片上在线编码器（全 65,536 BF16 位模式穷举 PASS） |
| [`src/lanepack/hz.py`](../src/lanepack/hz.py) | `encode_hz_cpu`, `decode_hz_cpu`, `encode_hz224_tpu_shard`, `build_hz224_decoder_tpu`, `build_hz_online_encoder_tpu`, `verify_hz_online_roundtrip` | `HZ24`/`HZ224` Dense 与 Zero-Mantissa Omission 编解码（`uint8` `1 B/lane` `e0`）、Megacore 2-TC **TPU Pallas 稠密 & ZMO 解码器**（`67–98 GB/s/chip`）与全 `[0..255]` 溢出安全 1,024 流在线编码器（SHA-256 PASS） |
| [`src/lanepack/gemm.py`](../src/lanepack/gemm.py) | `encode_fused_mlp_layer`, `stack_f12_weights`, `build_fused_mlp_kernel` | 持久化单核融合 `RMSNorm + Gate/Up + GeGLU + Down`（支持 `v3` CSR 与 `v4` `InReg VecHash` + 自动零溢出 `VMEM-Acc`，`max\|v4-Hand\| = 0.0e+00` PASS） |
| [`src/lanepack/kv.py`](../src/lanepack/kv.py) | `pack_kv_base_exps`, `build_online_kv_compressor/decompressor`, `build_vechash_kv_v2_compressor/decompressor`, `build_lanepack_flash_decode[_v2][_d512]`, `SafeCompressedKVv2`, `compress_kv_v2_safe`, `decompress_kv_v2_safe`, `flash_decode_v2_safe` | v1/v2 片上在线无损 KV（v2 达 `157–192 GB/s`）+ 双 MXU `D=128/512` 融合 FlashDecode（动态 HBM `bp_kv` 0 重编译、SMEM 溢出安全截断 + 确定性扩容重压与原始 BF16 无损回退、`return_lse=True`） |

---

## 第 5 章 真实 TPU v4-8 全量硅片评测、生产加固与诚实归因（`Exp 1` – `Exp 13b`）

所有实验均在 TPU v4-8 主机上执行，并严格标注实际参与计算的硬件范围（单 TensorCore / 单芯片 2-TC Megacore / 4 芯片）与负载来源（合成维度 vs 真实权重）。开源复现基准默认记录 P50/P95 延迟及 `jax`/`jaxlib`/`libtpu` 版本，并按 Codec 比特级、Kernel 比特级与模型级三层口径分别验证正确性。

### 5.1 底层微架构、裸汇编编解码吞吐与静态发射模型校验（`Exp 2, 5, 7A, 8, 10d-B, 10e, 12a`，单 TensorCore）

表 5.1 汇总了全部 8 套手写裸机 VPU 编解码内核（含针对 GPU `NyoomFloat12` 连续 96-bit 布局的 TPU v4 消融）在真实单 TensorCore 上通过 `KernelClock` LCC 测得的稳态周期，并与静态发射模型逐一对照（复现脚本：[`benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py`](../benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py)，详细说明见 [`benchmarks/microarch/README.md`](../benchmarks/microarch/README.md)）：

| 裸机编解码内核（全部 `EXACT=True` 比特校验通过） | VALU（移位）/ 常量 VREG | `KernelClock` LCC 实测 | 静态模型预测 | 误差 (`Delta`) | 等效双 TC 吞吐 | 相对对比 / 预算定位 |
|---|---|---:|---:|---:|---:|---|
| 连续 96-bit `NF12` 风格（39-op + 乒乓，不含异常值回查） | `39 (12)` / `7` | `5.00 cyc/VREG` | `5.00 cyc` | `+0.00` | `1,720.3 GB/s` | 逼近 `5.3 cyc` HBM 预算，无融合余量 |
| `LanePack-F12 v1`（纵向 32-op + `vld/vst` 乒乓） | `32 (8)` / `4` | `4.00 cyc/VREG` | `4.00 cyc` | `+0.00` | `2,150.4 GB/s` | 较连续 `NF12` 风格快 `1.25×` |
| **`LanePack-F12 v2`（纵向 28-op 比特对齐 + 乒乓）** | **`28 (8)` / `5`** | **`3.50 cyc/VREG`** | **`3.50 cyc`** | **`+0.00`** | **`2,457.6 GB/s`** | **较连续 `NF12` 快 `1.43×`，较 v1 快 `1.14×`** |
| **`LanePack-F12 v2` 在线编码（29-op 比特对齐 + 乒乓）** | `29 (8)` / `8` | **`3.75 cyc/VREG`** | **`3.75 cyc`** | **`+0.00`** | **`2,293.8 GB/s`** | 较 `Exp 7A` v1 (`4.14`) 提速 `+10.4%` |
| **`LanePack-F12 Z0`（12-op `0x70` 无分支零值，24 束）** | `48 (12)` / `4` | **`6.00 cyc/VREG`** | **`6.00 cyc`** | **`+0.00`** | **`1,433.6 GB/s`** | Audio FFN 0 异常值（Pallas 实测 `6.02 cyc`） |
| `Radix-11 v2`（`vcvt T=0xffffffff` + 比特对齐 SM） | `71 (24)` / `8` | **`9.00 cyc/VREG`** | **`9.00 cyc`** | **`+0.00`** | `955.7 GB/s` | 超出 `5.3 cyc` HBM 预算 `1.70×` |
| **`LanePack-HZ24 v2`（零停顿 IAR + 16 行统一 L0）** | `70/VREG` | **`39.00 cyc/VREG`** | **`39.00 cyc`** | **`+0.00`** | **`220.6 GB/s`** | 较 `Exp 10d-B` (`50.0`) 提速 `+28.2%` |
| **`LanePack-HZ224 v2`（16 行统一 L1 单次补水 + 零停顿）** | `119/VREG` | **`62.00 cyc/VREG`** | **`62.00 cyc`** | **`+0.00`** | **`138.7 GB/s`** | 较 `Exp 10d-B` (`76.0`) 提速 `+22.6%` |

**128 MiB Shared `CMEM` 流式实测（`Exp 12a Part 4`）**：
- `CMEM → VMEM DMA`：`128 KiB` Raw 耗时 `377` cyc vs `96 KiB` F12 耗时 `361` cyc；`256 KiB` Raw 耗时 `441` cyc vs `192 KiB` F12 耗时 `409` cyc，斜率严格 **`0.500 cyc/KiB`（`2,150 GB/s/TC = 4,301 GB/s/chip`）**。
- **异步重叠流式解包（`256 KiB` 等价 BF16 = 64 VREG）**：纯 `CMEM → VMEM` DMA（192 KiB）耗时 `409` cyc，纯 `LanePack-F12 v2` VPU 解包耗时 `237` cyc，串行共需 `633` cyc；**异步重叠执行仅需 `411` cyc**（节省 `222` 周期，`99.1%` 解包延迟完全隐藏），使 128 MiB CMEM 等效无损容纳 **`170.7 MiB`** BF16 权重。
- 对比直接加载指令 `cld.8x128 crf, [cmem]`（`D=4` 流水 48 次加载耗时 `557` cyc，`11.33 cyc/load`），`CMEM → VMEM DMA` 分级传输即便在 `192 KiB` 小块上也快 **`1.36×`**，在 `>= 1 MiB` 突发上优势逼近 `5.6×`。

### 5.2 有效权重带宽扩展、合成 14B/27B/70B 维度消融与 `tpuasm` 寄存器溢出取证（`Exp 4, 6, 11a, 11c, 12b, 12c, 13a`，单芯片 2-TC Megacore）

#### （1）真实 Gemma 4 E2B 大矩阵与全 35 层融合 MLP（`Exp 4, 6, 11a`）

| 测试场景 | 原始 → 压缩体积 | 有效带宽（`LanePack-GEMM`） | 相对 Native XLA 加速 | 数值 / 比特验证 |
|---|---:|---:|---:|---|
| 262k LM Head (`[16, 1536] × [1536, 262144]`, `Exp 4`) | `768.0 → 576.3 MiB` (`-24.95%`) | **`1,118.0 GB/s`** | **`1.176×`** mod / **`1.103×`** wall | `max\|diff\| = 0.0` |
| VP4 切分 LM Head (`192 MiB`, `Exp 6`) | `192.0 → 144.1 MiB` | **`1,129.5 GB/s`** | **`1.144×`** op / `1.075×` wall | `SHA-256` 一致 |
| 单层 MLP L15–16 (`144 MiB`, `Exp 6`) | `144.0 → 108.1 MiB` | **`1,088.3 GB/s`** | **`1.113×`** op / `1.030×` wall | `SHA-256` 一致 |
| 隔离全 35 层 `RMSNorm + MLP` (`B=32 / B=64`, `Exp 11a`) | `-24.95%` | — | **`1.135×` / `1.154×`** | `relL2 < 1e-4` |
| Gemma 4 E2B 完整 35 层 `decode_step` (`B=64` C2 / C3) | `-1.1 / -2.0 GiB` | — | **`1.060×` / `1.037×`** | `top1 = 64/64` |
| Gemma 4 E2B 完整 `generate(256)` (`B=32 / B=64` C2) | `-1.1 GiB` | — | `0.968×` / `0.978×` | `while_loop` 边界制约 |

#### （2）14B / 27B / 70B 多层稳态扩展、`tpuasm` 零溢出取证与离群率交叉

**① `tpuasm` 反汇编寄存器溢出取证（14B 8 层，`Exp 12b`）：**

| 架构与批大小（`14B 8L`, `d=4096, ff=16384`） | 静态 VLIW 指令束 | 静态 `vld` | 静态 `vst` | `vmatpush` / `vmatmul` / `vpop` | 实测耗时 | 有效带宽 | 相对 Native XLA |
|---|---:|---:|---:|---|---:|---:|---:|
| `Arch0`（`Exp 11c` `8p RegAcc`）`M=16` | `4,547` | `1,256` | `781` | `512 / 64 / 154` | `2.871 ms` | `1,121.8 GB/s` | `1.263×` |
| **`Arch2`（`8p VMEM-Acc ZeroSpill`）`M=16`** | `4,923` | `1,377` | `887` | `512 / 64 / 154` | **`2.852 ms`** | **`1,129.3 GB/s`** | **`1.272×`** |
| `Arch0`（`Exp 11c` `8p RegAcc`）`M=32` | `6,118` | `1,907` | `1,186` | `512 / 128 / 308` | `3.356 ms` | `959.9 GB/s` | `1.079×` |
| **`Arch2`（`8p VMEM-Acc ZeroSpill`）`M=32`** | **`5,930` (`-188`)** | **`1,744` (`-163`)** | **`1,128` (`-58`)** | `512 / 128 / 308` | **`3.239 ms`** | **`994.5 GB/s`** | **`1.118×` (`+3.6%`)** |
| `Arch0`（`Exp 11c` `8p RegAcc`）`M=64` | `8,598` | `2,969` | `1,973` | `512 / 256 / 616` | `3.873 ms` | `831.7 GB/s` | `1.007×` |
| **`Arch2`（`8p VMEM-Acc ZeroSpill`）`M=64`** | **`7,829` (`-769`)** | **`2,489` (`-480`)** | **`1,600` (`-373`)** | `512 / 256 / 616` | **`3.556 ms`** | **`906.0 GB/s`** | **`1.097×` (`+8.9%`)** |
| `Arch1`（`4-MXU BigK RegAcc`）`M=16/32/64` | `3,495 / 4,135 / 5,504` | `894 / 1,212 / 1,901` | `515 / 663 / 1,011` | `256 / 32..128 / 86..344` | `3.263 / 3.961 / 4.553 ms` | `987 / 813 / 707 GB/s` | `1.112× / 0.914× / 0.857×` |

**② `Exp 12c`：比特对齐 `LanePack-F12 v2`（28-op）与 `Arch4` K-Blocked 寄存器常驻联合实测**：
将 `Exp 12a` 的 28-op 比特对齐打包直接部署进 Mosaic `LanePack-GEMM`（反汇编实测位运算指令从 `4,100` 精准降至 `3,588` 条 = `-12.5%`，14B `M=32` 总指令束由 `5,949` 降至 `5,651`）：

| 模型规模（`-24.96%` 显存） | `M=16` (`B=64`) `Arch2-v2` | `M=32` (`B=128`) `Arch2-v1` → **`Arch2-v2` (`F12 v2`)** | `M=64` (`B=256`) `Arch2-v1` → **`Arch2-v2` / `Arch4-v2`** | 相对 `Exp 11c/12b Arch0` 累积净提升 |
|---|---|---|---|---|
| **14B（8L `3.22→2.42 GB`）** | **`1.264×`** (`1,135 GB/s`) | `1.107×` → **`1.177×` (`1,057 GB/s`)** | `1.074×` → **`1.134×` / `1.137×` (`942 GB/s`)** | `M=32: +9.1%` / **`M=64: +12.9%`** |
| **27B（8L `6.04→4.53 GB`）** | **`1.249×`** (`1,212 GB/s`) | `1.067×` → **`1.135×` (`1,102 GB/s`)** | `0.955×` → **`1.009×` (`975 GB/s`)** / `0.985×` | `M=32: +9.3%` / **`M=64: +12.7%`** |
| **70B（4L `5.64→4.23 GB`）** | **`1.230×`** (`1,201 GB/s`) | `1.068×` → **`1.135×` (`1,108 GB/s`)** | `0.957×` → **`1.011×` / `1.014×` (`990 GB/s`)** | `M=32: +9.7%` / **`M=64: +13.7%`** |

**③ `Exp 13a` 与开源四路径复测：合成 14B/27B/70B 维度、零转置 `Unpack+GEMM`、布局消融与离群率交叉**（复现脚本：[`benchmarks/bench_gemm_4path.py`](../benchmarks/bench_gemm_4path.py)，单芯片 2-TC Megacore，`jax=0.11.1, libtpu=0.0.46`）：
对标同等 2-TC 分块与 FP32 GeGLU 的手写非压缩 BF16 Pallas 持久化 MLP，并在直接参与计时的完整多层堆叠函数上校验正确性：`v3`、`v4` 与零转置两阶段基线 **`Unpack-to-HBM + Hand-Pallas GEMM`** 均满足 **`max|diff vs Hand-Pallas| = 0.0e+00`**（相对 XLA Native 的 `relL2 ≈ 3.3×10^-3–7.5×10^-3` 源于不同累加顺序下的 BF16 舍入）。以下汇总最新复测的 P50 耗时、Effective Weight Bandwidth（估算物理压缩权重读流 = `EffBW × 0.7891`）及 `--ablate-layout` / `--sweep-outliers` 消融（完整 P50/P95 见 [`benchmarks/README.md`](../benchmarks/README.md)）：

| 合成维度与离群对率（单芯片 2-TC，全部 `max\|v4-Hand\| = 0.0e+00`） | `VecHash` 命中 | `M=16` `v4`（vs XLA / vs Hand / vs Unpack+GEMM） | `M=32` `v3 → v4`（`v4/v3`） | `M=64` `v3 → v4`（`v4/v3`） | Eff. BW（估算物理读）@ `M=16` |
|---|---:|---|---|---|---|
| **合成 14B 维度 `0.03%`**（8L `3.22 → 2.54 GB`） | `99.47%` | **`2.953 ms`**（`1.157×` / `1.219×` / `3.21×`） | `3.419 → 3.018 ms`（**`1.133×`**） | `3.770 → 3.351 ms`（**`1.125×`**） | `1,090.7 GB/s`（`~861 GB/s`） |
| **合成 27B 维度 `0.03%`**（8L `6.04 → 4.77 GB`） | `99.39%` | **`5.260 ms`**（`1.176×` / `1.230×` / `3.33×`） | `6.175 → 5.414 ms`（**`1.141×`**） | `6.831 → 6.036 ms`（**`1.132×`**） | `1,148.2 GB/s`（`~906 GB/s`） |
| **合成 70B 维度 `0.03%`**（4L `5.64 → 4.45 GB`） | `99.42%` | **`4.884 ms`**（`1.177×` / `1.242×` / `3.35×`） | `5.736 → 5.022 ms`（**`1.142×`**） | `6.332 → 5.584 ms`（**`1.134×`**） | `1,154.1 GB/s`（`~911 GB/s`） |
| **合成 14B 布局消融（`--ablate-layout`）** | `99.47%` | `v1(32op+CSR) 3.006` → `v3(28op+CSR) 2.888`（`-3.9%`） | `3.595 → 3.422 → 3.020 ms`（布局 `-4.8%`，VecHash `-11.7%`） | `3.937 → 3.775 → 3.349 ms`（布局 `-4.1%`，VecHash `-11.3%`） | 隔离 28-op 布局与 VecHash 各自贡献 |
| **合成 14B `0.15%`**（5× 离群率） | `96.04%` | `v3 6.982` → **`v4 2.950 ms`**（**`v4/v3 = 2.367×`**） | `7.526 → 3.214 ms`（**`v4/v3 = 2.342×`**） | — | `1,092.1 GB/s`（`~862 GB/s`） |
| **合成 14B `0.50%` / `1.00%`**（重尾极端边界） | `86.49%` / `74.93%` | `v3`: **SMEM OOM** / `v4`: `4.438` / `42.139 ms` | `v3`: **SMEM OOM** / `v4`: `5.048` / `42.709 ms` | — | 标定 1-Slot VecHash 重尾拐点 |

### 5.3 `<75%` 零查表分层算法：跨模态泛化与 4 芯片 PCIe / ICI 实测（`Exp 10a–10g`）

#### （1）代表性张量压缩率横向对比（稠密、多模态、剪枝与实时 KV，`Exp 10b, 10f`）

| 真实张量类别 | 零值模式 | `+0.0` 比例 | `LanePack-F12` | `DFloat11` 理论下界 | `LanePack-HZ224` 理想 | `LanePack-HZ224` 128-lane 对齐 |
|---|---|---:|---:|---:|---:|---:|
| Text LLM：`PLE` / `LM_Head` | Dense | `0.0%` | `75.04%` | `66.11%–66.13%` | `67.26%–67.33%` | **`67.46%–67.66%` (`1.48×`)** |
| Text LLM：Attn / MLP 各层 | Dense | `0.0%` | `75.05%–75.09%` | `66.26%–66.86%` | `67.67%–69.07%` | **`69.43%–72.15%` (`1.39×–1.44×`)** |
| Vision ViT MLP | `Dn+Z0` | `2.4%–2.5%` | `75.00%` (Z0) | `66.23%–66.51%` | `69.59%–71.02%` | **`72.40%–73.78%` (`1.36×–1.38×`)** |
| Audio Conformer FFN | `ZeroZ` | `38.7%–41.7%` | `75.00%` (Z0) | `59.51%–60.70%` | **`42.31%–43.57%`** | **`50.31%–50.74%` (`1.97×–1.99×`)** |
| 50% `2:4` 结构化剪枝 MLP | `ZeroZ` | `50.0%` | `75.00%` (Z0) | `62.21%` | **`39.13%`** | **`50.57%` (`1.977×`)** |
| 70% 非结构化剪枝 MLP | `ZeroZ` | `69.8%` | `75.00%` (Z0) | `57.09%` | **`27.64%`** | **`38.67%` (`2.586×`)** |
| 真实 Gemma 4 GSM8K KV Cache | Dense | `0.0%` | **`75.12%–75.27%`** | `66.76%–69.09%` | `69.14%–72.07%` | `74.91%–86.28%`（列偏斜） |

#### （2）真实 4 芯片 TPU v4-8 端到端 PCIe+解码与 1 GiB ICI `AllGather`（`Exp 7B, 10d, 10g`）

| 真实 4 芯片工作负载（全量 SHA-256 PASS） | `+0.0` 比例 | 仅压指数下界 `(8+H(E))/16` | `HZ224` 有效 / HBM 体积 | 4 芯 PCIe+解码 `F12-Z0` / `HZ224` | 4 芯 1 GiB ICI `AG` `F12-Z0` / `HZ224` | 纯 Pallas 片上解压 |
|---|---:|---:|---:|---:|---:|---:|
| 稠密 `LM_Head`（805 MB） | `0.0%` | `1.512×` (`66.13%`) | `71.06%` / `71.64%` | `1.523×` / **`1.876×`** | `1.317×` / **`1.389×`** | `120.3 GB/s/chip` |
| **Audio Conformer FFN**（1.07 GB，0 异常） | `39.4%` | `1.648×` (`60.68%`) | **`53.97%` / `55.62%`** | `1.357×` / **`1.767×`** | `1.321×` / **`1.818×`** | `53.7 GB/s/chip` |
| **50% `2:4` 剪枝 MLP**（1.07 GB，0 异常，`sm_span=0`） | `50.0%` | `1.606×` (`62.26%`) | **`46.15%` / `48.00%`** | `1.234×` / **`2.339×`** | `1.322×` / **`2.112×`** | **`100.8 GB/s/chip`** |
| **70% 非结构化剪枝 MLP**（1.07 GB，0 异常） | `69.9%` | `1.743×` (`57.37%`) | **`44.81%` / `48.31%`** | `1.346×` / **`2.083×`** | `1.321×` / **`2.169×`** | `50.8 GB/s/chip` |

**与稀疏 Bitmap 基线的客观对照（[`benchmarks/bench_hz_pcie_and_ici.py`](../benchmarks/bench_hz_pcie_and_ici.py)，536.9 MB / 4 芯片）**：零尾数省略利用的是条件联合熵 $H(E,S,M)=H(E)+H(S,M\mid E)$ 在零值占优时的下降，而非突破信息论极限。在开源基准中我们同时对比了无元数据理论基线 `Ideal_Bitmap+BF16 = (1+16(1-p0))/16` 与 `Ideal_Bitmap+F12 = (1+12(1-p0))/16`：在 `0%–50%` 稀疏度下，`HZ224`（`71.4% / 55.3% / 42.7%`）显著优于 `Ideal_Bitmap+BF16`（`106.3% / 66.9% / 56.3%`），并在 `50% 2:4` 结构化剪枝下略优于 `Ideal_Bitmap+F12`（`42.66%` vs `43.75%`，且因 `sm_span=0` 实现 `85.7–100.8 GB/s/chip` 纯 Pallas 解码）；而在 `70%` 非结构化剪枝下，理想 `Bitmap+F12`（`28.75%`）在纯压缩率上低于 `HZ224`（`37.13%`），此时 `HZ224` 的实用价值主要体现在无需维护额外稀疏索引格式即可用统一零查表 SIMD 解码器覆盖稠密与稀疏张量（4 芯 PCIe+解码 `2.13×–2.76×`，4 芯 ICI `1.75×–2.51×`）。

### 5.4 长上下文（`8k–32k`）在线无损 KV 与融合 FlashDecode：从 `Exp 11b` (v1) 到 `Exp 12d` (v2 全面反超)

`Exp 11b` 初版 `LanePack-KV v1`（[`src/lanepack/kv.py`](../src/lanepack/kv.py)）已验证 `-24.6%` 显存与相对带掩码自回归 XLA 注意力 `1.97×–2.35×` 提速，但在对照手写原生非压缩 BF16 FlashDecode 时停留在 `0.69×–0.86×`，且在线编码速率受每 16 KiB 块 `jnp.min` 标量停顿限制为 `27–32 GB/s`。

`Exp 12d`（开源复现脚本 [`benchmarks/bench_kv_attention_4path.py`](../benchmarks/bench_kv_attention_4path.py)）提出 **双槽 `(16, 128)` 寄存器内 `VecHash` 补丁 + 28-op 比特对齐 `LanePack-F12 v2`**：将 4 张 8-bit `h_loc` 索引表打包进单个 `(16, 128)` `uint32`（`8 KiB`）加 4 张 `h_val` 值表（`32 KiB`，合计 `40 KiB / 1 MiB = +3.9%` 元数据），编码端每 `512 KiB` 仅做 1 次标量溢出检查，解码端直接在寄存器中用 `veq + vsel`（`1 cyc/VREG`）原位修补 `99.94%` 异常值（`1.07 GB` 仅 `143–147` 个三重碰撞回退 CSR），彻底根除 VMEM 读改写补丁循环。在严格同等 1-归约 Softmax 手写原生 FlashDecode 对照下（全部 100% `EXACT=True` 且注意力输出严格 `diff = 0.0e+00`）：

| 几何与上下文长度 | 原始 KV → `KV v2` 体积 | 在线编码 `v1 → v2`（提速） | 手写原生 FlashDec | `LanePack-Attn v1` | **`LanePack-Attn v2`（vs 手写原生 / vs v1）** |
|---|---:|---:|---:|---:|---:|
| `D=128` `P=8,192` | `268.4 → 212.0 MB` (`78.98%`) | `27.0 →` **`157.4 GB/s`** (`5.83×`) | `0.487 ms` (`552 GB/s`) | `0.671 ms` (`0.726×`) | **`0.444 ms`（`1.097×` vs Hand / `1.510×` vs v1）** |
| `D=128` `P=16,384` | `536.9 → 423.8 MB` (`78.94%`) | `27.6 →` **`175.6 GB/s`** (`6.36×`) | `0.822 ms` (`654 GB/s`) | `1.173 ms` (`0.701×`) | **`0.712 ms`（`1.153×` vs Hand / `1.646×` vs v1）** |
| **`D=128` `P=32,768`** | **`1,073.7 → 847.4 MB` (`-21.1%`)** | `27.9 →` **`191.9 GB/s` (`6.87×`)** | `1.479 ms` (`726 GB/s`) | `2.135 ms` (`0.693×`) | **`1.232 ms`（`1.200×` vs Hand / `1.733×` vs v1）** |
| **Gemma 4 `D=512` `P=32,768`** | **`1,073.7 → 847.4 MB` (`-21.1%`)** | `28.0 →` **`191.6 GB/s` (`6.84×`)** | `1.479 ms` (`726 GB/s`) | `2.111 ms` (`0.700×`) | **`1.260 ms`（`1.174×` vs Hand / `1.676×` vs v1）** |

**对比 XLA 口径区分与在线压缩盈亏平衡分析（[`bench_kv_attention_4path.py`](../benchmarks/bench_kv_attention_4path.py)，单芯片 2-TC，合成 KV）**：在无掩码连续 16-Q/head `einsum` 四路径隔离基准中，`D=128, P=32k` 相对 XLA 提速 **`1.31×`**（`1.621 → 1.236 ms`）、相对手写非压缩 FlashDecode 提速 **`1.198×`**（`1.481 → 1.236 ms`，EffBW `868.5 GB/s` / 估算物理流 `685.5 GB/s`）、相对 `Dec+XLA` 提速 **`5.55×`**；`D=512, P=32k` 相对手写 FlashDecode 提速 **`1.170×`**（`1.483 → 1.267 ms`）、相对 `Dec+XLA` 提速 **`7.78×`**，对照无掩码 `einsum` XLA 为 `0.96×`。按盈亏平衡公式 $N_{\text{be}} = \lceil T_{\text{encode}} / (T_{\text{baseline}} - T_{\text{lanepack}}) \rceil$ 计算，单次在线 KV 压缩耗时（`1.71–5.58 ms`）在 **`23–39` 个解码步**（vs Hand-FD）或 **`11–15` 步**（vs XLA，`D=128 8k/32k`）后即可回本；短生成且 HBM 充裕的请求无需强制在线压缩。

### 5.5 真实 4 芯片 Gemma 4 E2B GRPO 闭环、诚实归因与容量悬崖实测（`Exp 9d–9g`）

所有实验遵循标准 4 阶段 GRPO 协议（`P=512, N=256, top_k=0, beta=0.04`, GSM8K seed 0），全量配置均通过 `max|ref_logp_diff| = 0.000000e+00` 校验：

| 实验场景与模式 | `C0` Native 540-leaf | `C1` 流式原生桶（100% 对照） | `C2` 流式 `F12` | `C3` 常驻 `HZ224` (`1.54 GiB`) | `C4` 常驻 `F12` (`1.63 GiB`) | `C5` 常驻 Raw (`2.16 GiB`) | 归因与系统结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| `full-text` `B=32` `remat=False` (`Exp 9d`) | `5.844 s` | `3.392 s` (`1.723×`) | **`3.037 s`** (`1.924×`) | OOM | OOM | OOM | 分桶贡献 `1.723×`，压缩净贡献 **`1.117×`**（ref 阶段 `2.086×`） |
| `full-text` `B=32` `remat=True` + 2-Stage `reshard` (`Exp 9g`) | `6.792 s` | `3.645 s` (`1.863×`) | — | **`2.983 s`** (`tr=0`) | **`2.961 s`** (`tr=0`) | `2.978 s` | 2-Stage `reshard` 降峰 `3.33 GiB`，打通常驻闭环（`2.294×` vs Native） |
| `full-core` `B=32` `remat=False` (`Exp 9f`) | `5.102 s` | `3.163 s` (`1.613×`) | `2.942 s` | **`2.608 s`** (`tr=0`) | **`2.584 s`** (`tr=0`) | `2.573 s` | 全部可常驻，`B=32` 吞吐 `12.44 seq/s` |
| **`full-core` `B=48` (`12/chip`)** (`Exp 9g`) | `8.237 s` | `3.704 s` | — | **`3.033 s`** (`tr=0`) | **`3.009 s`** (`tr=0`) | **OOM** (`20.99G/20.78G`) | **容量悬崖实测**：相对最强可行未压缩净提速 **`1.231×`**（`2.737×` vs Native） |
| **`full-core` `B=56` (`14/chip`)** (`Exp 9g`) | `7.762 s` | `3.899 s` | — | **`3.266 s`** (`tr=0`) | **`3.244 s`** (`tr=0`) | **OOM** (`20.89G/20.78G`) | **容量悬崖实测**：净提速 **`1.202×`**（`2.392×` vs Native），常驻吞吐 **`+38.8%`**（`17.26 seq/s`） |
| `full-core` `B=64` (`16/chip`) (`Exp 9f`) | `6.190 s` | `4.345 s` | **`3.896 s`** (`1.589×`) | OOM（仅差 `92.9 MiB`） | OOM（差 `190.9 MiB`） | OOM（差 `~470 MiB`） | 仅流式可行，`F12` 相对连续原生桶净提速 **`1.115×`** |

此外，在 8.62 GiB 全模型 100% 片上零 CPU 在线压缩 `reshard_for_rollout`（`Exp 9e`）中，`VecHash` 将总耗时从 `Exp 9b` 的 `229.8 ms` 压缩至 **`122.19 ms`**（与 Native `116.67 ms` 基本持平，4.70 GB PLE 仅差 `0.22 ms`），同时每芯片释放 **`1.909 GiB`** HBM。

### 5.6 官方 `google/gemma-4-E2B-it` 全 35 层真实权重端到端无损自回归解码（`Exp 13b`）

为在完全真实的开源预训练模型权重、真实分词器与完整自回归生成闭环上检验端到端效果，`Exp 13b` 直接加载官方 9.6 GB `google/gemma-4-E2B-it` BF16 权重（35 层：15 层 `d=1536, ff=6144` + 20 层双宽 KV 共享 `d=1536, ff=12288`，28 层滑动 `D=256` + 7 层全局 `D=512` 注意力，262k 词表），将全部 35 层 MLP 替换为零填充 `LanePack-GEMM v4 (VecHash)`，并将全部 3 层非共享全局 `D=512` KV 缓存（Layer 4/9/14）以 `LanePack-KV v2` 100% 片上在线无损压缩、配合支持 `return_lse=True` 在线 Softmax 合并的 `LanePack-Attention v2 (D=512)` 接入完整自回归解码步：

1. **真实权重全 35 层审计**：35 层全部线性权重（`1.854 B` 参数）的 16 档窗口外元素离群率仅 `0.0146%`（精确 `±0.0` 仅 6 个）；35 层 MLP（`3,114.3 MB`）在 `v3` 下压至 **`2,337.7 MB` (`75.06%`)**、在 `v4 (VecHash)` 下压至 **`2,498.5 MB` (`80.23%`, 寄存器内命中 `98.77%`)**，`LanePack-HZ24 / HZ224` 压至 **`71.22% / 69.31%`**，全部 `bit_errs = 0`。
2. **真实全局 `D=512` KV 激活审计与 32 步自回归零漂移**：预填充产生的真实 Layer 4 / 9 / 14 全局 `D=512` KV 激活指数熵为 `2.56–2.84 bit`、离群率仅 `0.015%–0.044%`，`LanePack-KV v2` 压缩至 **`79.00%–79.02%`**（`bit_errs = 0`）；全 35 层 262k 词表 logits 隔离对照手写非压缩 FlashDecode `D=512` 误差严格 **`max|logit diff| = 0.0e+00`**；在真实数学与体系结构提示上执行 `B=16` × `32` 步自由自回归解码（`512` 个生成 token），与官方未修改 BF16 模型实现 **`512/512 (100.00%)` 贪婪解码逐 token 完全一致**，32 步平均 `KL = 1.36×10^-4`。
3. **完整 35 层端到端单步延迟（TPOT）与活跃 HBM 节省（单芯片 TPU v4）**：

| 批大小与上下文长度 | 活跃 HBM（MLP+KV）Raw → `LanePack` | 官方未修改 XLA | 强手写非压缩 FlashDecode | **全栈无损 `LanePack`（吞吐 / vs 手写非压缩）** |
|---|---:|---:|---:|---:|
| `B=16, P=4,096` | `3,516.9 → 2,816.2 MB` (`80.08%`, `-700.7 MB`) | `7.20 ms` (`1.07×`) | `6.76 ms` | **`6.71 ms`（`2,386 tok/s`, `1.008×`）** |
| `B=16, P=8,192` | `3,919.6 → 3,133.9 MB` (`79.96%`, `-785.6 MB`) | `9.47 ms` (`1.23×`) | `8.07 ms` | **`7.68 ms`（`2,084 tok/s`, `1.051×`）** |
| `B=16, P=16,384` | `4,724.9 → 3,769.4 MB` (`79.78%`, `-955.5 MB`) | `12.99 ms` (`1.31×`) | `10.26 ms` | **`9.92 ms`（`1,612 tok/s`, `1.034×`）** |
| `B=16, P=32,768` | `6,335.5 → 5,040.4 MB` (`79.56%`, `-1,295.1 MB`) | `19.82 ms` (`1.44×`) | `15.07 ms` | **`13.76 ms`（`1,163 tok/s`, `1.095×`）** |
| `B=32, P=8,192` | `4,724.9 → 3,769.4 MB` (`79.78%`, `-955.5 MB`) | `13.62 ms` (`1.27×`) | `11.29 ms` | **`10.75 ms`（`2,978 tok/s`, `1.050×`）** |
| `B=32, P=16,384` | `6,335.5 → 5,040.4 MB` (`79.56%`, `-1,295.1 MB`) | `20.27 ms` (`1.38×`) | `15.62 ms` | **`14.65 ms`（`2,185 tok/s`, `1.066×`）** |
| **`B=32, P=32,768`** | **`9,556.7 → 7,582.3 MB` (`79.34%`, `-1,974.4 MB`)** | `N/A` (HBM 紧张) | `25.24 ms` | **`22.27 ms`（`1,437 tok/s`, `1.133×`）** |

### 5.7 生产级安全加固与开源四路径公平基准复现

在公开仓库 [`LanePack-TPU`](../README.md) 发布过程中，针对独立代码审计指出的内存边界安全、JIT 重编译、元数据核算与可复现基线问题，我们在 [`src/lanepack/`](../src/lanepack/) 与 [`benchmarks/`](../benchmarks/README.md) 中完成了全套生产级加固并在真实 4 芯片 TPU v4-8 上复测验证：

1. **SMEM 越界安全、显式溢出标志位与确定性无损回退（[`src/lanepack/kv.py`](../src/lanepack/kv.py)）**：在开启 `disable_bounds_checks=True` 的全部 v1/v2 压缩器与 6 个解码/注意力消费内核中，对 `off_meta` 写入与读取两端统一执行 `jnp.minimum(..., max_out_pad / max_ovf_pad)` 截断并为 v1 `ul_s` 补齐 `nu < 128` 保护；同时提供高层安全无损接口 **`SafeCompressedKVv2` / `compress_kv_v2_safe` / `decompress_kv_v2_safe` / `flash_decode_v2_safe`**，当溢出标志位非零时自动扩容重压或回退保留原始 BF16（`fallback_to_raw=False` 时抛出 `RuntimeError`），在 [`tests/test_lanepack_tpu.py`](../tests/test_lanepack_tpu.py) 中验证了中等溢出自动重压（`480` 碰撞、`retries=1`、`bit_errs=0`）、极端 `15,360` 碰撞自动回退（`fb_bit_errs=0`、`fb_attn_err=1.22e-4`）以及严格 `fail_closed=True`。
2. **动态 HBM `bp_kv` 零重编译（[`src/lanepack/kv.py`](../src/lanepack/kv.py)）**：将 `base_exp_k` / `base_exp_v` 从 Python 编译期常量重构为 HBM 驻留张量 `bp_kv = pack_kv_base_exps(...)`，消除多 Transformer 层与动态校准导致的 JIT 重编译开销（在实测中实现 0 重编译且零性能回归）。
3. **`HZ` 字节口径、向量化全 `[0..255]` 直方图与 TPU 稠密/ZMO 解码器合入（[`src/lanepack/hz.py`](../src/lanepack/hz.py)）**：将 `HZEncodedTensor.e0` 收敛为 `uint8`（`1 B/lane`）并改用 `.nbytes` 严格核算；将在线编码器从硬编码 `[96, 135]` 窗口升级为**向量化全 `[0..255]` 直方图搜索**（规避 TPU 上 `jnp.bincount` 标量散射降速，将 1,024 流 TPU 在线编码吞吐推升至 **`49.8 GB/s` [`HZ24`] / `44.3 GB/s` [`HZ224`]**，通过 `2^60` 偏移尺度真机回归）及最坏情况防溢出默认缓冲；将 Megacore 2-TC `HZ224` 稠密与三层零尾数省略 TPU Pallas 解码器正式合入核心库。
4. **全 65,536 种 BF16 位模式穷举、四路径基准修复与消融复现**：[`tests/test_lanepack_cpu.py`](../tests/test_lanepack_cpu.py) 覆盖全部 `0x0000..0xFFFF`（含 `±0.0`、Subnormal、`±Inf`、`NaN`）逐比特还原；[`benchmarks/`](../benchmarks/README.md) 中五组脚本提供真实零转置 `Unpack-to-HBM + Hand-Pallas GEMM`（`diff=0.0`）、`--ablate-layout` 布局/VecHash 消融、`NF12` 风格连续 96-bit 裸机消融、KV 盈亏平衡步数、稀疏 Bitmap 基线与全量 P50/P95 波动统计。

---

## 第 6 章 已证伪路线、边界总结与 TPU v4 / Mosaic 工程避坑指南

### 6.1 已证伪或触顶的技术路线清单

客观记录失败与边界与记录成功同等重要。以下 10 条技术路线均已通过真实 TPU v4 硅片实验定性或定量证伪：

1. **1-pass 无损 `vmatpush.byte.8x128.s8`（`Exp 8b`）**：残差非零密度高达 `87.6%–89.0%`，无法无损表达 BF16，仅适合有损 W8A16。
2. **`IAR-11` 每 lane 逃逸流（`Exp 8b`）**：128-lane 偏斜后 MLP 仅压至 `73.65%`，含零 Audio 层反向膨胀至 `102.4%`。
3. **3-bit 指数窗口 + 8B CSR（`Exp 1, 10a`）**：均值 `53.6–72.9` 个异常值/VREG，补丁后体积 `74.1%–76.4%`，不如 4-bit 窗口。
4. **`ScatterZip-8/9/10/11/12` 配合 `vst.iar.msk`（`Exp 10b`）**：受 128-lane 最大异常值对齐限制，体积卡在 `72.5%–73.6%`，相对 12-bit 收益微弱。
5. **`Pair-7` / `Quad-12` 联合指数编码（`Exp 10a`）**：异常值放大 8 倍且受 IAR 查表制约，已被 `LanePack-HZ224` 全面超越。
6. **固定码长 `<12-bit` 混合基数 `Radix-11` 用于单芯片 HBM Decode GEMM（`Exp 10e, 12a`）**：即便采用 `vcvt(T=0xffffffff)` 精确截断与比特对齐 SM，仍需 **`9.00 cyc/VREG`（`955.7 GB/s/chip`，静态模型吻合 `+0.00`）**，仍高于 `5.3 cyc/VREG` HBM 屋顶 `1.70×`。
7. **非融合逐层 Pallas MLP 替换（`Exp 9c`）**：在小模型（`d_model=1536`）上打断 XLA `RMSNorm + GeGLU` 融合导致端到端 Rollout 降至 `0.85×–0.94×`；须改为 `LanePack-GEMM` 持久化单核融合（`Exp 11a`）。
8. **小模型 `lax.while_loop` 内跨层 Pallas 边界（`Exp 11a`）**：单步 `decode_step` 已达 `1.060×`，但 `d_model=1536` 在 `generate(256)` 内仍略逊 XLA 全图融合 `2%–3%`；大尺寸（14B/27B/70B）中计算/带宽占比高，稳定保持 `1.18×–1.25×`。
9. **`full-text` 下未拆分 `reshard` 导致 `remat=True` 仍无法常驻（`Exp 9f`）**：已通过 `Exp 9g` 的 2-Stage `reshard`（`-3.33 GiB` 峰值）彻底解决。
10. **初版 `LanePack-Attention v1` 基于 SMEM CSR 补丁难以反超手写原生 FlashDecode（`Exp 11b`）**：该瓶颈已在 `Exp 12d` 中通过双槽寄存器内 `VecHash` 补丁 + `F12 v2` 得到解决（相对手写原生提速 `1.198×` [`D=128`] 与 `1.170×` [`D=512`]，在线压缩达 `192 GB/s`）。

### 6.2 TPU v4 与 Mosaic Pallas 关键工程避坑清单

1. **`pl.loop` 寄存器归约不可用 Python `list.append`**：须使用嵌套元组或预分配 VMEM 数组（形状优先设为 `(n_panels, M, 128)` 连续布局，避免沿 minor 维切片引发 LSRAv2 别名分析编译爆炸）。
2. **多层堆叠评测须用 `jax.lax.fori_loop` 并显式传参**：Python `for i in range(n_layers)` 会展开多份独立 Pallas 内核，而在 `@jax.jit` 中闭包捕获大权重张量会迫使 XLA 序列化数 GB 常量导致编译时间暴涨。
3. **避免 VPU 内的细粒度标量同步**：每触发一次 `jnp.any(mask)` 回传标量核会引入 `~225 cycles` 停顿，必须改用 `VecHash` 向量化聚合。
4. **物理掩码寄存器仅 8 个（`vm0..vm7`）**：手写 `tpuasm` 绝对不可触碰 `vm8..vm31`，否则立即触发硬件 `RuntimeUnexpectedCoreHalt`。
5. **TPU v4 `vadd`/`vand` 与 `vshll`/`veq` 立即数槽位方向不同**：在 `tpuasm` 中 `vadd/vand` 的立即数在第一源操作数位置（`vadd dst, imm, src`），而 `vshll/vshrl/veq/vge` 的立即数在第二源操作数位置（`vshrl dst, src, imm`）。
6. **Tile 尺寸与 `VecHash` 头部摊薄**：`LanePack-GEMM v4` 推荐 `n_panels = 8`（`h_tile = 512, n_tile_dn = 1024`）与 `k_tile = 2048`/`2560`，`LanePack-KV v2` 推荐 `subs_per_chunk >= 4`（`2,048` tokens/chunk），以将 `VecHash` 固定头部摊薄至 `3.9%`（总体积 `~78.9%`）并打满 HBM DMA。
7. **临时目录与持久化环境分离**：容器主机上若开启 systemd `RemoveIPC=yes`，SSH 登出可能清理 `/dev/shm`；持久化 `tpuasm` / JAX 虚拟环境应部署于非临时磁盘目录。

---

## 第 7 章 结论与后续演进方向

LanePack 从 TPU v4 的真实硬件微架构出发，证明了无损 BF16 张量压缩在现代 AI 加速器上并非单一算法问题，而是横跨 **VLIW 指令集、物理寄存器文件、片上 SRAM/HBM/ICI/PCIe 带宽层级与系统显存调度** 的全栈协同问题。我们完成了从 ISA 反演、`LanePack-F12`/`HZ224` 双轨编解码器、零溢出 `LanePack-GEMM v3/v4`、在线无损 `LanePack-KV/Attention v2` 到真实 4 芯片 Gemma 4 E2B GRPO 与 35 层自回归解码闭环的完整验证，并将全部可复用模块与四路径公平基准沉淀于本仓库。

后续中长期工作建议沿三条清晰路径推进：
1. **跨节点低带宽 DCN 集群验证**：将 `Exp 12a` 零停顿 `vld.iar0/1` 的 `LanePack-HZ24 v2` / `HZ224 v2` 与 `VecHash` 在线编码接入多机 TPU 切片的数据并行与流水并行同步链路；
2. **新一代 TPU（v5e / v5p / v6e）跨代迁移评估**：在计算/带宽比更高、VREG 容量更大的平台上复测 `LanePack-GEMM v4`、`LanePack-Attention v2` 与端到端长上下文解码；
3. **生产服务引擎集成与多模型家族验证**：将 [`src/lanepack/`](../src/lanepack/) 接入支持 Paged KV Cache 与 Continuous Batching 的推理引擎（如 vLLM-TPU / JetStream），并在更多真实开源大模型家族及多芯片大模型推理场景上完成端到端实测。
