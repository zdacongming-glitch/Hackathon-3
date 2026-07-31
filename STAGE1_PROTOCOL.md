# Stage 1 协议：临界 Ising 掩码生成基线

> 日期：2026-07-31
> 研究状态：实现完成，先运行 smoke，再运行 RTX 4070 pilot
> 核心问题：模型在训练尺寸内能否同时恢复局部统计与长程两点关联，而不是只生成视觉上相似的纹理？

## 1. 本阶段的范围

Stage 1 固定二维方格 Ising 模型的精确临界点

$$
\beta_c=\frac{1}{2}\log(1+\sqrt{2}).
$$

训练窗口为 $W=32,48,64$。同一模型接受不同窗口尺寸，每个 microbatch 只包含一个 $W$，并通过近似相同的 token budget 设置 batch size：

| $W$ | batch size | 每个 microbatch 的 token 数 |
|---:|---:|---:|
| 32 | 4 | 4096 |
| 48 | 2 | 4608 |
| 64 | 1 | 4096 |

Stage 1 的正式门禁只针对这三个训练尺寸。$W=96,128$ 只做单次全 mask 前向传播的接口与显存探测；该探测不能证明尺度外推成功。真正的未见距离检验属于 Stage 2。

## 2. 无泄漏的数据划分

独立重复单位是 Monte Carlo run/chain，而不是单个 spin、crop 或同一父组态上的多个窗口。必须先划分父链，再裁 crop。

| split | Stage 0 来源 | chain | 父组态数 |
|:---|:---|:---|---:|
| train | `stage0_local` | 0, 1, 2 | $3\times256$ |
| validation | `stage0_local` | 3 | 256 |
| test | `stage0_l512_extension` | 0, 1, 2, 3 | $4\times512$ |

每个 source 的身份由 `(source_run, chain, Monte Carlo seed)` 共同确定。训练时可以从 train 父组态反复随机裁剪并做对称增强，但这些 crop 仍然只是技术重复。验证和测试对每个被选父组态只使用一个固定、可复现、非 wrapping 的 crop。

训练增强只使用零外场方格 Ising 的精确对称：

- 八种方格 $D_4$ 旋转或反射；
- 以概率 $1/2$ 做全局 spin flip；
- 不使用会破坏物理邻接关系的 patch shuffle 作为训练增强。

## 3. 模型

输入词表为三个 token：

- spin $-1\mapsto0$；
- spin $+1\mapsto1$；
- mask $\mapsto2$。

模型是 NanoGPT 风格的 pre-LayerNorm Transformer block，但有三个关键修改：

1. attention 是双向、非因果的，`is_causal=False`；
2. 不使用一维 raster absolute position，而是在 query/key 上施加 axial 2D RoPE；
3. 把当前 mask ratio 作为连续条件加入 residual stream。

2D RoPE 将每个 attention head 的通道一半分配给行坐标、一半分配给列坐标，因此 head dimension 必须能被 4 整除。模型没有 learned absolute-position table，也没有代码层面的最大窗口表。

RTX 4070 基线配置为：

| 参数 | 值 |
|:---|---:|
| Transformer blocks | 4 |
| attention heads | 4 |
| embedding dimension | 64 |
| MLP ratio | 4 |
| dropout | 0.05 |
| 参数精度 | BF16 autocast |

## 4. 训练目标与采样器

代码保留原始 Stage 1 目标作为对照，并增加 reference-aligned absorbing diffusion 目标。令 $N=W^2$，$M_i$ 表示位置 $i$ 是否被 mask，$K=\sum_iM_i$，$\ell_i=-\log p_\theta(x_i\mid x_t,t)$。

原始 masked-mean 目标为：

$$
\mathcal L_{\mathrm{masked}}
=
\frac{1}{K}\sum_{i=1}^{N}M_i\ell_i.
$$

reference-aligned 目标先抽取 $t\sim U(t_{\min},t_{\max})$，再令 $M_i\sim\operatorname{Bernoulli}(t)$，并使用 fixed-$N$、$1/t$ 加权：

$$
\mathcal L_{\mathrm{NELBO}}
=
\frac{1}{N}\sum_{i=1}^{N}\frac{M_i}{t}\ell_i.
$$

reference-aligned 配置使用 $t_{\min}=0.2$、$t_{\max}=1$，不额外混入全 mask 样本，也不强制修正空 mask；模型条件变量使用 sampled $t$，日志同时保存 realized $K/N$。验证对同一组 clean crops 取固定 $t$ 网格的笛卡尔积。主指标 `val_nelbo` 与训练目标完全一致，是 direct fixed-$N$、$1/t$ 估计量；另以 `val_upstream_grid_nelbo` 报告各 $t$ 上 pooled masked CE 的平均值，作为复现上游验证汇总方式的审计量，并同时报告 masked CE 与 accuracy。严格 Bernoulli corruption 偶尔产生的空 mask 样本不进入 masked-mean 辅助指标，但在 fixed-$N$ NELBO 中按零贡献保留。

代码提供两个采样器：

1. `maskgit`：按 confidence 与 Gumbel ranking 选择要揭示的位置，并用 cosine schedule 减少剩余 mask；
2. `absorbing_diffusion`：使用与 forward corruption 对应的随机反向核。

对后一种采样器，若当前时间为 $t$、下一时间为 $s<t$，每个仍为 mask 的格点独立以如下概率被揭示：

$$
P(\mathrm{reveal})=1-\frac{s}{t}.
$$

被揭示值从模型的 clean-token posterior 中抽取，已揭示位置保持不变。absorbing-state reverse 本来就是单调 unmask，因此“不 remask”本身不是错误；两种采样器的关键区别是 schedule-derived Bernoulli reveal 与 confidence top-k。该 sampler 只允许与 sampled-$t$ 条件化模型配合，避免把 schedule time 错当成 realized mask fraction 输入模型。

## 5. 物理评估

crop 和生成样本都是开放窗口，因此主分析不能使用周期 wrapping。

### 5.1 开放边界能量

为了与 Stage 0 的能量数值尺度一致，分别平均水平与垂直开放键：

$$
e_{\mathrm{open}}
=-\operatorname{mean}_{i,j<W}(s_{i,j}s_{i,j+1})
-\operatorname{mean}_{i<W,j}(s_{i,j}s_{i+1,j}).
$$

全同向组态的能量为 $-2$，棋盘格组态为 $+2$。

### 5.2 磁化与 Binder 累积量

同时比较 signed magnetization、absolute magnetization 和

$$
U_4=1-\frac{\mathbb E[m^4]}{3\mathbb E[m^2]^2}.
$$

只看 raw $G(r)$ 可能让全正或全负的 mode collapse 伪装成长程关联，因此 signed magnetization 分布与 connected $G_c(r)$ 都是强制门禁。

### 5.3 两点关联函数

主指标使用不跨越 crop 边界的开放窗口估计：

$$
G(r)=\mathbb E[s_xs_{x+r}].
$$

同时报告

$$
G_{\mathrm{conn}}(r)=G(r)-\mathbb E[s]^2.
$$

除径向平均外，还分别报告 axis 与 diagonal 的开放边界关联曲线，以检测 raster 或行列方向伪影。Stage 1 的预注册比较窗口为 $2\le r\le W/4$。曲线误差为

$$
E_G
=\frac{\lVert G_{\mathrm{model}}-G_{\mathrm{MC}}\rVert_2}
{\lVert G_{\mathrm{MC}}\rVert_2}.
$$

### 5.4 patch-shuffle 负控制

使用两组独立测试链：MC-A 提供 target reference，MC-B 提供 MC-vs-MC 噪声基线和 patch-shuffle 候选。模型、MC-B 与 shuffle 使用相同样本量。对 MC-B 的每张 crop 随机置换非重叠 tile，并使用多个 shuffle seed。它保留 tile 内局部纹理和每张图的 tile 多重集合，但破坏跨 tile 的长程排列。由于 tile seam 会改变一部分最近邻键，它不是“能量完全匹配”的控制；其主要用途是验证关联函数评估能够识别长程结构被破坏。

## 6. pilot 门禁

`stage1_pilot.json` 使用以下探索性门槛：

| 指标 | 最大允许误差 |
|:---|---:|
| 能量分布 Wasserstein-1 | 0.15 |
| signed $m$ 分布 Wasserstein-1 | 0.15 |
| $|m|$ 分布 Wasserstein-1 | 0.15 |
| Binder 绝对误差 | 0.12 |
| $G(r)$ relative $L_2$ | 0.15 |
| $G_c(r)$ relative $L_2$ | 0.20 |
| axis $G(r)$ relative $L_2$ | 0.20 |
| diagonal $G(r)$ relative $L_2$ | 0.20 |

Pilot 为每个训练尺寸生成 64 个样本，并与同样数量的 MC-A、MC-B 样本比较。此外，多次 patch-shuffle 的中位 $G(r)$ 与 $G_c(r)$ 误差都应大于模型误差。这些是课程项目 pilot 的工程门禁，不是已经校准好的发表级统计检验。报告同时给出独立 MC-A-vs-MC-B 误差作为噪声量级。Binder 在当前样本量下仍是 exploratory 指标；发表级结论需要链—时间块—父组态层级 bootstrap 和多训练 seed。若 pilot 失败，应报告失败的具体统计量并增加训练或诊断模型，而不能把“代码运行完成”写成“学会了临界物理”。

## 7. 运行

在项目目录执行：

```powershell
uv sync --extra stage1 --extra dev
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\check_stage1_cuda.py --sizes 32 48 64
.\.venv\Scripts\python.exe scripts\run_stage1.py --config configs\stage1_smoke.json
.\.venv\Scripts\python.exe scripts\run_stage1.py --config configs\stage1_pilot.json --require-gate
```

完整本地配置为：

```powershell
.\.venv\Scripts\python.exe scripts\run_stage1.py --config configs\stage1_local.json
```

所有 checkpoint、生成样本、参考 crop、图和报告写入 `outputs/`，该目录不会上传到 GitHub。

## 8. Stage 1 的退出条件

只有训练尺寸 $W=32,48,64$ 的八项物理门禁全部通过，并且 patch-shuffle 在 raw 与 connected 关联上都表现更差，Stage 1 才标为 `engineering_gate_pass`。否则状态为 `engineering_gate_fail`：这表示实现和实验已经完成，但模型尚未达到预设工程标准。真正的 scientific gate 还需要预注册的链级置信区间。
