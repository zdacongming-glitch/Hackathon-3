# Stage 2：冻结 baseline 的直接 context 外推

本目录保存 Stage 2 confirmatory run 的精简、可复核结果。实验不重新训练模型，也不使用目标尺寸数据做微调或 checkpoint 选择；它直接冻结 Stage 1 baseline，检验模型能否从训练宽度外推到更大的二维 Ising 晶格。

完整生成样本、模型 checkpoint、PDF 图像和终端日志属于可重新生成的运行产物，未纳入 Git。

## 核心结论

- **工程上能够外推形状**：冻结模型成功生成了 $W=64,96,128,192,256$ 的完整晶格，没有发生 OOM。
- **训练尺度内正控制成立**： $W=64$ 的 connected correlation 短程 relative $L_2$ error 为 0.0181，接近 MC-vs-MC 的 0.0164。
- **未见尺寸开始明显退化**： $W=96$ 和 $W=128$ 的短程 $G_c(r)$ error 分别上升到 0.1737 和 0.4198，远高于相应 MC 噪声基线。
- **未见距离尾部外推失败**：在预先定义的长程尾部上， $W=192$ 和 $W=256$ 的 $G_c(r)$ error 分别为 0.9715 和 0.3764，而 MC-vs-MC 仅为 0.0721 和 0.0144。
- **临界幂律指数没有保持**： $W=192$ 和 $W=256$ 的模型尾部拟合指数分别为 -0.014 和 -0.056；MC reference 分别为 0.234 和 0.211，更接近二维临界 Ising 理论值 $\eta=1/4$。

因此，当前最稳妥的 baseline 结论是：**原始 axial 2D RoPE 允许冻结模型在更大的 token grid 上执行，但模型没有把训练尺度内学到的临界关联可靠地延伸到未见的长程区间。**

## 实验设置

| 项目 | 设置 |
|:---|:---|
| Stage 1 训练宽度 | $W=32,48,64$ |
| Stage 2 测试宽度 | $W=64,96,128,192,256$ |
| 模型 | 4-layer、4-head、embedding size 64 的双向 Transformer |
| 冻结 checkpoint | validation-selected update 46,500 |
| checkpoint SHA-256 | `1b86653cee962d2f1b0a8b09cfae8d69e8b945548d28e3b298f787c10ea3dd75` |
| 位置编码 | raw integer-coordinate axial 2D RoPE；无插值、无 scaling |
| 反向采样 | 64-step cosine-schedule absorbing diffusion |
| 每个宽度样本量 | 256 generated + 256 independent MC reference |
| sampling repeats | 4 seeds × 64 generated samples |
| 训练或目标尺寸适配 | 无 |
| 科学判断规则 | 描述性报告；不在看到结果后追加阈值 |

实际运行参数见 [`run_config.json`](run_config.json)，完整机器可读结果见 [`stage2_result.json`](stage2_result.json)。

## 预先定义的未见距离区间

Stage 1 的保守可靠半径设为 $R_{seen}=32$。宽度为 $W$ 时，Stage 2 的 confirmatory tail 定义为：

$$
r \in R_{\mathrm{tail}}
\quad\Longleftrightarrow\quad
32 < r \leq \left\lfloor \frac{W}{4} \right\rfloor.
$$

因此， $W=64,96,128$ 没有非空的 confirmatory tail；它们分别承担训练尺度内正控制和过渡尺寸探针的角色。只有 $W=192,256$ 可以直接回答预先注册的“训练窗口之外长程关联是否保持”这一问题。

## Confirmatory 结果

| $W$ | 训练宽度 | 短程 $G_c$ error | MC 短程 error | 尾部 $G_c$ error | MC 尾部 error | 模型 / MC $\eta$ | low $k$ error |
|---:|:---:|---:|---:|---:|---:|:---:|---:|
| 64 | 是 | 0.0181 | 0.0164 | N/A | N/A | N/A | 0.0073 |
| 96 | 否 | 0.1737 | 0.0056 | N/A | N/A | N/A | 0.0632 |
| 128 | 否 | 0.4198 | 0.0083 | N/A | N/A | N/A | 0.3539 |
| 192 | 否 | 0.5370 | 0.0344 | 0.9715 | 0.0721 | -0.014 / 0.234 | 0.6874 |
| 256 | 否 | 0.1357 | 0.0027 | 0.3764 | 0.0144 | -0.056 / 0.211 | 0.2152 |

精确数值及其他统计量见 [`width_metrics.csv`](width_metrics.csv)。四个 sampling seeds 的独立结果见 [`sampling_seed_metrics.csv`](sampling_seed_metrics.csv)。

对于 $W=256$，短程误差低于 $W=192$，说明误差不随尺寸简单单调增加；但这不构成长程恢复证据。两个具有非空尾部的尺寸都显著高于 MC 噪声，而且四个 sampling seeds 的尾部指数均为负值。

## 核心图像

### 跨宽度汇总

![Stage 2 width summary](figures/stage2_width_summary.png)

该图集中比较短程关联误差、未见尾部误差、低波数结构因子和资源消耗，是 Stage 2 的主结果图。

### 训练尺度内正控制：W = 64

![Stage 2 correlation at W=64](figures/stage2_correlation_W64.png)

在 $W=64$ 时，同一个冻结 checkpoint 与 sampler 在训练尺度内仍能恢复 MC 关联结构，因此大尺寸退化不能简单归因于 checkpoint 读取或评估代码失效。

### 两倍线性尺寸对照：W = 128

![Stage 2 correlation at W=128](figures/stage2_correlation_W128.png)

$W=128$ 使用与其他宽度完全相同的冻结 checkpoint、64-step sampler、四个 sampling seeds、256 个生成样本和 256 个独立 MC reference。模型的短程 $G_c(r)$ relative $L_2$ error 为 0.4198，而 MC-vs-MC 为 0.0083；low-$k$ structure-factor relative $L_2$ error 为 0.3539。这说明从最大训练宽度 64 直接扩大到 128 时，模型已经发生明显分布漂移。

由于此时 $\lfloor W/4\rfloor=32=R_{seen}$，预先定义的未见距离尾部为空。因此，这一结果是严格的两倍尺寸过渡探针，可以用于和其他 $64\rightarrow128$ 实现做同尺度比较，但不能单独声称已经检验了 $r>32$ 的确认性长程外推。

### W = 128 代表性 configuration

![Stage 2 configurations at W=128](figures/stage2_configurations_W128.png)

### 真正的未见距离检验：W = 192

![Stage 2 correlation at W=192](figures/stage2_correlation_W192.png)

### 真正的未见距离检验：W = 256

![Stage 2 correlation at W=256](figures/stage2_correlation_W256.png)

两张图都显示模型曲线在预设尾部没有保持 MC reference 的临界衰减；这与尾部 relative $L_2$ error 和拟合指数的结论一致。

### W = 256 代表性 configuration

![Stage 2 configurations at W=256](figures/stage2_configurations_W256.png)

configuration 图只用于直观检查，主要科学判断仍基于 $G_c(r)$、尾部指数、低波数结构因子及独立 MC 噪声基线。

## 解释边界

- 这是一个 checkpoint 的冻结评估，不包含不同训练随机种子的 model-level uncertainty。
- 四个 sampling seeds 量化的是 sampler 波动，不等于四次独立模型训练。
- $W=96,128$ 没有满足预设定义的未见尾部，不能单独作为长程外推成功或失败的确认性证据。
- $W=192,256$ 的结果支持“当前 baseline 的直接 context 外推失败”，但不能自动说明所有 Transformer 或所有位置编码都无法外推。
- 下一阶段的 patch token、RoPE scaling、多尺度训练或 RG-aware 方法应与本结果保持严格对照；本目录不包含这些干预。

## 复现

在准备好 Stage 0 test data 与 Stage 1 checkpoint 的服务器环境中运行：

```bash
python scripts/run_stage2_context_extrapolation.py \
  --config configs/stage2_direct_context_w128.json \
  --checkpoint outputs/stage1_50k_expanded_nelbo_absorbing_lr1e4/checkpoint_best.pt
```

以上命令只复现 $W=64$ 正控制和 $W=128$ 两倍尺寸对照。完整 confirmatory run 使用：

```bash
python scripts/run_stage2_context_extrapolation.py \
  --config configs/stage2_direct_context_confirmatory.json \
  --checkpoint outputs/stage1_50k_expanded_nelbo_absorbing_lr1e4/checkpoint_best.pt
```

原始运行会在 `outputs/stage2_direct_context_confirmatory/` 下生成完整结果；本目录是适合 GitHub 展示和数值复核的精简副本。
