# Stage 1 baseline：50,000 updates 与 64-step absorbing sampler

本目录保存 Stage 1 最新正式 baseline 的精简、可复核结果。完整训练历史、模型 checkpoint、生成样本 NPZ 和终端日志属于可重新生成的运行产物，未纳入 Git。

## 实验结论摘要

- 最终状态：**engineering gate pass**，训练宽度 $W=32,48,64$ 均通过预先定义的生成质量门禁。
- 模型训练 50,000 updates；validation NELBO 最优 checkpoint 位于 update 46,500，并用于最终评估。
- 生成器采用 64-step absorbing diffusion；每个宽度使用 4 个 sampling seeds，每个 seed 生成 256 个样本，共 1,024 个模型样本。
- 每个宽度使用 1,024 个独立 Monte Carlo crops 作为最终参考分布。
- 最终 pooled $G(r)$ relative-$L_2$ error 为 0.0194、0.0380 和 0.0404，分别对应 $W=32,48,64$。
- 固定 checkpoint 的 sampler-step 诊断显示，将反向采样从 16 steps 增加至 64 steps 会显著改善 $G(r)$；这支持“早期 baseline 的主要瓶颈是反向采样器”这一判断。

## 实验设置

| 项目 | 设置 |
|:---|:---|
| 训练数据 | 临界二维 Ising 父场的 $W=32,48,64$ crops |
| 数据独立性 | train、validation、test 使用独立 Stage 0 runs/chains |
| 训练父组态 | 4,096，来自 8 条训练链 |
| 模型 | 4-layer、4-head、embedding size 64 的双向 Transformer |
| 位置编码 | axial 2D RoPE |
| forward corruption | $t\sim\operatorname{Uniform}(0.2,1)$，逐格点独立 mask |
| 训练目标 | sampled-$t$ 条件化的 $1/t$ 加权 NELBO |
| 优化 | 50,000 updates，peak learning rate $10^{-4}$ |
| 最终 checkpoint | validation-selected checkpoint，update 46,500 |
| 反向采样 | 64-step cosine-schedule absorbing diffusion |
| 最终样本量 | 每个宽度 1,024 generated + 1,024 MC reference |
| sampling repeats | 4 seeds × 256 generated samples |

完整参数见 [`run_config.json`](run_config.json)。

## Pooled 评估结果

| $W$ | Energy W1 | signed $m$ W1 | $\lvert m \rvert$ W1 | Binder error | $G$ rel-$L_2$ | $G_c$ rel-$L_2$ | axis $G$ | diagonal $G$ | MC-vs-MC $G$ | Gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 32 | 0.0120 | 0.0455 | 0.0439 | 0.0440 | 0.0194 | 0.0198 | 0.0183 | 0.0380 | 0.0016 | PASS |
| 48 | 0.0157 | 0.0384 | 0.0382 | 0.0388 | 0.0380 | 0.0385 | 0.0399 | 0.0535 | 0.0170 | PASS |
| 64 | 0.0227 | 0.0202 | 0.0081 | 0.0062 | 0.0404 | 0.0393 | 0.0390 | 0.0434 | 0.0164 | PASS |

机器可读的精确数值见 [`baseline_summary.csv`](baseline_summary.csv)。四个 sampling seeds 的逐次结果见 [`sampling_seed_metrics.csv`](sampling_seed_metrics.csv)。

## 核心图像

### 两点关联函数

![W=64 correlation diagnostic](figures/correlation_W64.png)

这张图比较临界 Monte Carlo 参考场、模型生成场与 $r^{-1/4}$ 指引。它是判断模型是否恢复训练尺度内长程关联结构的核心诊断。

### Monte Carlo 与模型 configuration

![W=64 configuration examples](figures/configurations_W64.png)

该图展示完整 Wolff 父场、训练 crop/mask 路径，以及 Monte Carlo 真值与模型生成 configuration 的代表性对比。

### 训练曲线

![Training loss](figures/training_loss.png)

训练 loss 在后期进入稳定平台；最终 checkpoint 按固定 validation NELBO 选择，而不是简单使用最后一次 update。

### 采样步数消融

![Sampler-step ablation](figures/old16_vs_new64_summary.png)

该受控诊断固定 checkpoint 和参考数据，每个条件生成 256 个样本，只改变 absorbing-diffusion steps。图中数值来自原始 `sampler_steps.csv`；可复现脚本为 [`gen_fig_old16_vs_new64_summary.py`](figures/gen_fig_old16_vs_new64_summary.py)。

## 如何解释当前 baseline

当前结果表明，Transformer 条件模型与 64-step absorbing sampler 的组合能够在训练宽度内生成接近临界 Monte Carlo 参考分布的样本。与早期 16-step 采样结果相比，$G(r)$ 的恢复有数量级层面的改善，因此不能把早期失败简单归因于 Transformer 没有学到长程结构。

但这仍然只是 Stage 1 的训练尺度内 baseline：

- 模型误差仍高于 MC-vs-MC 的有限样本噪声基线；
- $W=64$ 的不同 sampling seeds 之间仍存在可见波动；
- $W=96,128$ 目前只有显存和前向接口探测，不是生成质量或尺度外推证据；
- 当前 engineering gate 不能替代 chain/parent/model-seed 分层 bootstrap 置信区间；
- 真正的 unseen-distance tail、临界指数与 context/scale extrapolation 检验属于 Stage 2。

因此，当前最稳妥的结论是：**Stage 1 baseline 已经通过训练尺度内生成质量门禁，并确认了反向采样步数是早期失败的关键瓶颈；是否学会可尺度外推的临界物理仍未得到检验。**

## 复现

服务器环境中运行：

```bash
python scripts/run_stage1.py --config configs/stage1_50k_expanded_server.json
```

该命令会重新生成完整运行产物；本目录仅保存适合代码仓库展示和复核的精简结果。
