# Stage 3：多尺寸训练与空间 RoPE 外推

_二维临界 Ising · 2026-11-21 · RTX 4070 Laptop GPU_

---

模型在训练内尺寸 32、48、64 上较好地恢复了两点关联。到 80 和 96 时，生成样本的关联衰减明显加快。将冻结模型用于 128，并把 RoPE 坐标乘数从 0.3 切到 1.0 后，生成样本偏向负自旋，连通两点关联的相对误差升到 **82.06%**。

## ⚙️ 实验设置

训练数据是从 4,096 个临界 Wolff 父场取出的开边界裁剪，父场边长为 512。模型沿用 Stage 1 的逐自旋编码、4 层 4 头双向 Transformer 和 NELBO 训练目标，轴向 2D RoPE 的频率底数为 32。跑完 50,000 步后，用验证 NELBO 最低的第 45,000 步 checkpoint 评估，最小验证 NELBO 为 0.31531。训练约 78 分钟，六个尺寸的评估合计约 19 分钟。

```mermaid
flowchart TB
    accTitle: Stage 3 Evaluation Design
    accDescr: One validation-selected checkpoint supplies both the seen-width and larger-width generation conditions.
    train_crops["多尺寸 Wolff 裁剪训练"] --> selected_checkpoint(["验证集选出 45,000 步权重"])
    selected_checkpoint --> seen_widths["W = 32, 48, 64, 80, 96 · 乘数 0.3"]
    selected_checkpoint --> unseen_width["W = 128 · 乘数 1.0"]
    seen_widths --> validation_mc["与验证链裁剪比较"]
    unseen_width --> test_mc["与测试链裁剪比较"]
```

每个尺寸从全 MASK 开始无条件生成 256 张完整晶格，采用 64 步吸收态反向采样和四个采样种子。同时抽取 256 张参考裁剪、256 张独立 MC 对照裁剪。训练内尺寸用验证链作为参考，128 用测试链作为参考。本次评估覆盖表中的六个尺寸，256 的结果留待后续实验。

![Stage 3 的训练与固定验证 NELBO](figures/training_loss.png)

_图 1. 验证 loss 在前几千步快速下降，此后缓慢改善。星号标记用于生成的 checkpoint。_

## 📊 两点关联结果

相对 $L_2$ 误差按每个窗口的 $2\le r\le\lfloor W/4\rfloor$ 计算。连通关联 $G_c(r)$ 从 $G(r)$ 中扣除整个样本集合平均自旋的平方。MC–MC 一列给出两组独立蒙特卡洛裁剪之间的误差，提供有限样本波动的参照。

| 宽度 $W$ | 最大评估距离 | 模型–MC： $G(r)$ | 模型–MC： $G_c(r)$ | MC–MC： $G_c(r)$ |
|---:|---:|---:|---:|---:|
| 32 | 8 | 2.04% | 2.48% | 0.95% |
| 48 | 12 | 6.18% | 6.65% | 4.94% |
| 64 | 16 | 4.73% | 5.17% | 2.20% |
| 80 | 20 | 9.96% | 10.72% | 2.10% |
| 96 | 24 | 15.45% | 15.94% | 0.58% |
| 128 | 32 | 46.88% | **82.06%** | 0.83% |

在最大的训练宽度 $W=96$，橘线在短距离接近 MC，随后逐渐落到 MC 下方。还可以查看误差较小的 [64 宽度关联图](figures/correlation_W64.png)。

![W=96 的原始和连通两点关联，模型曲线在较大距离低于 MC](figures/correlation_W96.png)

_图 2. W=96，坐标乘数 0.3。黑线为 MC 参考，橘线为 Stage 3 生成。灰线给出独立 MC 和理论斜率参考。_

在 $W=128$，原始模型关联在约 0.54 处形成平台。256 张生成样本中有 245 张的磁化为负，集合平均磁化为 −0.688，MC 参考为 −0.025。平均磁化的平方约为 0.473，解释了原始平台的大部分高度。扣除该项后，模型在 $r=32$ 的连通关联为 0.072，MC 为 0.304。

![W=128 的两点关联，原始模型关联形成平台且连通关联明显低于 MC](figures/correlation_W128.png)

_图 3. W=128，坐标乘数 1.0。图上的曲线延伸到 W/2，表内误差使用 r=2 至 32。_

![三对 W=128 晶格，左列为独立 Wolff 裁剪，右列为模型生成](figures/configurations_W128.png)

_图 4. 左列的 MC 样本包含多个尺度的团簇。右列的模型样本由同一种自旋占据大部分区域。各行展示独立样本。_

## 🔍 Attention 距离诊断

从加 mask 的真 MC 晶格和反向采样的中间状态中抽取 query，计算每个距离区间内的平均单 key 注意力权重。图中横向虚线 1 表示均匀 attention 的基准。在 $W=128$ 的 96 组分层、分 head、分来源和噪声等级拟合中，有 68 组的幂律拟合误差低于指数拟合。曲线在短距离总体下降，在多处距离出现峰谷。拟合结果描述所测区间的权重变化，临界自旋关联的保真度仍由生成样本的 $G_c(r)$ 衡量。

![W=128 不同层和噪声等级的 attention 距离曲线](figures/attention_W128.png)

_图 5. W=128 的 attention 距离曲线。上排来自反向采样，下排来自加 mask 的真实 MC。颜色区分 Transformer 层。_

## 🎯 结论与范围

本次多尺寸训练让模型在五种训练宽度上完成了生成，但较大训练窗口的关联误差已经扩大。同一 $W=128$ 和同一评估距离区间内，[Stage 2 冻结基线](../stage2_direct_context_extrapolation/README.md)的 $G_c(r)$ 误差为 41.98%，本次为 82.06%。两阶段的训练尺寸、RoPE 底数和坐标乘数均有差异。在同一冻结 checkpoint 和同一宽度下比较两种乘数，才能估计切换乘数的影响。

这一轮使用一个训练种子，四个种子用于重复采样。Stage 3 预设长程尾部为 $r>48$ 且 $r\le\lfloor W/4\rfloor$，本轮各尺寸的这一尾部为空。因此结果描述已评估距离内的关联保真度和 128 尺寸的生成失效。

## 🔗 复现与数据

准备好 Stage 0 的 512 边长扩展父场后，从仓库根目录执行以下命令。数据路径及参数见 [Stage 3 配置](../../configs/stage3_multiscale.json)和 [Stage 1 继承配置](../../configs/stage1_50k_expanded_server.json)。

```bash
python scripts/run_stage3.py --config configs/stage3_multiscale.json --phase all --widths 32 48 64 80 96 128
```

- [六个尺寸的误差汇总](stage3_summary.csv)
- [W=128 的两点关联曲线数据](correlation_W128.csv)
- [W=128 的逐 head 衰减拟合](attention_decay_fits_W128.csv)

完整样本、训练记录和 checkpoint 由运行脚本写入本地输出目录。精选图和表保存在本目录，便于查看主要比较。
