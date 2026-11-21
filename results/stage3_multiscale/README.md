# Stage 3：分组 RoPE 训练与尺寸外推

_二维临界 Ising · 2026-11-22 · RTX 4070 Laptop GPU_

---

每个训练宽度均衡覆盖 0.3 至 3.0 的 28 档 RoPE 坐标乘数。外推到 $W=128$、乘数 1.0 时，连通两点关联的相对误差由固定乘数训练的 82.06% 降到 **36.70%**。模型生成了明显的自旋团簇，连通关联仍低于 Wolff 参考，样本整体偏向正自旋。

## ⚙️ 实验设置

训练数据来自 4,096 个边长为 512 的临界 Wolff 父场。模型沿用 Stage 1 的逐自旋编码、4 层 4 头双向 Transformer 和 NELBO 训练目标，轴向 2D RoPE 的频率底数为 32。

训练宽度为 32、48、64、80、96。对每个宽度独立打乱乘数顺序，每轮用完从 0.3 到 3.0、步长 0.1 的 28 档乘数，每个微批次中的样本共用一个乘数。训练共 100,000 个微批次，140 个宽度与乘数组合各出现 714 或 715 次。例如，宽度 64、乘数 2.0 的单轴编码跨度为 126，接近宽度 128、乘数 1.0 的 127。

验证固定使用乘数 0.3。50,000 步训练结束时，最小验证 NELBO 为 0.32369，评估使用这一步的 checkpoint。训练约 82 分钟，评估约 19 分钟。

```mermaid
flowchart TB
    accTitle: Stage 3 Grouped RoPE Design
    accDescr: Each training width covers 28 RoPE scales. The selected checkpoint then supplies seen-width and larger-width generation.
    train_crops["每个训练宽度覆盖 28 档乘数"] --> selected_checkpoint(["验证集选出 50,000 步权重"])
    selected_checkpoint --> seen_widths["W = 32, 48, 64, 80, 96 · 乘数 0.3"]
    selected_checkpoint --> unseen_width["W = 128 · 乘数 1.0"]
    seen_widths --> validation_mc["与验证链裁剪比较"]
    unseen_width --> test_mc["与测试链裁剪比较"]
```

每个尺寸从全 MASK 开始无条件生成 256 张完整晶格，采用 64 步吸收态反向采样和四个采样种子。训练内尺寸用验证链裁剪作为参考，128 用测试链裁剪作为参考。两轮每个尺寸的 256 张参考裁剪、256 张独立 MC 对照裁剪和生成用的随机种子均相同。本次报告覆盖表中的六个尺寸。

![Stage 3 的训练与固定验证 NELBO](figures/training_loss.png)

_图 1. 验证 loss 在前几千步快速下降，此后缓慢改善。星号标记用于生成的 checkpoint。_

## 📊 两点关联结果

相对 $L_2$ 误差按每个窗口的 $2\le r\le\lfloor W/4\rfloor$ 计算。连通关联 $G_c(r)$ 从 $G(r)$ 中扣除整个样本集合平均自旋的平方。MC–MC 一列给出两组独立蒙特卡洛裁剪之间的误差，提供有限样本波动的参照。

| 宽度 $W$ | 最大评估距离 | 模型–MC： $G(r)$ | 模型–MC： $G_c(r)$ | MC–MC： $G_c(r)$ |
|---:|---:|---:|---:|---:|
| 32 | 8 | 6.99% | 5.80% | 0.95% |
| 48 | 12 | 3.73% | 1.37% | 4.94% |
| 64 | 16 | 15.54% | 12.97% | 2.20% |
| 80 | 20 | 14.67% | 7.22% | 2.10% |
| 96 | 24 | 17.40% | 6.18% | 0.58% |
| 128 | 32 | 6.27% | **36.70%** | 0.83% |

在最大的训练宽度 $W=96$，连通关联在短距离接近 MC，随后略高于参考。与上一轮相比，48、80、96 的连通关联误差降低，32 和 64 的误差上升。[64 宽度关联图](figures/correlation_W64.png)

![W=96 的原始和连通两点关联，模型曲线在较大距离高于 MC](figures/correlation_W96.png)

_图 2. W=96，坐标乘数 0.3。黑线为 MC 参考，橘线为 Stage 3 生成。灰线给出独立 MC 和理论斜率参考。_

在 $W=128$，原始关联已接近参考曲线，连通关联仍偏弱。距离 $r=32$ 时，模型的连通关联从上一轮的 0.072 提高到 0.174，MC 为 0.304。生成样本的平均磁化从 −0.688 变成 +0.406，MC 参考为 −0.025。偏离 MC 的程度缩小，偏置方向由负转正。

![W=128 的两点关联，模型的连通关联低于 MC](figures/correlation_W128.png)

_图 3. W=128，坐标乘数 1.0。图上的曲线延伸到 W/2，表内误差使用 r=2 至 32。_

![三对 W=128 晶格，左列为独立 Wolff 裁剪，右列为模型生成](figures/configurations_W128.png)

_图 4. 左列为 MC 参考，右列为模型生成。模型样本出现了明显团簇，同时仍偏向正自旋。各行展示独立样本。_

## 🔍 Attention 距离诊断

从带 mask 的真实 MC 晶格和反向采样中间状态抽取 query，按距离计算平均单 key 权重。横向虚线 1 表示均匀 attention。以 $W=128$、反向采样 $t\approx 0.707$ 的第 1 层为例，距离 $r=31$ 的权重从上一轮约 13 倍均匀权重降至 0.54 倍。

在 96 组按层、head、输入来源和噪声等级划分的拟合中，本轮有 70 组的幂律误差低于指数误差，上一轮是 68 组。新版曲线的总体下降趋势更清楚，多个距离仍有峰谷。临界自旋关联的保真度由生成样本的 $G_c(r)$ 衡量。

![W=128 不同层和噪声等级的 attention 距离曲线](figures/attention_W128.png)

_图 5. W=128 的 attention 距离曲线。上排来自反向采样，下排来自加 mask 的真实 MC。颜色区分 Transformer 层。_

## 🎯 结论与范围

在相同的 $W=128$、乘数 1.0 和 MC 参考下，扩大训练乘数范围使 $G_c(r)$ 相对误差比[固定乘数训练](https://github.com/zdacongming-glitch/Hackathon-3/blob/bc83fd195f850e9a999e480f9abb8e268e06f4c6/results/stage3_multiscale/README.md)减少约 55%。训练尺寸内有改善也有退化，128 的剩余误差仍远高于 MC–MC 的 0.83%。

这一轮使用一个训练种子，四个种子用于重复采样。预设长程尾部要求 $r>48$ 且 $r\le\lfloor W/4\rfloor$，当前最大评估宽度为 128，因此该区间为空。结论限于所评估距离内的关联改善。

## 🔗 复现与数据

准备好 Stage 0 的 512 边长扩展父场后，从仓库根目录执行以下命令。数据路径及参数见 [Stage 3 配置](../../configs/stage3_multiscale.json)和 [Stage 1 继承配置](../../configs/stage1_50k_expanded_server.json)。

```bash
python scripts/run_stage3.py --config configs/stage3_multiscale.json --phase all
```

- [六个尺寸的误差汇总](stage3_summary.csv)
- [各宽度和乘数的训练微批次数](rope_scale_group_counts.csv)
- [W=128 的两点关联曲线数据](correlation_W128.csv)
- [W=128 的逐 head 衰减拟合](attention_decay_fits_W128.csv)

完整样本、训练记录和 checkpoint 由运行脚本写入本地输出目录。精选图和表保存在本目录，便于查看主要比较。
