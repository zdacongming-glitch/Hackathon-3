# Critical Ising Scale Extrapolation

本目录保存 Hackathon 3 项目的全部代码。当前已完成 **Stage 0：可信的二维 Ising Monte Carlo 参考分布**、**Stage 1：双向掩码 Transformer 生成基线**，并实现 **Stage 2：冻结 Stage 1 的中立直接 context 外推检验**。协议分别见 `STAGE1_PROTOCOL.md` 和 [`STAGE2_PROTOCOL.md`](STAGE2_PROTOCOL.md)。

## Latest Stage 1 baseline：64-step absorbing diffusion

最新正式 baseline 训练 50,000 updates，并使用 validation-selected checkpoint（update 46,500）和 64-step absorbing sampler。每个训练宽度由 4 个 sampling seeds 共生成 1,024 个样本，并与 1,024 个独立 Monte Carlo reference crops 比较。

| $W$ | $G(r)$ rel. $L_2$ | connected $G_c(r)$ rel. $L_2$ | Energy W1 | Gate |
|---:|---:|---:|---:|:---:|
| 32 | 0.0194 | 0.0198 | 0.0120 | PASS |
| 48 | 0.0380 | 0.0385 | 0.0157 | PASS |
| 64 | 0.0404 | 0.0393 | 0.0227 | PASS |

![Stage 1 W=64 correlation diagnostic](results/stage1_baseline_64step/figures/correlation_W64.png)

结果说明 64-step sampler 已能在训练尺度内恢复接近临界 Monte Carlo 参考分布的两点关联结构，但尚不能证明模型具备训练窗口之外的尺度外推能力。完整设置、图像、逐 seed 指标和解释边界见 [`results/stage1_baseline_64step/`](results/stage1_baseline_64step/README.md)。

## Stage 2：冻结 baseline 的直接 context 外推

Stage 2 不重新训练，也不修改 Stage 1 的逐 spin 表示、模型权重、原始 axial 2D RoPE 或 64-step absorbing sampler。它先以 $W=64$ 为训练分布内正控制，再直接生成 $W=96,128$ 的 pilot；资源允许时继续到 $W=192,256$，以获得相对预设 $R_{seen}=32$ 的非空未见距离区间。

确认性实验已经完成。 $W=64$ 正控制的短程 $G_c(r)$ relative $L_2$ error 为 0.0181，接近 MC-vs-MC 的 0.0164；但在真正具有未见距离尾部的 $W=192,256$ 上，模型尾部误差分别为 0.9715 和 0.3764，显著高于 MC-vs-MC 的 0.0721 和 0.0144。模型尾部指数也没有保持临界 Ising 的理论标度。因此，冻结 baseline 可以在更大 token grid 上执行，但没有实现可靠的临界长程 context 外推。

![Stage 2 direct context extrapolation summary](results/stage2_direct_context_extrapolation/figures/stage2_width_summary.png)

为便于和“最大训练宽度 64、测试宽度 128”的其他实现做同尺度比较，仓库同时提供专门的 $W=64\rightarrow128$ 复现配置。该配置不重新训练或调参，只从原 confirmatory protocol 中抽取 $W=64$ 正控制与 $W=128$ 两倍线性尺寸测试。已有正式结果中， $W=128$ 的短程 $G_c(r)$ relative $L_2$ error 为 0.4198，而独立 MC-vs-MC 基线为 0.0083。

![Stage 2 correlation at W=128](results/stage2_direct_context_extrapolation/figures/stage2_correlation_W128.png)

完整设置、精确 CSV/JSON、关键关联图和解释边界见 [`results/stage2_direct_context_extrapolation/`](results/stage2_direct_context_extrapolation/README.md)。

先运行小规模可行性 pilot：

```bash
python scripts/run_stage2_context_extrapolation.py \
  --config configs/stage2_direct_context_pilot.json \
  --checkpoint outputs/stage1_50k_expanded_nelbo_absorbing_lr1e4/checkpoint_best.pt
```

pilot 通过后再运行确认性配置：

```bash
python scripts/run_stage2_context_extrapolation.py \
  --config configs/stage2_direct_context_confirmatory.json \
  --checkpoint outputs/stage1_50k_expanded_nelbo_absorbing_lr1e4/checkpoint_best.pt
```

如果只需要复现两倍线性尺寸的 $W=64\rightarrow128$ 公平对照，可运行：

```bash
python scripts/run_stage2_context_extrapolation.py \
  --config configs/stage2_direct_context_w128.json \
  --checkpoint outputs/stage1_50k_expanded_nelbo_absorbing_lr1e4/checkpoint_best.pt
```

程序分别记录 OOM/耗时/显存等工程结果与 $G(r)$、 $G_c(r)$、尾部指数、低波数结构因子等物理结果，并以独立 MC-vs-MC 作为自然误差基线。 $W=96,128$ 在保守定义下主要是工程与过渡探针，不能单独包装成确认性长程外推。完整定义、输出和本地 smoke 命令见 [`STAGE2_PROTOCOL.md`](STAGE2_PROTOCOL.md)。

## Stage 3：多尺寸训练与空间 RoPE 外推

首次正式本地运行已完成，覆盖训练内五个尺寸和外推尺寸 128。关键图、误差表和复现命令见 [Stage 3 结果](results/stage3_multiscale/README.md)。

Stage 3 沿用 Stage 1 的逐自旋 masked Transformer、NELBO 和 absorbing sampler。训练宽度为 32、48、64、80、96，空间 RoPE 的坐标乘数为 0.3。见过的宽度以 0.3 从全 MASK 生成，与验证集 MC 裁剪比较。宽度 128、256 以 1.0 生成，与独立测试链的 MC 裁剪比较。每种条件另有一组独立 MC 作为误差参照。

空间坐标与频率相乘的写法，以及固定空间频率底数 32，来自 [nanoinfra 的 preview 空间 RoPE](https://github.com/suning-git/nanoinfra/blob/13f7b5ee3612bfade685762d20e3eee1e1a7070d/exemplars/nano_world_model/rope3d.py)。0.3 是这里的实验乘数。坐标缩放只改变 RoPE 相位。训练最大单轴编码距离为 28.5，外推时为 127 和 255。这个设置同时测试更长 token context 和更大的编码距离。

```bash
python scripts/run_stage3.py --config configs/stage3_smoke.json
python scripts/run_stage3.py --config configs/stage3_multiscale.json --phase train
python scripts/run_stage3.py --config configs/stage3_multiscale.json --phase evaluate --widths 32 48 64 80 96
python scripts/run_stage3.py --config configs/stage3_multiscale.json --phase evaluate --widths 128 256 --same-scale-control
```

最后一条命令额外用训练乘数 0.3 重跑同样的外推宽度。两种乘数使用同一个 checkpoint、MC 裁剪和采样种子。省略 `--same-scale-control` 时只评估指定的 1.0 条件。正式配置沿用 Stage 1 的 50,000 updates 和 64 个反向步骤，每个评估条件生成 256 个样本。分批评估同一个 checkpoint 时，结果会汇总到同一份表格。

结果写入 `outputs/stage3_multiscale/`。每个条件都保存两点关联图、完整晶格对比、原始样本和指标。Attention 从带 mask 的 MC 裁剪和实际反向采样中间状态抽取，按层、head、噪声时间和物理距离记录每个 key 的平均权重。图中 1 表示均匀 attention，CSV 同时记录逐 head 的幂律及指数拟合。两点关联的长程尾部沿用 Stage 2 的保守定义，以最大训练宽度的一半为起点，分析至测试宽度的四分之一。因此正式配置中只有 256 有这个尾部区间，128 仍报告整段评估区间内的关联误差。

## Stage 0 的目标

- 使用周期边界 Wolff cluster Monte Carlo 生成独立链；
- 先用不保存样本的短适应期估计平均 cluster size，再冻结固定的 cluster-step 采样间隔；
- 用“cluster steps × 平均 cluster size ÷ 格点数”报告可跨尺寸比较的 sweep-equivalent 时间；
- 计算能量、磁化、Binder 累积量、susceptibility、两点关联、结构因子、二阶矩关联长度和局部 Gibbs 校准；
- 对 $4\times4$ 周期格点枚举全部 $2^{16}$ 个状态，并将 Wolff 样本与精确 Gibbs 期望比较；
- 估计 integrated autocorrelation time 和 effective sample size；
- 保存每条链的样本、逐链统计量、聚合曲线和论文质量图；
- 用精确临界能量、 $G(0)=1$、局部 Gibbs 条件概率等进行 sanity checks。

## 为什么本机可以运行

Stage 0 不训练神经网络，核心是 CPU 上的 Numba JIT Wolff 采样和 NumPy FFT。当前本机约有 32GB 内存、20 个物理 CPU 核心，并已安装 NumPy、SciPy、Numba 和 Matplotlib。RTX 4070 在这一阶段不是瓶颈。

原 base Python 环境中的 PyTorch DLL 有故障，但它没有被修改。Stage 1 已在项目内新建隔离的 `.venv`，使用可工作的 CUDA PyTorch；Stage 0 仍不依赖 PyTorch。

## 目录结构

```text
critical_ising_scale_extrapolation/
├── configs/
│   ├── stage0_smoke.json
│   ├── stage0_local.json
│   ├── stage0_l512_extension.json
│   ├── stage1_50k_expanded_server.json
│   ├── stage2_direct_context_pilot.json
│   ├── stage2_direct_context_w128.json
│   └── stage2_direct_context_confirmatory.json
├── scripts/
│   ├── check_local_feasibility.py
│   ├── audit_stage0.py
│   ├── run_stage0.py
│   ├── validate_crops.py
│   ├── run_stage1.py
│   └── run_stage2_context_extrapolation.py
├── src/critical_ising/
│   ├── wolff.py
│   ├── exact.py
│   ├── observables.py
│   ├── diagnostics.py
│   ├── crops.py
│   ├── plotting.py
│   ├── pipeline.py
│   ├── stage1_pipeline.py
│   ├── stage2_metrics.py
│   └── stage2_pipeline.py
├── tests/
├── outputs/                 # 运行时生成，默认不纳入 Git
├── STAGE1_PROTOCOL.md
├── STAGE2_PROTOCOL.md
├── pyproject.toml
└── requirements-stage0.txt
```

## 快速开始

在本目录执行：

```powershell
python -m pytest -q
python scripts/check_local_feasibility.py
python scripts/run_stage0.py --config configs/stage0_smoke.json
```

smoke run 通过后运行本地正式配置：

```powershell
python scripts/run_stage0.py --config configs/stage0_local.json
python scripts/validate_crops.py
python scripts/audit_stage0.py
```

如果希望把包安装为 editable：

```powershell
python -m pip install -e ".[dev]"
```

运行脚本本身会自动把 `src` 加入模块搜索路径，因此在当前已满足依赖的环境里无需先安装。

## 三个默认配置

`stage0_smoke.json` 只用于验证代码正确性和运行链路，样本量不能用于研究结论。

`stage0_local.json` 是 RTX 4070 笔记本配套 CPU 可以承担的本地参考配置：

- 温度：高温 $\beta=0.30$ 与精确临界点 $\beta_c$；
- 尺寸： $L=32,64,128,256,512$ ；
- 每个条件 4 条独立链；
- 每链 256 个保存样本；
- 50 个 sweep-equivalent burn-in；
- 保存样本之间使用由 pilot 预先确定的固定 cluster-step 间隔，目标约为 1 个 sweep-equivalent 更新。

这足以建立 Stage 0 管线和初步误差基线，但不自动等于发表级有效样本量。是否增加链长应根据实际 IAT、ESS 和关联尾部误差决定。

`stage0_l512_extension.json` 是顺序追加配置：只有当本地 pilot 的临界 $L=512$ 最慢可观测量 ESS 未达到门槛时才运行。它不改变通过条件，只增加该条件的链长和固定采样间隔。

## 输出

每次运行会在配置指定目录中生成：

- `run_config.json`：实际运行配置；
- `environment.json`：Python、依赖和硬件信息；
- `samples/`：每条独立链的压缩自旋样本；
- `observables/`：每个条件的关联、结构因子与局部校准；
- `tables/chain_metrics.csv`：逐链热力学量、IAT 和 ESS；
- `tables/condition_summary.csv`：逐条件聚合结果；
- `figures/`：PDF 与 300 DPI PNG；
- `validation_report.json` 与 `STAGE0_REPORT.md`：自动检查和结果摘要。

## 独立性约定

真正的独立重复单位是 Monte Carlo 链和充分分隔的时间 block，而不是单个 spin、单张 crop 或同一父组态的多个窗口。后续生成训练 crop 时必须先按链和父组态划分 train/validation/test，再进行裁剪。

## Stage 1 快速开始

Stage 1 使用项目内隔离环境和 CUDA PyTorch：

```powershell
uv sync --extra stage1 --extra dev
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\check_stage1_cuda.py --sizes 32 48 64
.\.venv\Scripts\python.exe scripts\run_stage1.py --config configs\stage1_smoke.json
.\.venv\Scripts\python.exe scripts\run_stage1.py --config configs\stage1_pilot.json --require-gate
```

Stage 1 训练和评估产物仍全部写入 `outputs/`，不会纳入 Git。

训练在交互式终端中会显示基于 `tqdm` 的动态进度条，包括完成比例、
update 速度、预计剩余时间、loss、accuracy 和 learning rate。非交互式运行
仍会按 `training.log_interval` 输出纯文本进度，适合写入日志文件。

AutoDL/Linux 上可把 50,000-update 训练放入可重新连接的 `screen` 会话：

```bash
cd /root/autodl-tmp/Hackathon-3
mkdir -p outputs/logs
screen -dmS stage1_50k -L -Logfile outputs/logs/stage1_50k.log bash -lc \
  '/root/autodl-tmp/venvs/hackathon3-stage1/bin/python scripts/run_stage1.py --config configs/stage1_50k_server.json'
```

重新进入动态进度条界面：

```bash
screen -r stage1_50k
```

按 `Ctrl-A`、再按 `d` 可安全退出 screen 而不中止训练。也可以只查看定期日志：

```bash
tail -f /root/autodl-tmp/Hackathon-3/outputs/logs/stage1_50k.log
```

## 扩大样本量的确认性实验

新增的确认性设计把 train、validation 和 test 分别放在独立的 Stage 0 run
中，避免任何 Monte Carlo 链在数据划分之间复用：

```bash
python scripts/run_stage0.py --config configs/stage0_l512_train_expanded.json
python scripts/run_stage0.py --config configs/stage0_l512_val_expanded.json
python scripts/run_stage0.py --config configs/stage0_l512_test_expanded.json
```

训练池包含 8 条链、每链 512 个父组态，相邻保存组态间隔约为 2 个
sweep-equivalent。Stage 1 开始前会读取 Stage 0 的逐链诊断，并要求慢变量的
保守总 ESS 至少为 1000；未达到门槛时会在训练前停止。确认性训练使用每个宽度
128 个 validation 父组态，并用 1024 个模型样本和 1024 个独立 Monte Carlo
参考样本进行最终物理评估：

```bash
python scripts/run_stage1.py --config configs/stage1_50k_expanded_server.json
```

数据量消融固定同一个父组态排列与模型随机种子，依次使用
192、384、768、1536 和 3072 个父组态；每个较小集合都是下一个集合的严格子集：

```bash
python scripts/run_stage1_data_ablation.py \
  --config configs/stage1_50k_expanded_server.json
```

每次 Stage 1 运行都会把精确选择的父组态索引写入
`train_parent_subset.json`，把训练数据 ESS 审计写入 `train_source_ess.json`。
