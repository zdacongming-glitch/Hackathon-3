# Stage 0 结论：Monte Carlo 参考分布与本地可行性

> 日期：2026-07-31  
> 状态：Stage 0 已完成；MVP 的 $32\times32$ 与 $64\times64$ crop 数据协议通过；$128\times128$ crop 带有明确的父尺寸限制  
> 项目目录：`hackathon 3/critical_ising_scale_extrapolation`

## 1. 最终结论

**Stage 0 可以在本地完成，不需要服务器。**

本机 RTX 4070 Laptop 的 8GB 显存不是 Stage 0 的瓶颈。Wolff Monte Carlo、FFT 关联函数和统计诊断均使用 CPU/Numba 完成，正式运行的峰值工作集约数百 MB。当前已经完成：

- $L=32,64,128,256,512$ 的周期 Ising 参考样本；
- 高温 $\beta=0.30$ 与精确临界点 $\beta_c$；
- 每个条件 4 条独立 hot/cold/random-start 链；
- 能量、磁化、Binder、susceptibility、$G(r)$、$S(k)$、$\xi_2/L$；
- IAT、ESS、split $\hat R$、局部 Gibbs 校准；
- $4\times4$ 全枚举精确基准；
- 独立 Monte Carlo 复现实验；
- 父格点 $L=256$ 与 $512$ 的 crop 稳定性和边界处理验证。

Stage 0 的范围结论为：

| 数据用途 | 结论 |
|---|---|
| 周期格点 $L\le512$ 的 MC 参考 | 通过 |
| 从大父场裁 $W=32$ 窗口 | 通过 |
| 从大父场裁 $W=64$ 窗口 | 通过 |
| 把父尺寸 256 用于 $W=128$ 窗口 | 不通过，存在可检测有限父尺寸效应 |
| MVP 训练尺寸 $32,48,64$ | 可以继续使用父尺寸 512 |
| 未来使用 $W=128$ 作为近似无限体窗口 | 应改用父尺寸 512/1024 并重新验证 |

因此，当前结果允许继续到后续 MVP，但不能把所有 crop 尺寸都不加区分地称为“无限体样本”。

## 2. 本地环境

| 项目 | 实测 |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU |
| GPU 显存 | 8188 MiB |
| 系统内存 | 31.7 GiB |
| CPU | 20 个物理核心，28 个逻辑核心 |
| Python | 3.11.7，`D:\anaconda3\python.exe` |
| NumPy / SciPy | 1.26.4 / 1.11.4 |
| Numba / Matplotlib | 0.59.0 / 3.8.0 |
| Stage 0 总产物 | 约 150 MB，不含可随时重建的中间缓存 |

当前 Anaconda 环境中的 PyTorch 在导入 `c10.dll` 时发生 WinError 1114。该问题不影响 Stage 0，但进入 Stage 1 前必须修复或新建干净的 CUDA/PyTorch 环境。

## 3. 实现与测试

项目代码采用 `src` 布局：

- `wolff.py`：周期二维 Ising 的 Numba Wolff cluster sampler；
- `exact.py`：$4\times4$ 全部 $2^{16}$ 个状态的精确枚举；
- `observables.py`：热力学量、FFT 关联、结构因子和局部 Gibbs 校准；
- `diagnostics.py`：IAT、ESS、split $\hat R$ 与自动门禁；
- `crops.py`：非周期 crop 的零填充 FFT 关联估计；
- `pipeline.py`：多链运行、产物落盘与自动报告；
- `plotting.py`：PDF 和 300 DPI PNG；
- `scripts/`：环境检查、Stage 0 运行、结果审计和 crop 验证；
- `configs/`：smoke、本地正式配置和顺序追加配置；
- `tests/`：确定性、精确枚举、FFT 和 crop 关联测试。

最终单元测试结果为：

```text
12 passed
```

测试覆盖：

- 有序态能量为 $-2$，棋盘态能量为 $+2$；
- $G(0)=1$；
- FFT Parseval、能量—最近邻关联和 $S(0)=L^2\langle m^2\rangle$ 恒等式；
- 固定 seed 的 Wolff 逐位可复现；
- $\beta=0$ 时 cluster size 恒为 1；
- Wolff 与 $4\times4$ 精确 Gibbs 期望一致；
- 开放窗口 FFT 关联与暴力枚举一致；
- crop 抽样可复现且不会跨边界 wrap。

## 4. 正式运行

### 4.1 多尺寸 pilot

本地正式配置包含两个温度、五个尺寸和每条件 4 条链。修正后的总运行时间约为 191 秒。所有硬性实现检查通过，但临界 $L=512$ 的一条链在最慢可观测量上的 ESS 为 19.4，低于预设门槛 30，因此状态为 `pass_with_warnings`。

没有降低门槛，而是只对失败条件运行顺序追加实验。

### 4.2 临界 $L=512$ 顺序追加

追加配置使用：

- 4 条新独立链；
- 每链 512 个保存样本；
- 保存样本之间约 2 个固定 sweep-equivalent；
- 与 pilot 不同的 seed。

运行时间约 141 秒，自动状态为 `pass`。各链最小 ESS 约为 126–194。

## 5. 关键物理结果

### 5.1 临界 $L=512$

| 指标 | Monte Carlo | 精确或环面基准 | 解释 |
|---|---:|---:|---|
| 能量/自旋 | $-1.415246$ | $-\sqrt{2}=-1.414214$ | 与热力学极限差约 $0.00103$ |
| Binder $U_4$ | $0.610731$ | $0.6106901$ | 高度一致 |
| $\xi_2/L$ | $0.905521$ | $0.9050488$ | 高度一致 |
| 最小链 ESS | $125.9$ | 门槛 $30$ | 通过 |
| energy split $\hat R$ | $1.00435$ | 门槛 $1.05$ | 通过 |
| $|m|$ split $\hat R$ | $1.00068$ | 门槛 $1.05$ | 通过 |
| 局部 Gibbs 最大频率误差 | $3.2\times10^{-5}$ | 门槛 $0.05$ | 通过；该数值不当作独立-site 置信区间 |

### 5.2 有限尺寸标度

在 $L=32,64,128,256,512$ 上做简单 log-log 拟合：

| 标度关系 | 估计指数 | 二维 Ising 精确指数 |
|---|---:|---:|
| $\langle |m|\rangle\propto L^{-\beta/\nu}$ | $0.1369$ | $1/8=0.125$ |
| $S(0)\propto L^{2-\eta}$ | $1.7333$ | $7/4=1.75$ |

有限样本、较小尺寸和修正标度项会造成剩余偏差，但两条独立标度关系均与临界 Ising 预期一致。

### 5.3 临界指数的窗口敏感性

在 $L=512$ 径向关联上，不同拟合窗口给出：

| 拟合窗口 | $\widehat\eta$ |
|---|---:|
| $4\le r\le16$ | $0.2381$ |
| $4\le r\le32$ | $0.2349$ |
| $4\le r\le64$ | $0.2262$ |
| $4\le r\le128$ | $0.2099$ |

精确值为 $\eta=1/4$。窗口越接近环面尺度，周期有限尺寸效应越会使曲线变平，因此单一宽窗口的 $0.2099$ 不能被解释为采样器产生了错误 universality class。后续模型评价必须预先声明 scaling window，并同时报告窗口敏感性和有限尺寸标度。

### 5.4 两份独立 MC 的关联差异

pilot 与顺序追加使用完全独立的 seeds/chains。标准化曲线差异为：

| 比较距离 | 相对 $L_2$ 差异 |
|---|---:|
| $4\le r\le16$ | $0.00317$ |
| $4\le r\le32$ | $0.00514$ |
| $4\le r\le64$ | $0.00936$ |
| $4\le r\le128$ | $0.01568$ |

这给出了后续模型—MC 比较的自然噪声基线。模型误差必须明显高于或低于这个基线才能作出有意义判断。

## 6. Crop 与父尺寸验证

每个保存的父组态只抽取一个随机 crop，避免把同一父组态中的大量重叠窗口当作独立重复。关联函数使用开放窗口估计，不把 crop 左右或上下边缘错误连接起来。

比较父格点 256 与 512：

| crop | 安全距离 | 父尺寸相对差异 | 噪声校准阈值 | 结论 |
|---:|---:|---:|---:|---|
| $W=32$ | $2\le r\le8$ | $0.01455$ | $0.03670$ | 通过 |
| $W=64$ | $2\le r\le16$ | $0.00136$ | $0.03000$ | 通过 |
| $W=128$ | $2\le r\le32$ | $0.03243$ | $0.03000$ | 不通过 |

如果错误地把 crop 当作周期小环面，在一直到 $W/2$ 的距离范围会产生约 5%–6.6% 的曲线偏差。这证明协议 W 与周期有限格点协议 T 必须使用不同的关联估计，不能混用。

## 7. 对 RTX 4070 的最终判断

### Stage 0

完全可以本地完成，且已经完成。GPU 并未成为限制，因此没有理由为 Stage 0 配置服务器。

### 后续小规模 MVP

修复 PyTorch 后，本地 8GB RTX 4070 可以尝试：

- $L=32$ 的逐 spin full attention；
- 小模型、batch size 1 和 memory-efficient attention 下的 $L=48$ 或 $64$；
- $L=128$ 以上的 axial、local、sparse attention 或 patch 方案。

不现实的本地目标包括：

- 逐 spin full attention 训练 $L\ge128$；
- 逐 spin full attention 批量生成 $L=192$ 或 $256$；
- 同时运行大量模型 seeds 和大样本生成评估。

因此服务器触发条件不是 Stage 0 失败，而是后续坚持大尺寸 full attention，或修复 PyTorch 后最小 $L=64$ 配置仍然 OOM/单 seed 训练超过合理时间。

## 8. 当前停止位置

本轮严格停在 Stage 0，没有开始训练 diffusion 或 Transformer。

进入下一阶段前需要：

1. 修复或新建 CUDA/PyTorch 环境；
2. 将 MVP 训练 crop 限定为 $W\le64$，父场使用 $L=512$；
3. 明确第一版网络使用 full attention、axial attention 还是两者都做；
4. 根据模型评价所需精度决定是否继续增加 MC reference ESS。

所有数值可由以下命令重建：

```powershell
python -m pytest -q
python scripts/run_stage0.py --config configs/stage0_local.json
python scripts/run_stage0.py --config configs/stage0_l512_extension.json
python scripts/validate_crops.py
python scripts/audit_stage0.py
```

