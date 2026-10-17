# Pro Electrochemical Workstation Assistant (DRTexpress) 使用说明文档

## 平台概述

**DRTexpress** 是一款面向电化学阻抗谱（EIS）的高性能弛豫时间分布（DRT）反演分析与原位充放电动力学追踪平台。系统通过内置数学解算引擎 `math_engine.py` 实现高精度的凸二次规划反演，并打通了 **“单谱参数定标/分峰解卷积”**、**“大批量流水线自动化反演与分峰追踪”** 以及 **“原位 GCD-EIS 充放电闭环动力学演变重构”** 的全链条科研工作流。

---

## 安装、运行与测试

```powershell
# 1) 安装依赖（任选其一）
pip install -r requirements.txt
pip install -e .            # 或：可编辑安装，随后可直接运行 drtexpress

# 2) 启动界面
python main.py              # 或（安装后）drtexpress

# 3) 运行测试（140+ 项，含端到端回归；无显示环境用 offscreen）
python -m pytest

# 4) 无头命令行（不需要 Qt，适合脚本化批处理与回归）
python drtcli.py inspect <file>...            # 数据体检：解析判断 + Lin-KK 结论 + 去点建议
python drtcli.py invert --config <模板.txt> --input <文件或目录>... --output <目录> [--prefix P] [--jobs N] [--robustness]
#    退出码：0 全部成功 / 1 有文件被跳过 / 2 致命错误（模板非法或没有可处理文件）
#    --jobs N：并发处理文件（优先进程池，受限环境自动退回线程池）。结果与串行逐值一致。
#    （GUI 批量模块的 Jobs 微调框与此走同一份实现 core/parallel，默认 1 = 串行）
#    Ctrl+C 会先收尾：已完成的谱仍写出汇总表，退出码 130（128+SIGINT）
#    --robustness：额外评估峰稳健性（每谱约 9 次反演，约 3~5 秒）
#    --preset "名字"：用参数预设代替模板（drtcli presets 可列出全部）
#    --resume：断点续跑 —— 跳过汇总表里已完成的谱，只补做剩下的
#              （配置与上次不同会自动整批重跑，避免把不同参数的结果混在一起）
#    实测 6 谱：--jobs 1 = 28.1 s，--jobs 4 = 11.5 s（2.44×，线程池退回路线）
```

每次批量输出目录里都会写三份**复现记录**（前两份给人看/给程序读，第三份让目录变成"项目"）：

* `Session_Info.txt`：UTC 时间、git 提交号、python/numpy/scipy 等版本、本次生效的配置、产物清单；
* `Session_Parameters.txt`：可直接被程序读回的配置模板（下次 `--config` 直接用它即可复现）；
* `Project_Manifest.json`：机器可读的**项目清单**（配置 + 指纹、输入文件绝对路径、产物、计数、
  git 提交、环境）—— 于是这个目录可以被**验证 / 重跑 / 对比**：

```powershell
drtcli project verify  <目录> [--config 模板 | --preset 名字]   # 参数是否一致、产物是否齐全、版本是否兼容
drtcli project rerun   <目录> [--output 新目录] [--jobs N]      # 用记录的配置与输入一键重跑
drtcli project compare <目录A> <目录B> [--tolerance 1e-9]       # 逐谱逐列对比"改了参数结果变没变"
```
  说明：`verify` 里 git 提交变了只给**警告**（结果可能不同，但不是错误）；清单记的是文件名与路径，
  **不是数据内容哈希** —— 底层谱文件被改过的话验证不会发现。

面积归一化：在模板里设置 `Area_cm2`（电极面积，0 = 关闭）后，汇总表会**追加**
`R_inf_Ohm_cm2` / `R_Peak_i_Ohm_cm2` / `R_Total_Pol_Ohm_cm2` 等列，DRT 曲线文件追加
`Gamma_Ohm_cm2`。原始列始终是实测单位（下游与既有习惯不受影响）。

不确定度：

* 单谱模块的 `Confidence Interval` 下拉提供的选项：
  * **`Marginalized Lambda (Evidence)`**（**推荐用于投稿**）：把"λ 也是估出来的"算进去 ——
    先按证据 `log p(b|λ)` 得到 λ 的后验权重，再把各 λ 的条件后验按权重混合、取混合分布的分位数。
    因此区间比任何单个 λ 处的条件区间更宽（实测约 **1.4×**）且不对称。诊断给出
    `evidence_lambda_map`（已换算回求解器单位的 λ）、`lambda_ci_95`、`lambda_spread_decades`、
    `lambda_at_grid_edge`（λ 被网格边界卡住时报警）、`evidence_*_width_median`（加宽倍数）。
    代价：**约 +0.1 秒**（实测 0.50 s vs 基线 0.39 s；需 25 次 260×260 后验分解）。
  * **`Bayesian Covariance`**：线性高斯模型 + 高斯先验下由后验协方差 `Σ = σ²(AᵀA + λL)⁻¹`
    给出 ±1.96σ 可信带（基函数框架下经 `ΦΣΦᵀ` 传播到 γ），并报告**有效自由度**与噪声方差。
    噪声方差用**有效自由度校正**（`σ² = RSS/max(N − tr(AᵀA·H⁻¹), 1)`）：DRT 系统通常欠定
    （N≈90 < n_params≈260），朴素估计 `RSS/max(N−n_params,1)` 的分母会被钳到 1、
    实测偏大 60 倍，使带宽整体放大数倍。诊断里同时给出 `noise_sigma_sq_raw` 便于核对；
  * **`Bayesian Posterior Sampling`**：从同一后验抽 2000 个样本、截断到非负后取 2.5%/97.5%
    分位数——γ 有非负约束，靠近 0 的位置真实分布是偏斜的，这条路径给出的区间**非对称**，
    比 ±1.96σ 更贴合实际；
  * **`Bootstrap Wild`**：残差乘 ±1 随机权重后重解（异方差数据比残差重抽更合适）；
  * `KKT Active Set` / `Bootstrap Residuals` 为早期实现，保留以便对比。
* 所有区间路径都用**固定随机种子**，同一数据同一配置每次运行结果逐位一致；
  诊断里会写明区间来源（`ci_source`）。
* `Marginalized Lambda` 的三条诚实边界：
  1. 罚矩阵 `L` 是奇异的，用一个小 `ridge` 变成 proper 先验 —— 证据对该 ridge 有依赖，属模型假设；
  2. 证据只在**无约束**高斯模型下有定义；区间按"**约束解的 Laplace 近似**"给出：以实际解为中心，
     宽度与不对称来自后验形状，同时保留 λ 之间的系统位移。（无约束后验的峰值明显低于带非负约束的解
     —— 实测峰值 228 vs 393 —— 直接把无约束后验当分布会得到**包不住解**的区间。）
  3. 噪声方差用**有效自由度**校正：DRT 系统通常欠定（N≈90 < n_params≈260），
     `RSS/max(N−n_params,1)` 的分母被钳到 1，实测给出 `σ²=12.2` 而真实约 `0.25`，
     会把证据整体推向过度正则；校正后为 `0.195`。
* 说明：这里的后验抽样是**解析抽样**（从闭式高斯后验独立抽 2000 个样本），
  **不是 MCMC**。本项目不含任何 MCMC / 采样链实现，也不计划引入。


矢量图导出：
* `🖼️ Export Current Figure`：导出当前视图为 SVG / PDF（矢量）或 600 dpi PNG；
* `🗂️ Export All Views`：一次导出**一整套**（Nyquist / Bode 幅值 / DRT / 分峰 / K-K 残差），
  文件名形如 `EIS-p-1_3_drt.svg`；**没有数据的视图直接不参与**（不会导出空图），
  某个视图渲染失败会跳过它、继续导出其余并提示；导出结束自动恢复你原来在看的视图。

图上标注：做过**峰稳健性评估**之后，被判为非稳健的峰会在 DRT 图上用橙色虚线 + ✕ 标出
（图例里合并成一条 `Non-robust peak (N)`，网格范围外的峰不画以免拉爆坐标轴）。

开发说明：

* 测试配置在 `pytest.ini`；`conftest.py` 提供 `qapp`（无头 Qt）与 `tmp_workdir` 夹具。
  夹具刻意不使用 pytest 的 `tmp_path`：部分 Windows 环境下 `tempfile.mkdtemp()` 生成的目录
  连创建进程都无法访问，而 `os.makedirs` 正常，故测试自建临时目录并在同进程内清理。
* 代码分层：`core/`（配置 schema、唯一反演引擎、Lin-KK、统一读取层、数值内核）与
  `modules/`（五个界面模块）。界面只调用 `core` 的公开函数，不自己实现数值逻辑。
* CI：`.github/workflows/tests.yml` 在 Python 3.10 / 3.12 上以 `QT_QPA_PLATFORM=offscreen` 跑全量测试。
* `tools/convert.py` 是与主程序无关的独立小工具（两列互换），不随包分发。

---

## 核心物理框架与配置匹配准则 (重要)

在执行 DRT 反演前，需要根据选用的数学框架（Framework）与基函数类型（Basis Type）匹配对应的寄生元件开关（$L_0$ 电感与 $C_0$ 电容），以确保阻抗矩阵的条件数稳定并符合物理规律：

* **离散正则化 (Discrete Regularization)**：
* **无需勾选电感与电容**（保持 `Fit Inductance (L0)` 与 `Fit Capacitance (C0)` 关闭）。
* 离散网格差分算子本身通过非负截断对高低频残差具备吸收缓冲能力，不开启 $L_0/C_0$ 可避免纯离散矩阵因高频超调引发的边界伪峰或病态解。


* **基函数框架 (Basis Functions) 搭配高斯基 (Gaussian)**：
* **建议同时勾选电感与电容**（开启 `Fit Inductance (L0)` 与 `Fit Capacitance (C0)`）。
* 连续高斯基函数具有固定的钟形衰减特征，无法直接外推拟合电缆寄生电感引入的高频正虚部尾随段，以及扩散/几何电容引入的低频超平缓虚部上翘。开启 $L_0$ 与 $C_0$ 离散基底后，数学引擎会在映射矩阵中构建专属的预条件缩放列，从而在完全解耦寄生效应的前提下，提炼出纯净、无尾随畸变的材料本征高斯 DRT 谱。



---

## 核心架构与功能流向

```
[单谱分析 (Single DRT)] 
       │
       ├─► 频段裁剪、框架/元件匹配、ECM 等效电路初值计算
       ├─► 交互式伪 Voigt 分峰解卷积 (鼠标拖拽/滚轮微调 FWHM)
       └─► 导出 *_Parameters.txt 模板 (含物理模型、频段与峰位初值)
                 │
                 ▼
[批处理流水线 (Batch DRT)]
       │
       ├─► 继承 Single 模板 (L0, C0, 频段, 峰位初值)
       ├─► 自动化过滤 EIS 文件 (按 p/n 与序号时序排序)
       ├─► 批量求解 DRT 并自动按初值追踪分峰阻抗 (R_1 ~ R_N)
       └─► 生成标准化每谱多列 CSV 与全局汇总大表 (Batch_DRT_Summary_Report.xlsx)
                 │
                 ▼
[原位重构分析 (In-Situ GCD-EIS)]
       │
       ├─► 扫描拼接原位分段 GCD 文件，重构完整充放电电压/容量轨迹
       ├─► 挂接 Batch DRT 汇总大表或谱图结果
       └─► 沿连续反应坐标 (2V -> 4V -> 2V 或 0 -> Max -> 0) 可视化极化动力学演变

```

---

## 快速上手与操作指南

### 1. 单谱高级分析模块 (Advanced Single DRT Analysis)

用于对典型状态下的单一 EIS 谱图进行精确反演、物理参数验证及分峰模板定标。

#### 操作步骤：

1. **加载数据**：点击 **`📂 1. Load EIS Data`**，选择待分析的阻抗文件（`.txt` 或 `.csv`，至少包含 `Freq, Z', Z''` 三列）。
2. **频段裁剪 (可选)**：在 `Frequency Range Trimming` 中设定 `f Min` 与 `f Max`，点击 **`✂️ Apply Frequency Trimming`** 剔除高频感抗或超低频弥散噪声点。
3. **物理与算法配置**：
* **框架与寄生元件匹配**：
* 若 Framework 选择 **`Discrete Regularization`**，**无需勾选** `Fit Inductance (L0)` 与 `Fit Capacitance (C0)`；
* 若 Framework 选择 **`Basis Functions`** 且 Basis 选择 **`Gaussian`**，**需要勾选** `Fit Inductance (L0)` 与 `Fit Capacitance (C0)`。


* **核心模式**：选择 `Standard DRT` 或 `Bayesian DRT`。
* **数据源**：可选 `Combined Re-Im Data`（联合优化）、`Re Data`（仅实部）或 `Im Data`（仅虚部）。
* **正则化算法**：选择 `Elastic Net`（弹性网络）、`Standard L2` 或 `TV Regularization`（全变分约束）；勾选 `Enable GCV for Optimal λ` 实现自适应超参数寻优。


4. **执行全局反演**：点击 **`⚡ 2. Run Global Inversion`**，完成后系统自动在视窗呈现 $\gamma(\ln\tau)$ 弛豫时间分布曲线。
5. **K-K 依从性检验**：点击 **`🛡️ 2.1 Run K-K Consistency Check`**，系统执行 **Lin-KK** 检验
（Schönleber 2014）：用按 |Z| 加权的非负最小二乘拟合一串 RC（Voigt 网络）+ 可选电感，
该模型**按构造即 K-K 合规**，因此残差反映的是数据本身的因果性 / 线性 / 稳态性，而不是某个 DRT 模型的失配。
* 只需要实测谱，**不必先完成反演**；检验频段沿用当前 `f Min / f Max` 设置。
* 判据：相对残差 RMS ≤ **1%**（容差带在图上以绿色区间与虚线标出），平台日志给出 `PASS / FAIL`。
* 注意：Lin-KK 检验的是实虚部之间的内部一致性，不判断物理合理性——虚部整体反号仍可能通过。
6. **交互式分峰解卷积**：
* 设定峰数或在右侧 `Peak Deconvolution` 视窗内通过交互微调：
* **Shift + 鼠标左键** 或 **双击空白处**：添加新峰；
* **鼠标左键拖拽菱形标记**：微调峰位时间常数与峰高；
* **鼠标悬停于峰位上方滚动滚轮**：微调半峰全宽（FWHM / $\sigma$）；
* **鼠标右键单击菱形标记**：删除指定峰。


* 点击 **`🏔️ 3. Run Peak Deconvolution`**，系统采用多重伪 Voigt（Pseudo-Voigt）函数执行非线性拟合，并对各峰面积积分提炼极化阻抗。

#### 分峰模型与峰数选择（可选）

* **Peak Shape**：默认 `Pseudo-Voigt`（经验峰形，行为与此前一致）；
  可选 **`ZARC (Cole-Cole)`** 物理核——对应 `Z = R/(1+(jωτ₀)^α)` 的解析 DRT 峰形
  `γ(lnτ) = (R/2π)·sin(απ)/(cosh(α·(lnτ−lnτ₀)) + cos(απ))`。
  它的好处是**峰面积直接就是该支路电阻 R**（`∫γ dlnτ = R`），且会给出物理上有意义的
  Cole-Cole 指数 α；代价是峰形受限，若真实分布偏离 ZARC 形态，拟合优度可能低于经验峰形。
  选择会写进 `*_Parameters.txt`（`Peak_Model`）并被批量模块继承。
* **Peak Count**：`Manual` 用你指定的峰数；`Auto (BIC)` 会在 1~N 之间按 BIC 自动选择峰数，
  并在平台日志里打印每个候选的 R²、AIC、BIC 对照表，方便你判断"到底几个峰"。
* 无论选哪种，界面交互（拖拽峰高/峰位、滚轮改宽度）与 ECM 看板都照常可用：
  峰参数矩阵前三列在两种模型下语义一致（峰高、ln τ₀、等效宽度）。

#### 参数预设（一键套用常见场景）

单谱面板的 `Preset` 下拉列出**内置预设**与**用户预设**：

| 预设 | 适用 |
|---|---|
| 锂电-常规 (Standard DRT) | 离散网格 + GCV 选 λ，开 L0、关 C0；先用它看全貌 |
| 高阻/固态-稳健 (Robust) | Huber 稳健加权 + 基函数 + L0/C0，低频易有坏点的体系 |
| 投稿-严格不确定度 (Publication) | λ 边缘化可信区间 + ZARC 物理核 + BIC 自动选峰数（较慢但更经得起审稿） |

* 选中即套用到面板；`💾 Save Preset` 把当前面板参数存成用户预设
  （存在 `%APPDATA%\DRTexpress\presets.json`，同名会覆盖内置预设）；
* 命令行：`drtcli presets` 列出全部，`drtcli invert --preset "名字" --input ... --output ...`
  直接用它跑批（`--config` 与 `--preset` 二选一）；
* **诚实的边界**：预设是"合理的起点"，不是标定过的推荐值；另外界面表达不出来的设置会被
  **明确提示**（例如贝叶斯模式下框架被强制为"离散"，预设里若写 Basis Functions 会告诉你
  "预设未完全套用"），而不是静默忽略。

#### 稳健噪声模型（抑制坏频点）

单谱面板的 `Noise Model` 下拉：

* **`Gaussian`**（默认）：等方差高斯假设，行为与之前完全一致；
* **`Huber (robust)`**：IRLS 加权 —— 权重 `w_i = 1（|r_i| ≤ k·s）` 否则 `k·s/|r_i|`，
  尺度 `s = 1.4826·MAD(r)`（中位绝对偏差，对离群点稳健）。λ 仍由初始 GCV 选定。
  `Huber k` 默认 `1.345`（对应高斯下 95% 效率），可在界面调。

适用场景：低频漂移、接触不良、仪器跳点造成的一两个坏点。
判据要这样看才正确：**稳健加权会主动"放弃"坏点，所以"整体 RMS 变差"是正常的** ——
该看的是①**好点上的残差更小**、②坏点上的残差更大（解不追随坏点）。
诊断会给出 `robust_weights`（逐点权重，Re/Im 拼接）、`n_downweighted`（权重 < 0.5 的点数）
与 `robust_iterations`；汇总表多出 `Downweighted_Points` 列，并在 `Quality_Flags` 里提示 `降权频点(N)`。

#### K-K 检验的可执行结论

Lin-KK 不只给 PASS/FAIL，还会给出：

* **残差趋势检验**：Spearman 秩相关判断残差是随机散布还是随频率有**系统性趋势**。
  判据 `|ρ| ≥ 0.4 且 p < 0.05`（偏敏感是刻意的："漏报真实问题"比"多提醒一次"代价更大）。
  有系统性趋势通常意味着数据本身有问题（漂移/非稳态/非因果），**去点也救不回来**。
* **去点建议**：`suggest_point_drops()` 逐步去掉残差最大的点，找出让检验通过的**最小点集**，
  最多调用 `k_max + 1` 次 Lin-KK（成本有上限），并给出去掉前后的 RMS。
* **`drtcli inspect <file>`** 现在是一次数据体检：打印解析判断 + Lin-KK 结论 +
  去点建议（仅在未通过且无系统性趋势时给出，避免噪声）。



点击 **`🔍 Assess Peak Robustness (λ × band)`**：在 λ（×0.1 / ×1 / ×10）与频段（原带宽 / 收紧 1.3 / 1.6）
的 3×3 网格上重跑反演，再对每个峰检查三条判据：

| 判据 | 含义 | 默认阈值 |
|---|---|---|
| 存活率 | 有多少次运行里该峰仍达到参考峰高的一半以上 | ≥ 60% |
| 峰位漂移 | 峰位（十年为单位）在各次运行中的离散度 | ≤ 0.30 十年 |
| 面积范围 | 峰位窗口内积分的面积区间（用于给出"面积 ± 范围"） | 仅报告 |

任一不满足即判为**非稳健**，日志里直接列出"哪个峰、为什么"。
默认 9 次反演、约 3~5 秒；评估在 worker 线程里跑，界面不冻结，可随时点 `⏹ Cancel` 取消（已算完的运行仍用于统计，报告会标记为部分结果）。
命令行对应 `drtcli invert --robustness`，汇总表会多出
`Robust_Peaks` / `Fragile_Peaks` / `Min_Peak_Survival` / `Peak_Stability_Note` 四列，
并给存在非稳健峰的谱打上 `Quality_Flags = 存在非稳健峰(N)`（便于批量筛选）。

注意：命令行带 `--robustness` 时，每谱耗时约 ×10（9 次反演），大批量请配合 `--jobs` 使用。

#### 断点续跑（Resume）

GUI 批处理面板勾选 `Resume`（命令行 `--resume`）后：

* **进度记录就是已有的汇总表**，不引入额外状态文件 ——`DRT_Summary` 页里的文件名 = 已完成，
  `Skipped` 页会被继承（跳过清单按文件名去重，以最新原因为准）；
* 只补做剩下的谱，最终汇总表是**并集**（`Sequence` 保持原始文件序号），
  且**结果与一次跑完逐值一致**（有测试逐列比对）；
* **配置变了就拒绝续跑**：与 `Session_Parameters.txt` 快照比对，不一致时整批重跑并提示 ——
  否则会把不同参数的结果混进同一张表，这比慢一点危险得多；
* 汇总表里有行但曲线文件缺失的谱，视为未完成并重新计算（可能上次写到一半）；
* 与"取消"配套：取消留下的部分汇总表，正好是下次续跑的输入。


7. **查看等效电路看板**：在右侧下拉菜单中选择 **`Equivalent Circuit (ECM Parameters)`**，直观查看当前谱图的电路拓扑形式（如 $L_0 + R_s + (R_1 \parallel C_1) + \dots + C_0$）及欧姆阻抗、各支路阻抗 $R_k$、特征电容 $C_k$ 与特征频率 $f_0$。
8. **模块化独立文件导出**：点击绿色的 **`📦 Select & Export Result Files...`**，在弹出的复选对话框中勾选需要生成的文件（支持 `.txt` 与 `.csv`）：
* `*_DRT_Peaks.txt`：多列矩阵（`Tau_s, Log_Tau, Freq_Hz, Gamma_DRT, Peak_1 ~ Peak_N`），可直接拖入 Origin 绘图。
* `*_ECM_Model.txt`：等效电路元件明细表。
* `*_KK_Residuals.txt`：Lin-KK 检验残差（文件头 `#` 行含 `PASS/FAIL`、容差、残差 RMS 与判据模型参数）。
* `*_EIS_Fit.txt`：实验点与反演重构阻抗点。
* `*_Parameters.txt`：**完整反演配置与锁定的分峰模板**（供批量模块继承）。



---

### 2. 批量流水线模块 (EIS-DRT Batch Pipeline)

用于大批量测试谱图的自动化清洗、反演、分峰追踪与多维原位制图。

#### 操作步骤：

1. **数据预处理与提取**：
* 在 `1. Raw EIS Data Input` 中点击 **`📂 Select Raw Data Files...`** 批量载入测试原始文件。
* 在 `2. Preprocessing Extraction` 中指定输出目录、前缀及格式，点击 **`⚙️ Execute Preprocessing (Clean Data)`** 完成数据清洗与格式标准化。


2. **挂接单谱配置模板**：
* 点击 **`📥 Load Parameters File (*.txt)`**，选择在单谱模块导出的 `*_Parameters.txt` 文件。
* **模板必须带 `Schema_Version`**（当前为 2）。旧版本导出的模板、缺字段、键名拼错或取值非法的模板会被**明确拒绝并弹窗**，
  系统**不会**替用户猜默认值——这是为了保证单谱与批量用同一套物理模型。
* 状态栏将高亮提示：`Active Template: N Peaks Locked`，批量解算引擎将自动继承该模板的物理模型（$L_0, C_0$、扩散模型开关）、频段裁剪范围与分峰初始值。


3. **执行批量流水线**：
* 点击 **`🚀 Execute Batch DRT Pipeline`**。
* 系统会自动过滤输入文件（仅处理以 `EIS`/`eis` 开头的文件，剔除 GCD 与配置文件），并按 **`p`（充电 $1 \to N$） $\to$ `n`（放电 $1 \to N$）** 的物理测试阶段与自然序号严格递增排序处理。
* 处理完毕后，在目标文件夹内自动生成：
* 各谱图独立的四列 Origin 数据文件（`*_DRT.csv`）；
* 全局动力学演变大表 **`Batch_DRT_Summary_Report.xlsx`**：
* `DRT_Summary` 页：汇总每谱的 $R_\infty$、$L_0$、$\lambda$、追踪得到的各峰分阻抗 $R_1, R_2, \dots$，
  以及**点数记账与拟合质量**（`Points_Used` / `Points_Dropped` / `Residual_RMS_Ohm` / `R2`）；
* `Skipped` 页：被跳过的文件及其原因（解析失败、行数不足、求解失败等），避免"少了谁"无从查起。




4. **多谱叠加多维可视化**：
* 右侧视窗支持 `EIS Data Overlay`（阻抗谱叠加）与 `DRT Results Overlay`（弛豫时间分布叠加）。
* 渲染模式提供：
* **Plane Curve (平面曲线)**：多曲线半对数叠加；
* **2D Map (二维等高线图)**：展现阻抗峰强随循环步数的云图演变；
* **Ridge Plot (山脉图)**：三维级联错位瀑布填充展现。


* 支持自由切换学术配色（Coolwarm, Viridis, Plasma, Rainbow 等）并微调高宽比（`Ratio H:W`）。



---

### 3. 原位充放电-阻抗重构模块 (In-Situ EIS-GCD Curve Reconstructor)

将恒流充放电（GCD）的电位/容量轨迹与批量 EIS-DRT 动力学反演参数沿时间坐标融合对齐。

#### 操作步骤：

1. **扫描 GCD 数据**：点击 **`📂 Select GCD Folder (Auto Scan)`**，系统自动检测并按充放电阶段与序号排序所有的原位分段 GCD 文件（如 `GCD-p-1.csv`, `GCD-n-30.csv`）。
2. **设定电池电化学参数**：填入活性物质质量（`Active Mass (mg)`）及充放电电流（`Manual Current (A)`，设为 0 时自动从文件头解析 `Current (A) = ...`）。
* 读不到电流时不写入任何容量数值（留空）并在日志中提示，绝不用 0 冒充。
* 比容量按充放电方向累加（mAh/g）：充电段递增、放电段回退，因此容量横轴天然呈现 `0 → Max → 0`。
3. **关联 Batch DRT 结果**：点击 **`📥 Link Batch DRT Output Folder...`**，选取包含 `Batch_DRT_Summary_Report.xlsx` 的批量结果目录。
* 挂接按**文件名键**（阶段 + 序号）进行：`EIS-p-3.csv` 只会绑定到 `GCD-p-3.csv`；对不上的谱会被跳过并在日志中列出，**不会**退化成按行号取模。
4. **峰归属核对（建议）**：在 `4. Peak Assignment` 中指定哪个分峰对应 $R_{\text{SEI}}$ / $R_{\text{ct}}$ / $R_{\text{diff}}$（默认 峰1→SEI、峰2→CT、峰3→diff），改动会立即重算演变曲线。峰数不足 2 个时 $R_{\text{ct}}$ 取唯一峰；$R_{\text{pol}}$ 始终为各分峰之和（再加显式扩散项）。
5. **生成演变轨迹**：点击 **`⚡ Generate In-Situ GCD & Impedance Evolution`**，平台按文件键把阻抗测试点嵌入到充放电曲线的对应电压与荷电状态（SOC）节点上。
6. **多维演化展示模式**：
* **Full In-Situ GCD Profile**：完整重构的原位充放电曲线（横轴可切换为时间或比容量）。
* **Impedance Evolution vs. Voltage (Continuous 2V -> 4V -> 2V)**：
* 横坐标按真实充放电反应坐标展开（充电：$V_{\min} \to V_{\max}$，放电：$V_{\max} \to V_{\min}$）；
* **充电过程标为红色，放电过程标为蓝色**，消除来回折叠重叠；
* 同图展示欧姆阻抗 $R_{\text{ohm}}$、极化阻抗 $R_{\text{pol}}$、电荷转移阻抗 $R_{\text{ct}}$ 与固态电解质界面相阻抗 $R_{\text{SEI}}$ 的连续演化，并按所选的峰归属绘制。


* **Impedance Evolution vs. Capacity (Continuous 0 -> Max -> 0)**：
* 横轴按真实容量展开（$0 \to Q_{\max} \to 0$），直观反映阻抗随电池脱嵌锂/钠深度的变化规律。


* **Kinetic Resistance Ratios (Continuous Charge -> Discharge)**：
* 展现电荷转移阻抗占总极化阻抗的比例（$R_{\text{ct}} / R_{\text{pol}}\,\%$）在整个充放电过程中的动态主导地位。


* 若汇总表不含分峰结果，动力学曲线在画布上显示"不可用"提示并保持留空（不会画出 0 或占位数值）。





6. **导出综合报告**：点击 **`💾 Export Batch Evolution Report (.xlsx)`**，导出包含完整时序 GCD 数据与动力学阻抗演化数据的联合 Excel 文件。

---

## 输入数据格式规范

平台对输入文件的格式具备高容错性，支持 Tab 制表符、逗号或空格分隔的文本文件（`.txt`, `.csv`, `.dat`），自动忽略以 `#` 或 `%` 开头的注释行。

| 模块 | 必须包含的数据列 (按列顺序) | 命名推荐规范 |
| --- | --- | --- |
| **单谱 EIS** | `Frequency (Hz)`, `Z_real (Ohm)`, `Z_imag (Ohm)` | 任意英文文件名，如 `Sample_01.txt` |
| **批量 EIS** | `Frequency (Hz)`, `Z_real (Ohm)`, `Z_imag (Ohm)` | `EIS-p-1.csv`, `EIS-p-2.csv`（充电），`EIS-n-1.csv`（放电） |
| **原位 GCD** | `Time (s)`, `Potential (V)`（文件头可包含 `Current (A) = ...`） | `GCD-p-1.csv`, `GCD-n-1.csv` |

---

## 常见问题与注意事项 (FAQ)

1. **为什么在离散正则化下勾选电感/电容反而容易报错或平坦？**
* 离散差分矩阵属于有限差分逼近，若同时引入 $L_0$ 与 $C_0$ 且数据频段边缘有噪声，离散列条件数急剧变差，GCV 可能会将 $\lambda$ 选到极大值导致曲线过度平滑。因此，**离散正则化务必保持电感与电容关闭**。


2. **为什么高斯基函数（Gaussian）必须搭配电感与电容？**
* 高斯函数本身是紧支衰减曲线，如果高频存在正感抗或低频有平缓电容弥散，高斯基函数无法将其吸收，反演算法会尝试用多个虚假的极窄高斯峰去拟合感抗尾巴。**开启 $L_0$ 与 $C_0$ 能精准把寄生回路阻抗剥离到离散变量中**，从而保证提取出的 DRT 高斯峰均为电池材料自身的本征反应。


3. **为什么批量处理时部分文件被跳过？**
* 批处理模块内置了严格的防混淆机制，默认仅提取以 `EIS` 或 `eis` 开头的文件，自动过滤掉充放电 GCD 文件、参数配置文件（`*_Parameters.txt`）以及上一轮生成的汇总表。
* 被跳过的文件（解析失败、有效行数不足、求解失败、频段裁剪后点数不足等）会**带原因**写入汇总表的 `Skipped` 页，并在日志中列出，不会再静默消失。


4. **为什么批处理生成的各峰阻抗是空的（NaN）而不是 0？**
* 必须在单谱模块中完成 **`🏔️ 3. Run Peak Deconvolution`** 分峰，并导出包含 `[Peak_Deconvolution]` 节的参数文件。若载入的参数文件未包含分峰信息，批量模式仅执行纯 DRT 谱反演，不触发自动分峰追踪。
* 此时原位模块的动力学分项**留空（NaN）**并在画布上提示不可用——留空是刻意的：宁可显示"无数据"，也不写入无法分辨真假的占位数值。


5. **为什么 K-K 检验提示 FAIL？**
* Lin-KK 的相对残差 RMS 超过 1% 表示数据在实虚部关系上不自洽，常见原因：电极/连接线松动或漂移、体系随时间变化（非稳态）、扰动幅值过大（非线性）、量程溢出。
* 反过来，**整体反号不会**被判为 FAIL：那对应另一个因果系统，属于接线极性问题，需要人工判断。


6. **单谱与批量的结果为什么必须一致？**
* 两者共用同一个反演引擎（`core/inversion.py`），参数也来自同一份 schema（`*_Parameters.txt` 带 `Schema_Version`）。
  如果你发现同一份数据在两边算出的 $R_\infty$ 或 $\gamma$ 不同，那是缺陷而不是特性，请连同数据一并反馈。



5. **分峰解卷积时提示不收敛或初值偏移过大？**
* 建议先在单谱模块通过鼠标拖拽与滚轮微调将各特征峰的中心时间常数 $\tau_0$ 和宽度 $\sigma$ 调整到与原始 DRT 曲线大致吻合，然后再点击分峰或导出模板，以提供高精度的非线性拟合初始猜测。