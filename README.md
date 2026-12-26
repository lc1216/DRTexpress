# Pro Electrochemical Workstation Assistant (DRTexpress) 使用说明文档

## 平台概述

**DRTexpress** 是一款面向电化学阻抗谱（EIS）的高性能弛豫时间分布（DRT）反演分析与原位充放电动力学追踪平台。系统通过内置数学解算引擎 `math_engine.py` 实现高精度的凸二次规划反演，并打通了 **“单谱参数定标/分峰解卷积”**、**“大批量流水线自动化反演与分峰追踪”** 以及 **“原位 GCD-EIS 充放电闭环动力学演变重构”** 的全链条科研工作流。

---

## Windows 双击 / cmd 启动（无需打包 exe）

项目自带两个 `.cmd` 启动器，直接运行源码，不依赖 PyInstaller 打包产物：

* **`Start-DRTexpress.cmd`**：双击或在 cmd 中运行，启动图形界面；后面的参数会原样传给 `src\main.py`。
* **`drtcli.cmd`**：无头命令行包装（等价于 `python src\drtcli.py ...`），例如：

  ```cmd
  drtcli.cmd presets
  drtcli.cmd invert --config Template_Parameters.txt --input <EIS 文件或目录> --output out --jobs 4
  drtcli.cmd project verify out
  ```

两者共用 `scripts\launch.cmd` 查找可用的 Python 环境，按以下顺序逐个探测（每个候选都会先导入一次真实入口，缺依赖的会被跳过）：

1. 环境变量 `DRTEXPRESS_PYTHON`（显式指定的 `python.exe` 路径）；
2. 项目内 `.venv\Scripts\python.exe`、`venv\Scripts\python.exe`、`runtime\python.exe`；
3. conda 环境（默认名字 `ml`，可用 `DRTEXPRESS_CONDA_ENV` 改；搜索 `D:\anaconda`、
   `%USERPROFILE%\anaconda3|miniconda3`、`%LOCALAPPDATA%\anaconda3|miniconda3`、
   `C:\ProgramData\anaconda3|miniconda3`、`C:\anaconda3`）；
4. 当前激活的 conda 环境（`CONDA_PREFIX`）；
5. `py -3` 启动器或 PATH 上的 `python`。

全部失败时会提示如何安装依赖或设置 `DRTEXPRESS_PYTHON`。出错时窗口会暂停以便查看错误；脚本/CI 可设
`set DRTEXPRESS_NO_PAUSE=1` 关闭暂停。排障时 `set DRTEXPRESS_DRY_RUN=1` 只打印最终选用的 Python 与入口命令、不实际启动。

---

## 安装、运行与测试

```powershell
# 1) 安装依赖
pip install -r packaging\requirements.txt

# 2) 启动界面
python src\main.py          # 或直接用 Start-DRTexpress.cmd

# 3) 运行测试（配置文件在 tests\pytest.ini，需用 -c 指定）
python -m pytest -c tests\pytest.ini              # 快集（跳过标记为 slow 的重测试）
python -m pytest -c tests\pytest.ini -m "slow or not slow"   # 全量 —— 提交/合并前跑这条
#   注意：PowerShell 会把 -m "" 里的空字符串吞掉（报 "expected one argument"），
#   所以这里写成语义等价的 "slow or not slow"。cmd/bash 下 -m "" 也可以。
python -m pytest -c tests\pytest.ini -m slow       # 只跑重测试

# 3b) 静态检查与覆盖率（两者都是 stdlib 实现，不需要装 ruff/coverage；
#     装了的话 packaging/pyproject.toml 里已配好 ruff 规则）
python tools/lint_probe.py     # 未使用 import / 宽泛吞异常 / 库内 print
python tools/coverage_probe.py # 行覆盖率（sys.settrace；默认跑快集）

# 4) 无头命令行（不需要 Qt，适合脚本化批处理与回归）
python src\drtcli.py inspect <file>...            # 数据体检：解析判断 + Lin-KK 结论 + 去点建议
python src\drtcli.py invert --config <模板.txt> --input <文件或目录>... --output <目录> [--prefix P] [--jobs N] [--robustness]
#    退出码：0 全部成功 / 1 有文件被跳过 / 2 致命错误（模板非法或没有可处理文件）
#    --jobs N：并发处理文件（优先进程池，受限环境自动退回线程池）。结果与串行逐值一致。
#    （GUI 批量模块的 Jobs 微调框与此走同一份实现 src/core/parallel，默认 1 = 串行）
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

* 目录布局：根目录只保留 `.gitignore`、Markdown 文档与 `.cmd` 启动器；
  Python 源码在 `src/`（`main.py`、`drtcli.py`、`core/`、`modules/`、`style/`），
  测试与 pytest 配置在 `tests/`（`conftest.py`、`pytest.ini`），依赖与打包配置在
  `packaging/`（`requirements.txt`、`pyproject.toml`、`DRTexpress.spec`、运行时钩子），
  使用手册在 `docs/`。
* 测试配置在 `tests/pytest.ini`；`tests/conftest.py` 把 `src/` 加入 `sys.path`，并提供 `qapp`（无头 Qt）与 `tmp_workdir` 夹具。
  夹具刻意不使用 pytest 的 `tmp_path`：部分 Windows 环境下 `tempfile.mkdtemp()` 生成的目录
  连创建进程都无法访问，而 `os.makedirs` 正常，故测试自建临时目录并在同进程内清理。
* 代码分层：`src/core/`（配置 schema、唯一反演引擎、Lin-KK、统一读取层、数值内核）与
  `src/modules/`（五个界面模块）、`src/style/`（绘图样式）。界面只调用 `core` 的公开函数，不自己实现数值逻辑。
* CI：`.github/workflows/tests.yml` 在 Python 3.10 / 3.12 上以 `QT_QPA_PLATFORM=offscreen` 跑全量测试。
* `tools/convert.py` 是与主程序无关的独立小工具（两列互换），不随包分发。

---

## 界面提示：四个弹窗按钮

左侧栏把两组不常改的控件收进了弹窗，点按钮即可打开：

* **`✂️ Trim: …`**：频段裁剪（`f Min` / `f Max`，决定拟合用哪些频点）。
  按钮文字直接显示当前频段（如 `Trim: 0.01–100000 Hz`），点开后可改并 Apply；
* **`⚙️ Peaks: …`**：峰解卷积的全部参数（`Fit Mode`、`Num Peaks`、`Peak Shape`、
  `Peak Count`、`Noise Model`、`Huber k`，以及参数预设的套用/保存）。
  按钮文字摘要当前设置（如 `Peaks: 3 peaks, Pseudo-Voigt`，切到手动初值或非高斯噪声时会追加标注）。
  注意 `Run Peak Fit` 是**动作**按钮，仍在面板上；
* **`🧩 Fit: …`**：拟合哪些寄生/扩散元件（`L0` 电感、`C0` 电容、`FLW` 有限层扩散）。
  按钮文字直接显示当前选择（例如 `🧩 Fit: L0, FLW`，未选任何元件时显示 `none`）；
* **`📐 Axes: …`**：绘图范围（是否启用手动坐标轴、横轴 log10 范围、纵轴范围）。
  未启用时显示 `Axes: auto`，启用后显示具体范围。

这四组控件原先直接铺在左栏里，是左侧栏宽度需求的主要来源；收进弹窗后单谱面板的
最小宽度从 **730 px 一路降到 391 px**（已完全放进 450 px 的侧栏，任何窗口尺寸都不再需要横向滚动）。
三者都只在弹窗里改参数，**按钮文字始终显示当前状态**，所以不点开也知道现在用的是什么配置。

---

## 界面提示：左侧栏可以拖宽

左侧栏（控件区）与右侧画图区之间的分隔条**可以左右拖动**。控件区内容的最小宽度约
500~530 px（单谱/原位面板最大），如果窗口较窄、某些输入框看着被挤掉，两种办法都能拿到：

1. 把分隔条往右拖，让侧栏更宽（上限 560 px）；
2. 侧栏底部/右侧会在内容放不下时出现**横向滚动条** —— 所有控件都能滚到，
   不会像早期版本那样被永久裁掉（那个缺陷已修，见 CODE_REVIEW §28）。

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

#### 批量预览的 Nyquist 序列叠加

批量模块的 `Render Style` 里有 **`Nyquist Overlay (序列彩色叠加)`**：
把预览目录里的所有 EIS 谱按文件顺序画成 `-Z''` vs `Z'` 的叠加图，颜色沿序列渐变
（色阶由 `Colormap` 选项决定），带 `Sequence / Time index` 色标、等比例坐标与沿曲线的标记点
—— 这是看"阻抗随循环/时间怎么演化"的标准画法。
颜色按**文件顺序**（文件名里的数字）排列；若文件名不体现时间顺序，颜色也不代表时间。

**等比例坐标**：控件区的 等比例坐标 (Equal aspect) 默认勾选 —— 横纵轴按同一物理比例绘制，
Nyquist 弧不会被拉长；取消勾选则回到 Ratio (H:W) 决定画框形状。
不勾时若数据 x 跨 4000 Ω、y 跨 1400 Ω 而画框是 3:4，纵向放大倍率约 4000×0.75/1400 ≈ 2.1，
弧会明显变瘦高 —— 这正是该开关存在的理由。对数轴（X 选 Freq/Hz、或 DRT 的 γ–τ 图）
会自动跳过等比例，仍按 Ratio。

**纵向等间隔偏移（谱多时用这个）**：勾选 `纵向等间隔偏移 (Vertical offset)` 并设步长 Δ（Ω），
第 i 条谱就画成 `-Z'' + i·Δ`，形成等间距堆叠（2D 瀑布），55 条谱也能一条条看清。
纵轴标题会标出 `(+ k×Δ Ω)` 提醒"这不是原始 -Z''"；此模式下**自动退出等比例**
（纵轴已不是纯 -Z''，等比例没有意义）。两种风格（Plane Curve / Nyquist Overlay）都支持。

**色标范围与越界颜色**（2D 热图最常用）：勾 `手动色标范围` 后填 `min` / `max`
（例如 0 和 20）。**高于 max 的值用 max 处的颜色、低于 min 的值用 min 处的颜色** ——
这是默认行为，色标不画箭头。若想给越界数据**另外的颜色**，在 `under` / `over`
里填 `#RRGGBB` 或 `R,G,B`（0~255），或点 🎨 用取色器；此时色标两端会自动出现箭头。
留空表示用色阶自身的首/末色。平台日志会报
`色标 color 0 ~ 20（低于下限 N 点、高于上限 M 点按边界颜色）`，被压到边界的点数一目了然。
颜色范围/颜色解析/曲线样式的实现都在 `src/style/` 包里（`colors.py` / `curves.py`，不依赖 Qt）。

**每个频点都会画出标记**（不做稀疏化）。若某条谱的点数看起来偏少，平台日志会给
`ℹ️ EIS 读取说明`：常见原因是**同一频率出现多次**（分段数据的接缝处），
读取时会合并并保留第一次的值 —— 这一点现在会明确报告，而不是静默少点。
无效行（频率非正、含 NaN）同样会报 `剔除 N 个无效行`。


#### 分峰模型与峰数选择（可选）

* **Peak Shape**：默认 `Pseudo-Voigt`（经验峰形，行为与此前一致）；
  可选 **`ZARC (Cole-Cole)`** 物理核——对应 `Z = R/(1+(jωτ₀)^α)` 的解析 DRT 峰形
  `γ(lnτ) = (R/2π)·sin(απ)/(cosh(α·(lnτ−lnτ₀)) + cos(απ))`。
  它的好处是**峰面积直接就是该支路电阻 R**（`∫γ dlnτ = R`），且会给出物理上有意义的
  Cole-Cole 指数 α；代价是峰形受限，若真实分布偏离 ZARC 形态，拟合优度可能低于经验峰形。
  选择会写进 `*_Parameters.txt`（`Peak_Model`）并被批量模块继承。
* 可选 **`Cole-Davidson (CD)`**：**不对称**分布的物理核（`Z = R/(1+jωτ₀)^β`）。
  峰形用格子平均实现（CDF = 正则化不完全 Beta），因此处处有限、面积恒等于 R。
  ⚠️ **实测的可信区间很窄**：β ≈ 0.55~0.75 时 R 误差 ≤5%；β 更大时与单个 Debye 尖峰
  退化（R 可偏 30%+），β 更小时分布伸出可测频段——此时拟合会在日志里警告
  "CD 分布被网格截断…面积不能当作电阻用"。**定量归属电阻建议仍用 ZARC**，
  并只用中间区间的峰；CD 更适合看“峰是否不对称”这件事本身。
  （对照：ZARC 在 α=0.6 时 R 会偏低 45%，在 α=0.95 时偏高 13% —— 物理核两端都不可靠。）
* **Peak Count**：`Manual` 用你指定的峰数；`Auto (BIC)` 会在 1~N 之间按 BIC 自动选择峰数，
  并在平台日志里打印每个候选的 R²、AIC、BIC 对照表，方便你判断"到底几个峰"。
* 无论选哪种，界面交互（拖拽峰高/峰位、滚轮改宽度）与 ECM 看板都照常可用：
  峰参数矩阵前三列在两种模型下语义一致（峰高、ln τ₀、等效宽度）。

#### 电容分布：两个**不同**的视图（别混淆）

视图下拉里有两个与电容有关的条目，它们的物理含义不同：

**① `Capacitance Distribution (DCT)` —— 电容时间分布（真正的 DCT）**

流程：先测 EIS 得到 `Z(ω)` → 转到**导纳域** `Y(ω) = 1/Z(ω)` → 假设导纳是不同时间常数 τ 的
Debye 弛豫（串联 RC 支路）的叠加：

    Y(ω) = Y_∞ + jωC_∞ + ∫ γ_DCT(ln τ) · (jωτ)/(1 + jωτ) d ln τ

再通过**正则化反演**（非负 QP + 二阶差分罚项 + GCV 选 λ）求出 `γ_DCT(ln τ)`，电容密度为

    c(ln τ) = τ · γ_DCT(ln τ)      （量纲 s·S = F）
    C_total = ∫ c(ln τ) d ln τ

界面上画出 `c(ln τ)` 与累积电容，并标注各过程的电容；标题里给出 `C_total`、`C_∞`、`Y_∞`、`R²`。
**DCT 只需要实测谱**，不需要先跑阻抗域反演。

解析校验（写实现前先用数值探针确认，现在也作为测试钉住）：

| 体系 | 解析预期 | 实测 |
|---|---|---|
| 并联 RC（R=100 Ω, C=1 mF） | 全部由 `C_∞` 承接，**无分布内容** | `C_∞ = 1.000000e-3 F`、分布 `≈2e-15`、`Y_∞ = 1e-2 S` |
| 串联 R_s + C（100 Ω, 1 mF） | 单个元件：`Σγ = 1/R_s`、`C_total = C` | `Σγ = 1.00e-2 S`、`C_total = 1.0002e-3 F` |
| 两个串联 RC（5e-4 + 2e-3 F） | `C_total = ΣC_k` | 相符 |

> ⚠️ 一个曾经写错、现已纠正的点：**不能**把阻抗域 DRT 的 γ 乘 τ 当作电容
> （阻抗域元件是**并联** RC，`τγ` 不成立；实测偏 3 倍甚至 1e305），
> 也不能拿"每个 DRT 峰的 τ/R"当 DCT（那是并联 RC 支路的电容，语义不同）。
> 相关函数已改名为 `parallel_rc_peak_capacitances` 并在文档里标注"这不是 DCT"。

**② `Capacitance Spectroscopy (C'/C'')` —— 电容谱（直接从 Z 换算）**

`C*(ω) = 1/(jω(Z(ω) − R_s))`，即 `C' = −Z''/(ω|Z−R_s|²)`、`C'' = (Z'−R_s)/(ω|Z−R_s|²)`，
横轴 `τ = 1/(2πf)`。**必须减去串联（欧姆）电阻**：实测理想 RC 下减后 `C'` 低频端
= 1.000000e-3 F（等于真值），不减则 9.07e-4 F（偏 9%）。界面默认用反演得到的 `R_∞` 作为 R_s。
这是**电容谱**，不是反演出来的分布。

**汇总表列**：`C_DCT_Total_F` / `C_DCT_Inf_F` / `Y_inf_S` / `C_DCT_R2` /
`C_DCT_Peak_i_F` / `Tau_C_DCT_Peak_i_s`（DCT），以及 `C_LF_F`（复电容谱低频端，作为**独立交叉检验**）。
设置 `Area_cm2` 时电容列追加 `*_per_cm2`（F/cm²）。

**怎么判断这张 DCT 图可不可信**（图里直接给了三个线索）：

1. **浅蓝色带 = 实测 τ 带**：带外是外推，那里的形状不要解读（你的数据 f 下限 0.12 Hz
   对应 τ ≈ 1.3 s，图上却画到 10 s，那段就是外推）。
2. **标题第二行 `Stability: …`**：把正则强度放大/缩小 3 倍重算，
   报告 `C_total spread ±x%` 与峰数范围。
   `stable`（Δt_total ≤ 15% 且峰数变化 ≤ 1）说明结论站得住；
   `UNSTABLE` 说明那些"梳齿状尖峰"很可能是病态反演的伪影，**形状不可信**（但积分值通常仍可用）。
3. **`C_total` 与 `Capacitance Spectroscopy (C'/C'')` 的低频端互相校验**：两者应当同量级。
   例如你的数据：DCT 给 `C_total = 1.209e-4 F`，复电容谱在最低频处 `C' ≈ 1.1e-4 F`，
   相差约 10% —— 这个量级是可用的。

**可靠性提醒**（资料也强调这一点）：DCT 完全依赖 EIS 数据质量 ——
频段要够宽、低频要够低、体系要满足线性与稳态条件，否则反演会出现伪峰或丢失真实过程。
界面上给出的 `R²` 与 λ 就是给你判断这一点的。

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
* 未导入数据或尚无预览结果时，右侧只显示居中的空状态提示，不绘制标题、坐标轴和刻度；
  目录存在但没有任何可用的 DRT 列时同样只显示提示。



---

### 3. EIS 等效电路拟合模块 (EIS Equivalent Circuit Fitting)

在左侧 `MODULE NAVIGATION ROUTER` 选择 **`🔌 EIS Equivalent Circuit Fitting`**。DRT 给出无模型的弛豫时间分布，
本模块则用明确的等效电路给出参数化估计，两者可互相印证。

#### 操作步骤：

1. **加载一条 EIS 谱**：点击 **`📂 Load EIS Data...`**，走与单谱相同的统一读取层（`src/core/io.py`），
   支持带表头或无表头的 txt/csv（无表头时按前三列“频率、实部、虚部”解析，例如 Cs 的 5 列文件）。
   加载后左侧显示点数与频率范围，右侧立即显示 Nyquist 实测点。
2. **选择等效电路模型**：

   | 模型 | 串联电路与复阻抗 |
   |---|---|
   | `R(RC)`（默认，图示电路） | Rs + Rct/(1 + jω·Rct·Cdl) —— Rs 串联一个 `Rct ∥ Cdl` 支路（理想双电层电容 Cdl） |
   | `R(RQ)` | Rs + Rct / (1 + (jωτ)^α) —— 一个 Rct∥CPE（ZARC）支路串 Rs |
   | `R(RQ)(RQ)` | Rs + R1/(1+(jωτ1)^α1) + R2/(1+(jωτ2)^α2) —— 两个 R∥CPE 支路 |
   | `R(RQ)W` | Rs + Rct/(1+(jωτ)^α) + σw/√(jω) —— 一个 ZARC 支路再串半无限 Warburg |

   `R(RC)` 的拟合参数直接是 `Rs`、`Rct`、`Cdl`（单位 Ω、Ω、F），并派生 `f0 = 1/(2π·Rct·Cdl)`；
   它对应图片中的电路：Rs 串联 (R_CT ∥ C_DL)。其余模型的 R、τ、σw 用 log10 参数化并限定在物理
   上下界内，α ∈ [0.1, 1]；每个 R∥CPE 支路给出 CPE 系数 `Q = τ^α/R`（F·s^(α−1)）与 `f0 = 1/(2πτ)`。

   模型下拉框后面还列出 **11 个扩展预设**（共 15 个可选拓扑），覆盖 `L+R(RQ)`、`L+R(RC)`、
   2×RC、RC+RQ、`R(RC)W`、RC/RQ+`Ws`/`Wo`、2×RQ+W 等，由电路 DSL（元件 R/C/L/CPE(Q)/W/Ws/Wo）
   构造，选择后点 `Run Circuit Fit` 即走通用 `fit_network()` 拟合。更自由的组合用下方 Auto Build
   或下面的电路设置控件。

   **电路原理图**：右侧绘图区上方始终显示当前模型或所选自动候选的真实原理图（电阻锯齿、
   电容极板、CPE 方框、线圈、W/Ws/Wo 方框，上方标元件 tag），切换模型/候选时同步刷新；
   Nyquist 图例只显示 `Fit`，完整公式仍显示在左侧描述、候选详情与报告中（不再把长公式塞进图例）。

   **自定义电路设置（`🧩 Circuit Builder / Set My Circuit...`）**：打开可视化电路构建对话框，
   右侧实时显示原理图和公式，左侧树展示串/并联结构。可从 15 个预设载入起点（若当前已选中
   自动候选，则默认用该候选作为起点）；在元件类型下拉框选 R/C/L/CPE(Q)/W/Ws/Wo 后，选树中的
   Series/Parallel 组点 `＋ Add element` 添加元件（选中元件时加入其父组）；`＋ New parallel branch`
   在顶层新建并行支路（随后选中该 Parallel 组再 Add element 即形成真正并联）；`🗑 Remove selected`
   删除元件/子组。参数名自动去重（如 Q1→alpha1、Q2→alpha2；W/Ws/Wo 使用 sigma_w*/R_D*/tau_D*）。
   点 `✅ Use Circuit & Fit` 后，该电路加入模型下拉框（`🧩 自定义电路`），在已加载数据时立即用
   当前 Weighting/Robust 选项调用 `fit_network()` 多起点拟合，而不只是套用 15 个预设。
3. **选择选项**：
   * `Weighting`：`Modulus（1/|Z|）`（默认；高低频阻抗量级相差大时更均衡）、`Uniform（等权）`、
     `Proportional（1/|Z|²）`；
   * `Robust loss (soft-L1, 抗离群点)`：勾选后改用 soft-L1 损失，降低个别离群频点的影响。
4. **拟合**：点击 **`🔌 Run Circuit Fit`**。平台用复数非线性最小二乘（实部与虚部残差堆叠、TRF 信赖域），
   以数据启发式初值配合多起点取最优，降低落入局部极小的风险；同步计算时界面显示等待光标。
5. **查看结果**：
   * `3. Fit Results` 表列出每个参数的数值、单位与标准误差，并追加派生的 `f0`（RQ 模型另有 `CPE Q`）；
   * 指标为 `R2`、`RMSE (Ω)`、相对 RMSE（对 |Z|）与加权 `chi2/dof`；
   * 右侧 `View` 可切换 **Nyquist (measured + fit)**、**Bode (|Z| & phase)**、
     **Residuals**（实部/虚部相对残差，以 |Z| 的百分比显示）。
6. **导出**：点击 **`💾 Export Fit CSV...`** 保存逐频点数据，列为 `Freq_Hz`、`Zre_exp_Ohm`、`Zim_exp_Ohm`、
   `Zre_fit_Ohm`、`Zim_fit_Ohm`、`Residual_Re_Ohm`、`Residual_Im_Ohm`。

#### 自动建电路（Auto Circuit Builder，界面）

1. 加载 EIS 后，在 **`2b. Auto Circuit Builder`** 点击 **`🧠 Auto Build Circuit && Fit`**：
   后台从 15 个种子拓扑（四旧模型 + 上述扩展）出发，用 R/C/L/CPE/W/Ws/Wo 元件自动生成邻域电路
   （加元件、换 CPE/电容、加扩散支路等），逐候选多起点拟合并按 BIC/AICc 排名；搜索中可点 **Cancel**，
   已完成的候选会保留。默认预算下 72 点 Cs 谱本机约 10~35 秒，界面不会卡住。
2. 可选项：`Auto neighbor expansion`（默认开，束搜索邻域）、`DRT τ hints`（默认关；从默认 DRT 的
   γ 局部峰额外提供 τ 初值提示，会增加耗时）与 `Thorough topology search`（默认关；允许更多
   元件 `max_elements=10`、更多参数 `max_parameters=12`、3 轮扩展、最多 160 个候选、
   finalists=8、精修 32 起点；本机 72 点 Cs 谱常见约 1~2 分钟（EIS-p-1 实测 98.5 秒），
   后台运行，可取消）。标准模式为 6 / 10 / 1 轮 / 64 个候选 / 16 精修起点。
3. 完成后 `Candidates` 表列出 `# / Circuit / BIC / R² / p`；**点击任意候选行**，左侧 `Fit Results`
   与右侧原理图、Nyquist/Bode/Residuals 切到该候选，下方详情显示完整公式、BIC、ΔBIC、AICc、**rel. RMSE**、
   feasible、refined、origin 与 **flags**（warning）。表格可滚动查看前若干名。
4. **自动生成分析报告**：搜索完成并选中候选后，自动在源文件同目录写出
   `<源文件名>_EIS_Analysis_Report.html`（切换候选会按当前候选用同名文件更新）；状态行显示
   `Analysis report: ... (auto-saved)`。报告是自包含 HTML（无外链资源），包含：数据与搜索概况、
   所选电路公式/规范形式、R²/RMSE/相对 RMSE/χ²/dof/BIC/AICc、参数 ± 标准误差与相对标准误差、
   自动诊断 flags 及中文解释、完整候选排名表、内嵌的所选候选电路原理图与 Nyquist/Bode/相对残差 PNG 图、
   搜索预算/方法/可复现信息与解释边界。**`💾 Save Analysis Report As...`** 可另存到指定位置，
   **`📄 Open Report`** 用系统默认浏览器打开当前报告。
5. **`💾 Export Candidate Ranking CSV...`** 保存全部候选（Circuit/BIC/AICc/ΔBIC/R²/参数/Flags/Origin 等），
   **`💾 Export Fit CSV...`** 导出当前选中的逐频点拟合曲线。
6. Auto Build 始终用 **linear loss** 计算 BIC/AICc（`Robust loss` 只作用于手动 `Run Circuit Fit`）；
   权重取 `Weighting` 当前选择。更改 Weighting / Robust 开关会清空自动候选，需重新搜索。

**Weighting 非常重要：** 默认的 `Modulus (1/|Z|)` 按相对阻抗误差加权，通常更均衡。选
`Uniform（等权）` 或 `Proportional` 时，低频大阻抗点会主导未加权 `R²`；即使 `R²≈0.9998`，
高频小阻抗点也可能偏差很大（`rel. RMSE` 会升高，且可能出现 `high_stderr`/`high_correlation`/
`high_relative_error`）。界面会自动显示橙色提示，并在 Auto Build 状态给出建议。举例
EIS-p-1（DRT hints 开）：Uniform 的自动第一 `R²=0.999786` 但 `rel. RMSE=25.45%`，
`Rs=0.18±2.52 Ω`、实测高频 Re=4.99 Ω 而拟合 1.42 Ω；切回 Modulus 后同数据
`R²=0.999162`、`rel. RMSE=3.45%`、`Rs=4.34 Ω`，高频点正常。再开 Thorough + Modulus
可找到 `L1 + 2×RC + 2×RQ + Rs`（10 元件/12 参数）模型，`R²=0.999690`、`rel. RMSE=1.036%`、
BIC −1356.209（从标准 Modulus 的 −1024.48 改善），最低 20% 频率点的相对残差 RMS 1.43%，
Nyquist 右端 0.1212 Hz 实测 −Im=1281 而拟合 1273（之前右端拟合 1102、明显下垂的问题解决）；
仍有 `residual_structure`，并非完美。

**Nyquist 右端下垂**：如果最低频 20% 点的相对残差 RMS >3%，`diagnose_fit` 会给出
`low_frequency_tail_misfit` flag；界面建议开 `Thorough topology search`。原理是该模型缺少
低频上翘元件（串联 C/CPE、有限扩散等）或有 RC/RQ 时间常数组成不匹配。此前 8 元件/10 参数
模型 `L1 + RC + 2RQ + Rs` 的右端 0.1212 Hz 拟合 −Im=1102 vs 实测 1281（最低 20% 点 rms 3.47%、
最大 5.63%），被此 flag 命中；新的 Thorough 预算允许 9~10 元件，才加入低频 RC 支路而修复右端。

#### 注意：

* 修改模型、加权方式或稳健损失开关后，旧拟合会被清空，需要重新点击 `Run Circuit Fit`，避免把旧模型的结果当成新模型结果。
* 尚未加载数据时右侧只显示居中提示，不绘制坐标轴/刻度或假曲线。
* 拟合前会丢弃非正/非有限频点与非有限阻抗；有效频点少于 3 个或自由度 `2N − p ≤ 0` 时明确报错。
  某个起点出现异常或给出非有限代价时会被跳过并尝试下一个，全部失败才报错；否则取代价最小的结果，
  其 `success/status/message` 保存在拟合结果中。
* 标准误差来自 Jacobian 协方差（按自由度校正；log 参数用 delta 方法换算回实际单位）；
  奇异或自由度不足时为 `—`（NaN），不会伪造数值。加权 χ² 是加权残差平方和，输入数据没有测量噪声方差时
  只能作相对比较，`R2` 也只是描述性指标。
* 手动模式有 4 个命名模型 + 11 个扩展预设；Auto Build 可进一步生成种子库之外的邻域电路。
  一次仍拟合一条谱。自动排名是 BIC/AICc 的工作准则，**不是自动物理定论**：请结合 flags（尤其
  `residual_structure`/`high_correlation`/`near_boundary`）与残差、物理机理确认模型。
* `R(RC)` 假设理想电容。用 55 条 Cs 实测谱（28 条 p + 27 条 n）检验时全部收敛，但 `R2` 只有
  0.493~0.910（中位 0.815）、相对 RMSE 23.0%~33.5%：数据是压扁的弧并有低频上翘，单个理想 RC 不能
  完整描述。同一批数据中 `R(RQ)(RQ)` 的 `R2` 为 0.995~1.000，`R(RQ)W` 为 0.906~0.998。因此本模块按图
  保留并默认 `R(RC)`，但若要求高精度拟合，请改用更符合谱形的模型（详见 `CODE_REVIEW.md` §82）。

#### 开发者接口：电路 DSL 与任意拓扑拟合（P1/P2）

除界面里的 4 个预设模型外，核心层已提供可组合的电路 DSL（`src/core/circuit_dsl.py`）。任意电路由
`Element`、`Series`、`Parallel` 组成：Series 阻抗相加，Parallel 导纳相加。首版元件为
`R`、`C`、`L`、`Q`（CPE）、`W`（半无限 Warburg）、`Ws`（有限长度扩散）、`Wo`（有限空间/阻塞扩散）。
在仓库根目录先设 `PYTHONPATH=src`，即可用 `core.circuit_fit.fit_network()` 拟合任意 DSL 拓扑：

```python
import numpy as np
from core.circuit_dsl import R, L, Q, W, parallel, series
from core.circuit_fit import fit_network

circuit = series(
    R("Rs"),                     # 参数 Rs
    L("L0"),                     # 参数 L0
    parallel(R("Rct"), Q("Q1")), # 参数 Rct、Q1、alpha1
    W("W1"),                     # 参数 sigma_w1
)
result = fit_network(freq_hz, z_complex, circuit)   # 自动多起点 + 标准误差
print(result.params, result.stderr, result.r2)

# 从上次/父模型结果 warm start（放在自动初值之前，可限制只跑这个起点）
warm = fit_network(freq_hz, z_complex, circuit,
                   initial_params=result.params, max_starts=1)
```

* `fit_network(freq, z, circuit, *, weighting=..., loss=..., max_nfev=4000,
  initial_params=None, tau_hints=(), max_starts=32)` 复用 `fit_circuit` 的加权、TRF 多起点、
  Jacobian 标准误差、`R2`/RMSE/χ² 等全部指标，返回同一个 `CircuitFitResult`；
  `result.model.params` 给出本拓扑的参数规格，`result.model_key == circuit.formula`。
  通用拓扑的 `derived` 为空。
* 自动初值从数据估计：高/低频截距、`-Z''` 峰、最低频虚部估 σw、高频虚部估电感；同一个电路最多
  32 个起点（可用 `max_starts` 调整）。`tau_hints` 可传入 DRT 峰的时间常数列表；
  `initial_params` 是 `{参数名: 数值}` 或按 `circuit.params` 顺序的序列，支持父模型 warm start。
* 参数名由工厂生成且全网必须唯一：`R("Rs")→Rs`、`C("Cdl")→Cdl`、`Q("Q1")→Q1/alpha1`、
  `W("W1")→sigma_w1`、`Ws("D1")/Wo("D1")→R_D1/tau_D1`。`series()`/`parallel()` 会展开嵌套、
  按 canonical 排序去重；`node.formula` 是可读公式，`node.canonical`/`node.structure` 适合去重。
* 原理图渲染位于 `src/core/circuit_schematic.py`（不依赖 Qt）：`draw_circuit(circuit)` 返回
  Matplotlib `Figure`，`circuit_schematic_png(circuit, dpi=...)` 返回 PNG 字节，
  `circuit_schematic_base64(...)` 返回纯 base64（HTML 报告内嵌用）。递归块布局支持任意
  Series/Parallel 嵌套；元件画 R 锯齿、C 极板、CPE 方框、L 线圈、W/Ws/Wo 方框并标注 tag。
  界面右侧原理图控件是 `modules.circuit_builder.CircuitSchematicView`；自定义电路设置对话框
  为同模块的 `CircuitBuilderDialog`，接受后的 `circuit()` 返回标准 DSL 节点，可直接传给
  `fit_network()`。
* DSL 与 `fit_network` 同时是核心编程接口与界面拟合后端（15 个预设 + Auto Build 的后台搜索）。

#### 自动建电路/自动选模（P3，核心编程接口）

`src/core/circuit_search.py` 已实现候选生成、BIC/AICc 排名和诊断；界面 `2b. Auto Circuit Builder`
（上述）也调用它，且可以用下面的 API 在脚本里直接运行：

```python
from core.circuit_search import CircuitSearchConfig, search_circuits

result = search_circuits(freq_hz, z_complex)          # 默认预算
print(result.best.formula)                            # 推荐候选的电路公式
print(result.best.result.r2, result.best.bic)
for line in result.summary_lines(5):
    print(line)
```

* **默认种子库**（`default_seed_circuits()`，15 个）：四个现有模型、两 RC、RC+RQ、
  L+RC/RQ、RC/RQ+Ws/Wo、2RQ+W、2RC+W 等。`search_circuits(..., seed_circuits=[...])` 可覆盖种子。
  `neighbor_circuits()` 用 DSL 做确定性的邻域操作：顶层追加 L/Q/C/W/Ws/Wo、追加 R∥Q 或 R∥C 支路、
  C↔Q、W↔Ws/Wo、Ws↔Wo 等；按 `structure` 去重并限制 `max_elements` / `max_parameters` / `min_dof`。
* **流程**：种子库筛选 → 当前 BIC 前 `beam_width` 个可行候选做邻域扩展，最多 `max_rounds` 轮
  → 前 `finalists` 名用 `refine_starts` 个起点（带上次结果 warm start）精修 → 重新排序。
  默认预算：`max_elements=6`、`max_parameters=10`、`min_dof=10`、`beam_width=3`、`max_rounds=1`、
  `max_evaluated=64`（不同 structure 的筛选次数，不含精修）、`screen_starts=4`、
  `refine_starts=16`、`finalists=5`，都可经 `CircuitSearchConfig` 调整。
* **排名**：`information_criteria(result)` 返回 `(BIC, AICc)`，`n_obs=2N`（实部+虚部残差），
  `BIC = n ln(SSE/n) + p ln n`，`AICc = n ln(SSE/n) + 2p + 2p(p+1)/(n−p−1)`；
  `SSE` 为同数据/同加权/线性损失下的加权残差平方和。`CircuitCandidate` 有 `bic/aicc/delta_bic/
  feasible/flags/origin/refined/result`；`CircuitSearchResult.best` 是第一个 feasible 候选，
  `feasible_candidates`/`summary_lines()` 便于找前几名。**只支持 `loss="linear"` 搜索**；
  `modulus` 权重不是测量噪声方差，所以 BIC/AICc 是工作信息准则，不是严格的测量统计推断。
* **诊断 flags**（`diagnose_fit(result, circuit)`）：`not_converged`、`near_boundary`、
  `stderr_unavailable`、`high_stderr`（相对标准误差 >50%）、`high_relative_error`
  （相对 |Z| 的 RMSE >10%）、`high_correlation`（|相关|>0.98）、
  `residual_structure`（相邻频率归一化残差的 lag-1 自相关 > max(0.5, 2.5/√N)）、
  `low_frequency_tail_misfit`（最低 20% 频率点的相对残差 RMS >3%，即 Nyquist 右端不贴合）、
  `duplicate_tau`（支路 τ 比值 <2）、`tau_outside_band`（τ 超出测量频段两端 10 倍）。
  `flags` 是警告不是自动淘汰；BIC 第一仍需检查残差与物理意义。
* **DRT 提示**：默认搜索直接由 EIS 的频段、`-Z''` 局部峰等估计初值，`use_drt_hints=False`；
  可设置 `CircuitSearchConfig(use_drt_hints=True)` 或传 `tau_hints=drt_tau_hints(freq, z)` 使用
  默认 DRT 反演 γ 的局部峰作为额外的 τ 提示（可选，DRT 失败时自动忽略）。

---

### 4. 原位充放电-阻抗重构模块 (In-Situ EIS-GCD Curve Reconstructor)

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
* 两者共用同一个反演引擎（`src/core/inversion.py`），参数也来自同一份 schema（`*_Parameters.txt` 带 `Schema_Version`）。
  如果你发现同一份数据在两边算出的 $R_\infty$ 或 $\gamma$ 不同，那是缺陷而不是特性，请连同数据一并反馈。



5. **分峰解卷积时提示不收敛或初值偏移过大？**
* 建议先在单谱模块通过鼠标拖拽与滚轮微调将各特征峰的中心时间常数 $\tau_0$ 和宽度 $\sigma$ 调整到与原始 DRT 曲线大致吻合，然后再点击分峰或导出模板，以提供高精度的非线性拟合初始猜测。

## 打包成可执行文件（Windows）

前提：在**要发布的那台机器/环境**里装 PyInstaller（本项目验证版本 6.20）：

```powershell
pip install pyinstaller
```

然后在本仓库根目录执行（spec 位于 `packaging/`，会自动定位 `src/main.py` 与 `src/`）：

```powershell
python -m PyInstaller --noconfirm --clean packaging\DRTexpress.spec
```

产物在 `dist\DRTexpress\`，双击 `dist\DRTexpress\DRTexpress.exe` 即可；
**整个 `dist\DRTexpress` 文件夹一起拷给别人**（不能只拷 exe）。

### 为什么用"目录版"而不是单文件

| | 目录版（默认） | 单文件 |
|---|---|---|
| 启动 | 快 | 每次运行都要把 ~900 MB 解包到 `%TEMP%` |
| 排查缺库 | 直接看 `_internal` | 难 |
| 分发 | 整个文件夹 | 一个 exe |

要单文件版：把 `packaging\DRTexpress.spec` 末尾的 `EXE(..., exclude_binaries=True, ...)` 与
`COLLECT(...)` 换成 `EXE(pyz, a.scripts, a.binaries, a.datas, [], name="DRTexpress", console=False)`。

### 打包时踩过的三个坑（已在 spec 里处理好）

1. **`scipy.sparse.linalg._arpack` 报 `DLL load failed`** —— conda 环境的 MKL/OpenBLAS 在
   `Library\bin`，PyInstaller 不会自动收。spec 里已把该目录的 DLL 补进 `binaries`。
2. **`osqp` 报 `No algebra backend available!`** —— osqp 1.x 的求解后端是独立扩展
   （`ext_builtin*.pyd`），静态分析看不到。spec 里用 `collect_submodules("osqp")` 收全。
3. **体积 1.5 GB** —— 整目录拷 DLL 会带进 CUDA 的 `cufft64`（274 MB）、`nvrtc64`（2×86 MB）
   和 numba 的 `llvmlite.dll`（102 MB）。spec 已按黑名单剔除，**降到约 920 MB**。

### 常见问题

* **杀软报毒**：PyInstaller 产物常被误报，spec 里已关闭 UPX；必要时加白名单或做代码签名。
* **`Failed to create parent directory structure`**：只在单文件版出现，说明 `%TEMP%` 不可写
  （被策略限制）。改目录版，或把 TEMP 指到可写目录。
* **`attempt to collect multiple Qt bindings packages`**：环境里同时装了 PyQt5/PySide。
  spec 已显式排除 `PyQt5 / PySide2 / PySide6 / qtpy / pyqtgraph`。
* **换了机器闪退**：先在命令行跑一次看报错：
  `dist\DRTexpress\DRTexpress.exe`（若无输出，把 spec 的 `console` 临时改成 `True` 重新打包）。

### 如果 exe 旁边出现 `tmpXXXX` 文件夹

里面只有一个 `fontlist-v390.json`（约 86 KB），这是 **matplotlib 的字体缓存**。
matplotlib 找不到可写的配置/缓存目录时会退回 `tempfile.mkdtemp()`；若 `%TEMP%` 也不可写，
`tempfile.gettempdir()` 会回退到**当前工作目录**（也就是 exe 所在目录）。

打包版已加运行时钩子 `packaging/rthook_mplconfig.py`，按顺序尝试：

1. `%MPLCONFIGDIR%`（若已指定则不抢）
2. `%LOCALAPPDATA%\DRTexpress\mplconfig`
3. `%APPDATA%\DRTexpress\mplconfig`
4. `%TEMP%\DRTexpress\mplconfig`

正常情况下缓存会落到第 2 项，**不会**在程序目录生成 `tmpXXXX`。
若仍然出现，说明这台机器上 1~4 全部不可写（受限账户/组策略锁了 TEMP），
此时删掉该文件夹即可，不影响程序功能。

### 实测结果（本仓库当前配置）

* 构建耗时约 2 分钟；产物体积 **922 MB**（目录 1500+ 个文件）；
* 启动后窗口标题 `Pro Electrochemical Workstation Assistant (Modular Core V4)`，
  持续运行正常；
* 唯一无害警告：沙箱/受限环境里 matplotlib 字体缓存写不进去（正常桌面环境不会出现）。
