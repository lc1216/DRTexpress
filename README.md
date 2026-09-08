# Pro Electrochemical Workstation Assistant (DRTexpress) 使用说明文档

## 平台概述

**DRTexpress** 是一款面向电化学阻抗谱（EIS）的高性能弛豫时间分布（DRT）反演分析与原位充放电动力学追踪平台。系统通过内置数学解算引擎 `math_engine.py` 实现高精度的凸二次规划反演，并打通了 **“单谱参数定标/分峰解卷积”**、**“大批量流水线自动化反演与分峰追踪”** 以及 **“原位 GCD-EIS 充放电闭环动力学演变重构”** 的全链条科研工作流。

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
5. **K-K 依从性检验**：点击 **`🛡️ 2.1 Run K-K Consistency Check`**，验证实验数据的线性、因果性与稳态性，并检查相对残差是否落在 $\pm 1\%$ 区间内。
6. **交互式分峰解卷积**：
* 设定峰数或在右侧 `Peak Deconvolution` 视窗内通过交互微调：
* **Shift + 鼠标左键** 或 **双击空白处**：添加新峰；
* **鼠标左键拖拽菱形标记**：微调峰位时间常数与峰高；
* **鼠标悬停于峰位上方滚动滚轮**：微调半峰全宽（FWHM / $\sigma$）；
* **鼠标右键单击菱形标记**：删除指定峰。


* 点击 **`🏔️ 3. Run Peak Deconvolution`**，系统采用多重伪 Voigt（Pseudo-Voigt）函数执行非线性拟合，并对各峰面积积分提炼极化阻抗。


7. **查看等效电路看板**：在右侧下拉菜单中选择 **`Equivalent Circuit (ECM Parameters)`**，直观查看当前谱图的电路拓扑形式（如 $L_0 + R_s + (R_1 \parallel C_1) + \dots + C_0$）及欧姆阻抗、各支路阻抗 $R_k$、特征电容 $C_k$ 与特征频率 $f_0$。
8. **模块化独立文件导出**：点击绿色的 **`📦 Select & Export Result Files...`**，在弹出的复选对话框中勾选需要生成的文件（支持 `.txt` 与 `.csv`）：
* `*_DRT_Peaks.txt`：多列矩阵（`Tau_s, Log_Tau, Freq_Hz, Gamma_DRT, Peak_1 ~ Peak_N`），可直接拖入 Origin 绘图。
* `*_ECM_Model.txt`：等效电路元件明细表。
* `*_KK_Residuals.txt`：K-K 验证相对实虚部残差百分比。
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
* 状态栏将高亮提示：`Active Template: N Peaks Locked from [xxx_Parameters.txt]`，批量解算引擎将自动继承该模板的物理模型（$L_0, C_0$ 设置）、频段裁剪范围与分峰初始值。


3. **执行批量流水线**：
* 点击 **`🚀 Execute Batch DRT Pipeline`**。
* 系统会自动过滤输入文件（仅处理以 `EIS`/`eis` 开头的文件，剔除 GCD 与配置文件），并按 **`p`（充电 $1 \to N$） $\to$ `n`（放电 $1 \to N$）** 的物理测试阶段与自然序号严格递增排序处理。
* 处理完毕后，在目标文件夹内自动生成：
* 各谱图独立的四列 Origin 数据文件（`*_DRT.csv`）；
* 全局动力学演变大表 **`Batch_DRT_Summary_Report.xlsx`**（汇总每谱的 $R_\infty$、$L_0$、$\lambda$ 以及追踪得到的各峰分阻抗 $R_1, R_2, \dots$）。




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
2. **设定电池电化学参数**：填入活性物质质量（`Active Mass (mg)`）及充放电电流（`Manual Current (A)`，设为 0 时自动从文件头解析）。
3. **关联 Batch DRT 结果**：点击 **`📥 Link Batch DRT Output Folder...`**，选取包含 `Batch_DRT_Summary_Report.xlsx` 的批量结果目录。
4. **生成演变轨迹**：点击 **`⚡ Generate In-Situ GCD & Impedance Evolution`**，平台自动按时序将阻抗测试点嵌入到充放电曲线的对应电压与荷电状态（SOC）节点上。
5. **多维演化展示模式**：
* **Full In-Situ GCD Profile**：完整重构的原位充放电曲线。
* **Impedance Evolution vs. Voltage (Continuous 2V -> 4V -> 2V)**：
* 横坐标按真实充放电反应坐标展开（充电：$V_{\min} \to V_{\max}$，放电：$V_{\max} \to V_{\min}$）；
* **充电过程标为红色，放电过程标为蓝色**，消除来回折叠重叠；
* 同图展示欧姆阻抗 $R_{\text{ohm}}$、极化阻抗 $R_{\text{pol}}$、电荷转移阻抗 $R_{\text{ct}}$ 与固态电解质界面相阻抗 $R_{\text{SEI}}$ 的连续演化。


* **Impedance Evolution vs. Capacity (Continuous 0 -> Max -> 0)**：
* 横轴按真实容量展开（$0 \to Q_{\max} \to 0$），直观反映阻抗随电池脱嵌锂/钠深度的变化规律。


* **Kinetic Resistance Ratios (Continuous Charge -> Discharge)**：
* 展现电荷转移阻抗占总极化阻抗的比例（$R_{\text{ct}} / R_{\text{pol}}\,\%$）在整个充放电过程中的动态主导地位。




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


4. **为什么批处理生成的各峰阻抗全是 0？**
* 必须在单谱模块中完成 **`🏔️ 3. Run Peak Deconvolution`** 分峰，并导出包含 `[Peak_Deconvolution]` 节的参数文件。若载入的参数文件未包含分峰信息，批量模式仅执行纯 DRT 谱反演，不触发自动分峰追踪。


5. **分峰解卷积时提示不收敛或初值偏移过大？**
* 建议先在单谱模块通过鼠标拖拽与滚轮微调将各特征峰的中心时间常数 $\tau_0$ 和宽度 $\sigma$ 调整到与原始 DRT 曲线大致吻合，然后再点击分峰或导出模板，以提供高精度的非线性拟合初始猜测。