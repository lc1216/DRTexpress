# CHANGELOG

本项目的改动记录。详细的技术决策与"为什么这么做"见 `CODE_REVIEW.md`（那里按主题分节，
每条决策都带验证证据）；本文件只记录**用户可见的变化**。

版本号沿用 `pyproject.toml` 的 `0.3.0`；阶段划分与 `CODE_REVIEW.md` 的章节对应。

---

## Unreleased

### 界面：控件区从"铺满"改成"按钮 + 弹窗"

* 左侧栏原本把大量参数直接铺开，最小宽度需求到过 **730 px**，而侧栏上限 450 px ——
  右边一列输入框被永久裁掉、够不到（用户报告）。
* 现在四组参数各自收成一个按钮 + 弹窗，按钮文字实时显示当前设置：
  * `✂️ Trim: 0.01–100000 Hz` —— 频段裁剪（f Min / f Max + Apply）；
  * `🧩 Fit: L0, FLW` —— 拟合哪些寄生/扩散元件（L0 / C0 / FLW）；
  * `⚙️ Peaks: 3 peaks, Pseudo-Voigt` —— 峰解卷积参数（模式/峰数/峰形/噪声模型/预设）；
  * `📐 Axes: auto` —— 手动坐标轴与绘制范围。
* 结果：单谱面板最小宽度 **730 → 391 px**，任何窗口尺寸都不再需要横向滚动。
* 修掉三处控制台噪声：`QLayout::addChildLayout` 警告（重复 addLayout）、
  每次反演都打印的"二次规划结果含负值"、有限层 Warburg 核的 `tanh` 溢出警告；
  顺带抑制 osqp 的 `PendingDeprecationWarning`。

### 电容时间分布（DCT）：改成正确的导纳域反演

* **纠正一个概念错误**：DCT 必须在**导纳域**做反演
  （`Y = Y_∞ + jωC_∞ + ∫γ_DCT·jωτ/(1+jωτ)dlnτ`，`c(lnτ) = τ·γ_DCT`），
  而不是把阻抗域 DRT 的 γ 乘 τ、或用"每个峰的 τ/R"。
* 新增视图 `Capacitance Distribution (DCT)`；原视图更名为 `Capacitance Spectroscopy (C'/C'')`
  （它本来就不是分布，只是从 Z 换算的电容谱）。
* 汇总表新增 `C_DCT_Total_F`、`C_DCT_Inf_F`、`Y_inf_S`、`C_DCT_R2`、`C_DCT_Peak_i_F` 等列，
  并保留 `C_LF_F` 作为独立交叉检验。
* **可信度判据**：DCT 视图标题第二行给出 `Stability: …` ——
  把正则强度放大/缩小 3 倍重算，报告 `C_total` 变化与峰数范围；
  并用浅色带标出实测 τ 带（带外是外推，形状不可解读）。
* 解析校验（都已成为测试）：并联 RC → 全部落在 `C_∞` 且无分布内容；
  串联 `R_s+C` → `C_total` 精确等于真值。

### 峰形：新增 Cole-Davidson（可选，物理核）

* Peak Shape 增加 **Cole-Davidson (CD)**：不对称的弛豫时间分布（Z=R/(1+jωτ_0)^beta），
  峰形用**格子平均**实现（CDF = 正则化不完全 Beta），因此处处有限、面积精确等于 R。
* **但这不意味着它的参数处处可信**：实测只在 **beta ~ 0.55~0.75** 时 R 误差 <=5%；
  beta 更大时与单个 Debye 尖峰退化，beta 更小时分布伸出可测频段（拟合会警告被网格截断）。
  定量归属电阻仍建议用 ZARC（alpha ~ 0.75~0.9）。
* 同时修正了两条**假设错误**的既有测试（模型不可互换；BIC 在无噪声数据上必然多选）。

### 批量预览：新增 Nyquist 序列叠加

* 批量模块的 `Render Style` 增加 **`Nyquist Overlay (序列彩色叠加)`**：
  把预览目录里所有 EIS 谱画成 `-Z''` vs `Z'` 的叠加图，颜色沿文件序列渐变，
  带 `Sequence / Time index` 色标、等比例坐标与沿曲线的标记点（原位 EIS 演化的常用画法）。
* 缺 `-Z''` 列时自动取负；没有任何可用列时在画布上提示而不是抛异常（绘图异常会终止进程）。

### 批量预览：等比例坐标（修纵轴被拉长）

* 新增 等比例坐标 (Equal aspect) 开关，**默认勾选**：横纵轴按同一物理比例绘制，
  Nyquist 弧不再被竖向拉长（不勾时按 Ratio (H:W) 定画框；
  数据 x 跨 4000、y 跨 1400 而画框 3:4 时纵向放大约 2.1 倍）。
* 对数轴（X=Freq/Hz、DRT 的 γ–τ）自动跳过等比例。

### 图形

* 修掉纵轴标签被画布边缘裁掉的问题（固定 8% 左边距装不下 `Capacitance (F)`）：
  改为按内容留边，四个视图统一受益；标题过长也一并改成分行显示。

### 工作流

* **项目清单**：批量输出目录多一份 `Project_Manifest.json`，于是目录可以
  `drtcli project verify | rerun | compare`（验证参数是否一致、用记录配置一键重跑、逐谱逐列对比）。
* **取消/中断**、**断点续跑**、**参数预设**（内置 + 用户自定义，表达不出来的项会明确报告）、
  **GUI 多进程并行**（不可用时自动退化为线程）。

### 工程

* 测试默认跑**快集**（`pytest`）：368 项 / **3 分 34 秒**；
  全量 `pytest -m ""`：398 项 / 约 **12~13 分钟**（慢测试占 2/3 时间，标记为 `slow`）。
  CI 里跑全量。
* 新增 `python tools/lint_probe.py`：stdlib 实现的静态检查（未使用 import、宽泛吞异常、
  库内 `print`），当前 **0 问题**；本次据此删掉 19 处未使用 import、把 3 处宽泛
  `except Exception: pass` 收窄成具体类型。
* 新增 `python tools/coverage_probe.py`：stdlib 实现的行覆盖率（`sys.settrace`）。
  装了 `coverage`/`pytest-cov` 的话也可以用标准方式。

---

## 更早的阶段（摘要）

* **阶段一（止血）**：槽函数异常不再让整个进程 abort、`sys.excepthook` 兜底、
  配置/CI 重建、Ω/λ 等字符在 GBK 控制台不再崩。
* **阶段二（正确性）**：统一单一反演引擎（单谱与批量逐位一致）、
  非负 QP 代替启发式截断、λ 由 GCV 选择、频段裁剪白名单、
  Summary 行只在 `core/reporting` 构造（GUI 与 CLI 一致）。
* **阶段三（可复现）**：`Session_Info.txt` / `Session_Parameters.txt`、
  `drtcli` 命令行（`invert` / `inspect` / `presets` / `project`）、
  退出码约定（0 成功 / 1 部分失败 / 2 致命 / 130 中断）。
* **阶段四（科学扩展）**：λ 边缘化置信区间、峰稳健性评估、Huber 稳健重加权、
  Lin-KK 与坏点建议、DCT（见上）、峰形可选物理核（ZARC，经解析验证）。
