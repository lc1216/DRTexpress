# CHANGELOG

本项目的改动记录。详细的技术决策与"为什么这么做"见 `CODE_REVIEW.md`（那里按主题分节，
每条决策都带验证证据）；本文件只记录**用户可见的变化**。

版本号沿用 `pyproject.toml` 的 `0.3.0`；阶段划分与 `CODE_REVIEW.md` 的章节对应。

---

## Unreleased

### 等效电路原理图与自定义电路设置控件

* 新增 `src/core/circuit_schematic.py`（不依赖 Qt）：把任意电路 DSL（Series/Parallel 嵌套，
  R/C/L/CPE(Q)/W/Ws/Wo）递归画成两端口原理图——Series 水平排列并用导线连接，Parallel
  上下堆叠并有左右母线，元件符号带 tag 标签。提供 `draw_circuit()`、
  `circuit_schematic_png()` 与 `circuit_schematic_base64()`。
* 拟合界面右侧绘图区上方新增 `CircuitSchematicView` 原理图控件：随手动模型/扩展预设/所选自动候选
  实时刷新（切换候选时显示该候选的拓扑）；清空候选或改 Weighting 时回到当前模型图。
  Nyquist 图例从很长的 `Fit: <符号公式>` 改成短 `Fit`；完整公式仍显示在模型描述、
  候选详情/诊断和报告里。
* 新增 **`🧩 Circuit Builder / Set My Circuit...`**：打开自定义电路设置对话框。
  - 左侧树展示 Series/Parallel 结构与元件；右侧实时显示原理图和公式；
  - 可从 15 个预设载入起点；若已选中自动候选，对话框默认以该候选为起点；
  - 选择 R/C/L/CPE(Q)/W/Ws/Wo 后，对所选 Series/Parallel 组 `Add element`（选中元件则加入
    父组）；`New parallel branch` 新建顶层并联支路；`Remove selected` 删除子元件/组；
  - 参数 tag 自动保持全网唯一（Q1/Q2、alpha1/alpha2、sigma_w1、R_D1/tau_D1 等）；
  - `Use Circuit & Fit` 将结果放进模型下拉框（`🧩 自定义电路`）并用当前 Weighting/Robust
    调用 `fit_network()` 自动多起点拟合；自动搜索运行中构建按钮被禁用。
* HTML 分析报告在“所选电路”章节内嵌所选候选的等效电路原理图（报告现共 4 张内嵌 PNG：
  原理图 + Nyquist + Bode + 相对残差）。
* 测试：新增 `tests/test_circuit_schematic.py`（3 项：15 个种子全部渲染/标签、嵌套 + 全部
  元件符号、Series/Parallel 图不同 + base64 PNG）与 `tests/test_circuit_builder.py`
  （2 项：增删/新建并联支路/自动命名/预设、Builder 接受后真实 fit_network 拟合）；
  更新报告与 UI 测试的 4 张图断言和原理图随模型/候选切换的断言。README/使用手册/
  CODE_REVIEW §89 已更新。

### 修复 Nyquist 右端低频下垂：tail flag + 更深的 Thorough 搜索

* 新增 `low_frequency_tail_misfit` 诊断 flag：最低 20% 频率点的相对残差 RMS >3% 时触发；
  HTML 报告补充中文解释（缺少串联 C/CPE、有限扩散等低频元件，或搜索预算不足）。
* `Thorough topology search` 搜索预算加深：max_elements 8→10、max_rounds 2→3、
  max_evaluated 100→160、refine_starts 16→32（max_parameters=12、beam_width=4、
  finalists=8 保持）；本机 EIS-p-1 实测 98.5 s，允许 9~10 元件模型以补上低频支路。
  标准模式不变（6/10/1轮/64/16）。
* 界面 Auto Build 的对策建议新增：出现 `low_frequency_tail_misfit` 时提示 Nyquist 右端
  最低频 20% 点相对 RMS >3%，建议开 Thorough search 自动扩展更多元件组合。
* EIS-p-1 验证（Modulus、DRT hints 关）：
  - 旧 Thorough 第一 `L1+RC+2RQ+Rs`（8 元件/10 参数）：R²=0.998367、rel. RMSE=1.947%、
    BIC=-1184.485，Nyquist 右端 0.1212 Hz 拟合 −Im=1102 vs 实测 1281（最低20%相对 RMS 3.47%、
    最大5.63%）；新 flag 命中其 `low_frequency_tail_misfit`；
  - 新 Thorough 第一 `L1+2×RC+2×RQ+Rs`（10 元件/12 参数）：BIC=-1356.209、R²=0.999690、
    rel. RMSE=1.036%、最低20%相对 RMS 1.43%、0.1212 Hz 拟合 −Im=1273 vs 实测 1281；
    仍 flags residual_structure（非完美，但右端不再下垂）。
* 测试：diagnose_fit 的新 flag（人为抬高最低频 20% 残差）、HTML 报告的 flag 说明、
  Thorough 配置值（10/12/3/4/160/8/32）更新断言。README/使用手册/CODE_REVIEW §88。

### EIS 拟合贴合度诊断与 Thorough 搜索

* 新增诊断 flag `high_relative_error`（`rmse_rel >10%`，即对 |Z| 的 RMSE 归一化）：
  提醒 R² 可能被低频大阻抗点抬高、而高频小阻抗点相对贴合不足。HTML 报告补充该 flag 的
  中文解释。
* 界面：
  - Weighting 选 Uniform / Proportional 时显示橙色提醒：R² 会被低频大阻抗点主导，建议看
    rel. RMSE/残差图并通常使用 Modulus (1/|Z|)；切回 Modulus 自动隐藏；
  - Candidate 详情新增 `rel. RMSE=...%`；
  - Auto Build 完成后按最佳候选 flags/相对误差追加可操作建议（如相对 RMSE 偏高、参数
    不可辨识 → 建议改 Modulus；residual_structure → 建议试 Thorough search）；
  - 新增 `Thorough topology search` 复选框（默认关）：max_elements=8、max_parameters=12、
    2 轮邻域、beam_width=4、最多 100 候选、finalists=8；标准模式仍为 6/10/1/3/64/5。
* 真实 EIS-p-1 验证：Uniform+DRT hints 的自动第一 R²=0.999786 但 rel. RMSE=25.45%，
  Rs=0.18±2.52 Ω，高频 Re 实测 4.99 vs 拟合 1.42 Ω（flags: high_stderr、high_correlation、
  residual_structure）；切换 Modulus 后 R²=0.999162、rel. RMSE=3.45%、Rs=4.34 Ω（仅
  residual_structure）；Modulus+Thorough 找到 8 元件/10 参数模型，rel. RMSE=2.11%、
  BIC -1024.48 → -1161.17，残差仍非完美。说明应看 rel. RMSE/flags 而非单看 R²。
* 更新 README/使用手册的 Weighting 与 Thorough 说明、CODE_REVIEW §87；测试补充
  high_relative_error 与 UI hint/Thorough 配置断言。

### 自动拟合后生成分析报告（HTML）

* 新增 `src/core/circuit_report.py`：把 Auto Build 当前选中的候选生成自包含 HTML 报告，含
  数据/搜索概况、所选电路公式与规范形式、R²/RMSE/相对 RMSE/加权 chi2/dof/BIC/AICc、
  参数值 ± 标准误差/相对标准误差、诊断 flags 中文解释、完整候选排名表、
  内嵌 PNG 的 Nyquist/Bode/相对残差图、搜索预算/方法与解释边界。
* 拟合界面（`src/modules/circuit_fit.py`）：Auto Build 完成或点击候选行后自动在输入
  EIS 文件同目录写出 `<源文件名>_EIS_Analysis_Report.html`，切换候选时按当前候选更新；
  新增状态行、`💾 Save Analysis Report As...`（另存 HTML）与 `📄 Open Report`（系统浏览器打开）；
  加载新文件/更改 Weighting/Robust/手动拟合会重置报告状态（不删除已生成文件）。
  报告生成失败只日志提示，不阻断候选预览与拟合。
* 新增 `tests/test_circuit_report.py`（4 项）：报告内容/三项内嵌图/指标/参数/无 flags 提示、
  flags 与解释/非法选择/失败候选、选中非第一候选的标注、写文件（含嵌套目录）与默认路径。
  原 `tests/test_circuit_fit_ui_auto.py` 增加自动生成、状态、另存、加载/加权更改清理的断言。

### EIS 拟合界面接入自动建电路（P4）

* `🔌 EIS Equivalent Circuit Fitting` 页面新增 **`2b. Auto Circuit Builder`**：
  - `🧠 Auto Build Circuit && Fit` 在后台线程运行 P3 `search_circuits`（15 个种子 + 可选邻域扩展）；
    界面显示状态/进度、可 `Cancel`（协作式，保留已完成候选）；搜索期间锁定会改动数据的控件；
  - 候选表列出 `# / Circuit / BIC / R² / p`；点击任意行，左侧参数表/指标与右侧
    Nyquist/Bode/Residuals 切换到该候选，详情显示 AICc、ΔBIC、flags、origin、refined；
  - `💾 Export Candidate Ranking CSV...` 导出全部候选（BIC/AICc/ΔBIC/R²/参数/flags 等）；
    原 `💾 Export Fit CSV...` 导出当前候选的逐频点拟合；
  - `Auto neighbor expansion` 默认开；`DRT τ hints` 可选默认关。Auto Build 使用 linear loss
    与当前 Weighting；Robust 开关只影响手动拟合。改 Weighting/Robust 会清空自动候选。
* 手动 `Circuit model` 下拉从 4 个命名模型扩展到 **15 个预设**：追加 11 个 DSL 扩展
  （L+RC/RQ、2×RC、RC+RQ、R(RC)W、RC/RQ+Ws/Wo、2×RQ+W 等），选择后 `Run Circuit Fit`
  走通用 `fit_network`；原有 4 个模型路径与参数/派生量不变。
* `main.py` 关闭窗口时调用各模块可选 `shutdown()`；拟合页的 `shutdown()` 会请求取消并等待
  自动搜索线程退出，避免关闭窗口时留下运行中的 QThread。
* P3 搜索加入可选 `cancel_check` 协作取消（返回部分候选且 `stop_reason="cancelled"`）；
  新增 `export_search_candidates()` 候选排名 CSV 导出。
* 新增 `tests/test_circuit_fit_ui_auto.py`（3 项）：扩展预设手动拟合、后台搜索→候选→
  参数/图/导出→换数据清理、Weighting 更改清理；`test_circuit_search.py` 增加取消/导出 1 项。

### 自动搜索等效电路与 BIC/AICc 排名（P3，核心编程接口）

* 新增 `src/core/circuit_search.py`：
  - `default_seed_circuits()`：15 个常用种子（现有四模型、2RC、RC+RQ、L+RC/RQ、
    RC/RQ+Ws/Wo、2RQ+W、2RC+W 等）；
  - `neighbor_circuits()`：用 DSL 做可复现的拓扑邻域扩展（加 L/Q/C/W/Ws/Wo、
    加 R∥Q/R∥C 支路、C↔Q、W↔Ws/Wo、支路内扩散等），按 `structure` 去重并设元件/参数上限；
  - `information_criteria(result)`：在相同数据/加权/线性损失下给出 `(BIC, AICc)`（n_obs=2N）；
  - `diagnose_fit(result, circuit)`：参数边界、标准误差、相关矩阵、残差频率结构、
    重复 τ、频段外 τ 等诊断 flags；
  - `search_circuits(freq, z, ...)`：种子筛选 → BIC 前 `beam_width` 名做束搜索邻域扩展 →
    前 `finalists` 名带 warm start 精修 → 排序，返回 `CircuitSearchResult` 与
    `CircuitCandidate(result/bic/aicc/delta_bic/flags/origin/refined...)`；可用
    `CircuitSearchConfig` 调预算；支持 `seed_circuits` 与可选 DRT τ 提示（`drt_tau_hints`，
    默认关闭；开启方式 `use_drt_hints=True`）。
* 修复/改进了通用拟合初值排序：先让所有 τ 布局各拿到一个标准起点（alpha=0.85、均分 R），
  再补充其它 alpha/电阻分配；`max_starts=4` 的快速筛选也能找到真实两支路 R(RQ)(RQ)
  的拟合（此前会被同一布局的 3 个 alpha 变体占满起点预算）。
* `CircuitFitResult` 增加 `covariance` 字段（优化坐标下的协方差矩阵，缺失为 None），
  供相关矩阵/可辨识性诊断使用；其它字段与旧接口不变。
* 以上为 P3 核心提交；后续 P4 已把 Auto Circuit Builder 接入界面（见本文件顶部条目）。
* 新增 `tests/test_circuit_search.py`（7 项）：种子/邻域唯一性与边界、BIC/AICc 公式、
  诊断 flags、特征时间、精确 RC 排名、带噪 RQ+W 的束搜索找回与精修、配置/输入校验。
* 对 `D:\experimentaldata\JYM\Cs` 的 55 条实测谱逐条搜索验证：默认搜索的最佳 BIC
  不差于 `R(RQ)(RQ)` 基线（详细数值见 `CODE_REVIEW.md` §84.4）。

### 电路 DSL 与任意拓扑拟合（P1/P2，核心编程接口）

* 新增 `src/core/circuit_dsl.py`：Element / Series / Parallel 三种节点组成的串并联电路 DSL，
  支持 `R`、`C`、`L`、`Q`（CPE）、`W`（半无限 Warburg）、`Ws`（有限长度扩散）、
  `Wo`（有限空间/阻塞扩散）；全部带参数定义、物理边界与复阻抗求值。
  `series()/parallel()` 自动展开嵌套并按 canonical 排序，`structure` 可忽略参数名做拓扑去重；
  参数名重复会在构造时报错。现有四个固定模型与 DSL 对应拓扑的公式已逐点（1e-12）核对。
* `core/circuit_fit.py` 新增 `fit_network(freq, z, circuit, ...) -> CircuitFitResult`：
  可拟合任意 DSL 拓扑，支持 `uniform/modulus/proportional` 加权、linear/soft-L1 损失；
  自动从高频/低频、`-Z''` 局部峰、Warburg 低频虚部与高频感抗估初值，
  默认多起点（最多 32 个，可调）；`initial_params` 支持父模型 warm start，
  `tau_hints` 可传 DRT 峰时间常数（留给 P3 自动搜索接入）。
* 拟合核心抽出共享引擎，命名模型与通用网络共用参数边界、TRF 多起点、Jacobian 协方差
  标准误差、`R2`/RMSE/相对 RMSE/加权 `chi2/dof`；旧 `fit_circuit` 四模型接口与 UI 保持不变。
  `CircuitFitResult.model` 现在也能返回通用 DSL 拓扑的模型规格（`model_key=circuit.formula`）。
* 新增 `tests/test_circuit_dsl.py`（7 项）与 `tests/test_circuit_network_fit.py`（6 项）：
  各元件闭式公式、串并联求值、规范化/去重/重名拒绝、旧四模型等价性；
  通用拟合对 RC/CPE/两支路/电感/半无限与有限扩散合成谱的精确恢复、
  warm start、`tau_hints`、非法输入校验（后续 P3/P4 已实现，见上）。

### EIS 等效电路拟合模块（新功能）

* 左侧 `MODULE NAVIGATION ROUTER` 新增 **`🔌 EIS Equivalent Circuit Fitting`**：
  加载一条 EIS 谱（与单谱相同的 `core.io.read_eis` 读取层）→ 选择等效电路 → `🔌 Run Circuit Fit`
  → 在 `3. Fit Results` 查看参数、标准误差、CPE Q（RQ 支路）、特征频率与拟合优度。
* 提供四个电路模型（第一个为默认，严格对应图中电路）：
  - `R(RC)`（默认，图示电路）：Rs + Rct/(1+jω·Rct·Cdl) = Rs + (Rct ∥ Cdl)，参数直接为
    Rs、Rct、Cdl（F），并派生 f0 = 1/(2π·Rct·Cdl)；
  - `R(RQ)`：Rs + Rct/(1+(jωτ)^α)；
  - `R(RQ)(RQ)`：Rs + 两个 R∥CPE 支路；
  - `R(RQ)W`：Rs + Rct/(1+(jωτ)^α) + σw/√(jω)。
* 支持 `Uniform（等权）`、`Modulus（1/|Z|，默认）`、`Proportional（1/|Z|²）` 三种加权，
  以及可选的 soft-L1 稳健损失（抗离群点）。正参数 log10 缩放并带物理上下界，
  数据启发式初值 + 多起点取最优，使用 `scipy.optimize.least_squares`（TRF）。
* 结果给出参数标准误差（Jacobian 协方差、自由度校正、log 参数 delta 方法）、派生量
  `Q = τ^α/R`（RQ 支路）、`f0 = 1/(2πτ)`（或 RC 的 `1/(2π·Rct·Cdl)`），以及 `R2`、`RMSE`、
  相对 RMSE 与加权 `chi2/dof`；
  数据不足或不可辨识时不伪造数值（标准误差显示 `—`）。
* 右侧可切换 **Nyquist (measured + fit)**、**Bode (|Z| & phase)** 与 **Residuals** 三个视图，
  空状态只显示居中提示、不画坐标轴/刻度；**`💾 Export Fit CSV...`** 导出逐频点的实测/拟合/残差。
* 核心 `src/core/circuit_fit.py`（不依赖 Qt）与界面 `src/modules/circuit_fit.py` 分层；
  新增 `tests/test_circuit_fit.py`（14 项：四模型合成恢复、所有加权/稳健损失、非法输入、
  CSV 导出、界面默认 R(RC)/加载/拟合/三视图/失效重算/导出，以及 Cs 无表头 5 列格式）。
* 用 `D:\experimentaldata\JYM\Cs` 的 55 条 EIS-p/EIS-n 实测谱（28 + 27，67~72 点）逐条验证：
  `R(RC)` 55/55 收敛，`R2` 0.493~0.910（中位 0.815），相对 RMSE 23.0%~33.5%。这些谱有压扁弧和
  低频上翘，单个理想 RC 可运行但不能完整描述；同批数据 `R(RQ)(RQ)` 的 `R2` 为 0.995~1.000，
  `R(RQ)W` 为 0.906~0.998，实际分析请结合残差选型（详见 `CODE_REVIEW.md` §82）。

### 批量预览空状态修复

* 批量流水线右侧在未导入 EIS、尚无 DRT 结果或目录中没有可用的 DRT X/Y 列时，
  原先会调用 `_apply_scientific_grid` 画出 "EIS Data Preview" / "DRT Result Preview" 的标题、
  坐标轴与 0~100 假刻度，看起来像已有数据。现在只显示居中的空状态提示文字，
  不绘制坐标轴、刻度、图例或颜色条。
* 新增 `tests/test_empty_preview.py`（2 项）锁定空的 EIS、空的 DRT 与无可解析列三种情况。

### 仓库布局重构（根目录只保留 git / md / cmd）

* 根目录不再保留 Python 源码与配置文件：`main.py`、`drtcli.py`、`core/`、`modules/`、
`style/` 全部迁入 `src/`；根目录现在只有子目录、`.gitignore`、
  Markdown 文档和两个 `.cmd` 启动器。
* 测试夹具与配置迁入 `tests/`（`conftest.py`、`pytest.ini`）；依赖与打包配置迁入
  `packaging/`（`requirements.txt`、`pyproject.toml`、`DRTexpress.spec`、运行时钩子）；
  `Instruction manual.txt` 迁入 `docs/`。
* 所有引用同步更新：
  - cmd 启动器自动定位并运行 `src\main.py` / `src\drtcli.py`；
  - 测试：`python -m pytest -c tests\pytest.ini`；依赖：`pip install -r packaging\requirements.txt`；
  - 打包：`python -m PyInstaller --noconfirm packaging\DRTexpress.spec`；
  - `tools/lint_probe.py`、`tools/coverage_probe.py`、CI 与 `tests/test_app_safety_net.py` 同步新路径。
* 新增 `tests/test_repo_layout.py`（3 项）锁定根目录白名单与各子目录布局。

### Windows cmd 启动器（无需 exe）

* 新增 `Start-DRTexpress.cmd`（双击启动 GUI，参数原样传给 `main.py`）与
  `drtcli.cmd`（无头命令行包装，退出码原样返回），两者共用 `scripts\launch.cmd`。
* 自动定位可用 Python：`DRTEXPRESS_PYTHON` → 项目内 `.venv`/`venv`/`runtime` →
  conda 环境 `ml`（可用 `DRTEXPRESS_CONDA_ENV` 改名，搜索常见安装位置）→
  当前激活的 conda 环境 → `py -3`/PATH 上的 `python`；每个候选都先用真实入口做导入检查，
  不会误用缺 PyQt6 的系统 Python；全部失败时给出安装指引。
* 出错时窗口暂停显示错误（`DRTEXPRESS_NO_PAUSE=1` 可关闭），
  `DRTEXPRESS_DRY_RUN=1` 只打印最终选用的解释器与入口命令便于排障。
* 新增 `tests/test_cmd_launchers.py`（8 项）覆盖 ASCII/CRLF、跨目录启动、参数透传、
  解释器覆盖与回退、CLI 真实运行和退出码传递。

### 鸢系列配色（Plot Settings → Colormap）

* Colormap 下拉新增一个 **鸢系列（代号鸢角色配色）…** 入口（不直接展开 16 张配色卡）；
  点击它弹出配色选择窗，每个选项带左对齐的色带预览与角色名，点击色带即应用，下拉入口
  随后显示当前配色（如"鸢系列 · 郭女王（16 色）"）。选完配色后选择窗**保持打开**，
  可以连续试不同配色，只有点击 Close / 关闭窗口才退出；从未选过配色就关窗会回到点击前的色阶。
* 可选配色（共 39 张）：原有 16 张（郭女王、刘豹、安期、张飞、张角、刘璋、庞德、马腾、
  阿蝉·貂蝉、法正、张辽（三色）、张辽（五色）、诸葛亮、诸葛瑾、庞羲、戏学）+
  第二批 19 张（陈登·泰王、陈登、唤星、双蛇、孔融、满宠、孙权、史子眇·赴烛、史子眇、
  荀攸、甄宓、钟繇、诸葛诞、傅融（三色）、傅融（十六色）、孙策（四色）、孙策（十六色）、
  袁基（五色）、袁基（十六色））+ 第三批 4 张（刘辩、左慈、陈群、陈应）。
  重复提供的诸葛瑾配色卡只保留一份。
* 颜色按配色卡从左到右的顺序取自卡片上标注的数值（16 色卡用 R/G/B，3~5 色卡用 HEX）；
  3~5 色卡按等间距插值成连续渐变，16 色卡保留全部 16 个色标。
* 这些色阶可用于所有 DRT 与 EIS 视图（Nyquist 叠加、3D 瀑布、平面曲线、2D Map、
  山脉图、立体阴影面），并像内置色阶一样支持"反转配色"与自定义越界颜色；
  所选色阶计入 QSettings 视图设置与项目清单的 `view_settings`。
* 新增 `tests/test_yuan_colormaps.py`（59 项，含 39 种配色参数化）：色阶首末色/中间色与配色卡一致、
  反转与越界颜色、单入口点击弹窗与取消回退、配色保存恢复、EIS 3 种与 DRT 4 种视图的渲染颜色。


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

### 批量预览：纵向等间隔偏移（2D 瀑布）

* 新增 `纵向等间隔偏移 (Vertical offset)` 开关 + 步长 Δ（Ω）：第 i 条谱画成 `-Z'' + i·Δ`，
  形成等间距堆叠，谱多（例如 55 条）时也能一条条看清。
* 纵轴标题标出 `(+ k×Δ Ω)`；该模式**自动退出等比例**（纵轴已不是纯 -Z''）。
* 两种风格（Plane Curve / Nyquist Overlay）都支持；默认不开启（偏移会改变纵轴含义）。

### 批量预览：每个 EIS 点都保留并如实报告

* Nyquist 叠加不再稀疏化标记（之前每约 12 点才标一个，看起来像点被删了），
  现在**每个频点都有标记**。
* 读取层的"少点"不再静默：同一频率出现多次时仍会合并（同一 f 两个 Z 无法同时参与拟合），
  但会写入说明并在平台日志显示 `EIS 读取说明（点变少的常见来源）`；
  无效行也照旧报 `剔除 N 个无效行`。

### 颜色与曲线样式：独立 `style/` 包 + 色标范围钳制

* 新增 `style/` 包（`colors.py` / `curves.py`，不依赖 Qt）：
  色阶目录、颜色解析、曲线样式与按序列取色全部集中到这里。
* **色标可设范围**：勾 `手动色标范围` 后填 min/max（例如 0~20），
  **高于上限用上限颜色、低于下限用下限颜色**（默认行为，不画箭头）。
* **越界颜色可自定义**：`under` / `over` 两个输入框可填 HEX 或 `R,G,B`，
  也可用 🎨 取色器选；填了自定义色时 colorbar 两端自动出现箭头。
  留空 = 用色阶自身的首/末色。
* 2D 热图已按此绘制（`levels` 恰好覆盖 [min, max]），平台日志会报
  `色标 color 0 ~ 20（低于下限 N 点、高于上限 M 点按边界颜色）`。

### 批量预览：绘图设置收进一个弹窗

* 原来铺在第二行起的 5 行控件（纵向偏移+步长 / 等比例坐标 / Ratio (H:W) /
  色标范围 min·max / under·over 颜色 / Curve Style）全部收进 **`⚙️ Plot Settings`** 弹窗，
  按钮就放在第一行（`Display View | Render Style | Colormap` 那一栏的末尾）。
* 按钮文字会摘要非默认设置，例如 `⚙️ Plot: Δ=75, 0~30, 细线 + 每点标记`。
* 控件的属性名与信号连接未变，因此渲染逻辑与已有测试不受影响。

### 批量预览：坐标范围控件 + Colormap 迁入设置弹窗

* 新增 **`📐 Axes`** 按钮（在第一行）：点击打开 `Axis Range` 窗口，可设 `X min/max`、
  `Y min/max`，并选择**是否按 log10 输入**（τ/f 这类跨数量级的轴勾上后填 -6~2 即 1e-6~1e2）。
  默认自动；按钮会显示当前范围，如 `📐 Axes: X -4~1 (log10)，Y 0~30 (值)`。
* `Colormap` 从第一行**迁入 Plot Settings 弹窗**，与颜色/色标设置放在一起。
* 范围换算与校验实现在 `style/axes.py`（纯逻辑，可单测）。

### 批量预览：电压轴（初→末→初）+ Axis 弹窗整理

* `Ratio (H:W)` 移入 **Axis Range** 弹窗；`Y 按 log10 输入` 删除（纵轴通常是序号/γ/电位）。
* Axis Range 新增 **`纵轴用电压（初 → 末 → 初）`**：默认 **1.5V - 4.3V - 1.5V**。
  勾上后 2D 热图的纵轴从"时间序号"变成 **`Potential (V)`**，按三角扫描映射，
  呈现参考图那种 1.5→4.3→1.5 的折返形状。
* 电压映射与"手动坐标范围"**互不依赖**；按钮会显示
  `📐 Axes: auto | V 1.5→4.3→1.5`。

### 批量预览：电压纵轴改成"折叠轴"

* 修正语义：`1.5V - 4.3V - 1.5V` 是**测量电位随序列的变化**，不是纵轴的三个刻度值。
  纵轴因此是**折叠轴**：坐标是位置，刻度标签才是电压 ——
  **下边沿 1.5 V / 中间 4.3 V / 上边沿 1.5 V**（同一电位在首尾各出现一次）。
  刻度只标这三处，中间电位不显示。
* 电压模式下不再套用手动 Y 范围（纵轴单位已变成位置），X 范围照常生效。

### 批量预览：虚线网格默认关闭

* 修：该开关此前与 `Close` 按钮占用同一网格格，按钮盖住勾选框导致"点不上"；现已分行放置。
* 新增 `显示虚线网格 (Grid)` 开关（在 Plot Settings 里），**默认关闭** ——
  2D 热图不再被虚线网格盖住；需要时勾上即可恢复所有视图的网格。

### 批量预览：Axis 弹窗增加字体/刻度/边框控制

* **字体**：可设字体种类（含微软雅黑/黑体/宋体；没装则自动回退）与字号；
* **刻度**：X 轴与 Y 轴的刻度线粗细**分别**可调；
* **边框**：四条边框粗细可调；
* 三组控件都在 **Axis Range** 弹窗内，逻辑在 `style/axes.py`（可单测）。

### 批量预览：刻度长度、标签显隐、电压边沿标签位置

* **刻度长度**：X 轴与 Y 轴分别可调（默认 3.5；允许 0，刻度缩进去只剩边框）；
* **标签显隐**：标题 / 横轴标签 / 纵轴标签可分别关闭；
* **电压边沿标签**：折叠轴上下边沿的电压标签可**分别**上下移动
  （位置单位；偏移上限为跨度的 45%，避免三点重合导致报错）。

### 批量预览：新增曲线控制弹窗

* 第一行新增 **`📈 Curve`** 按钮，弹窗里集中：`Render Style`、`纵向等间隔偏移`、
  `Curve Style` 预设，以及**线与点分开**的控制 —— 线宽/线型/透明度、标记形状/大小/边宽。
* 标记形状可选 **球体（近似）**（圆点 + 深色描边；这是视觉近似，不是真三维球面）。
* `Curve Style` 预设现在只负责把值填进控件，最终以控件为准。

### 批量预览：标记分二维/三维

* 标记形状分成**二维**（圆点/方块/三角/菱形/叉/十字/球体二维近似）与
  **三维**（`球体（3D 近似）`）两组。
* `球体（3D 近似）` 用"底盘 + 压暗描边 + 偏左上高光"三层叠加伪造球面明暗
  （matplotlib 的 marker 本身没有明暗；这是视觉近似）。
* 线与点仍分开控制；切回二维标记会自动去掉额外的散点层。

### 批量预览：刻度数字显隐、标记描边开关

* Axis 弹窗新增 `显示横轴刻度数字` / `显示纵轴刻度数字`（与轴标题分开控制）。
* Curve 弹窗新增 `标记有边`：关掉后标记不描边（球体近似也会去掉暗边）。
* 修：**等比例坐标开启时，字体/刻度/边框设置全部不生效** ——
  原实现里等比例分支提前 `return`，把 `apply_text_and_frame` 跳过了；
  同时删掉了网格关闭分支误把边框宽度重置为 1.0 的代码。

### 批量预览：双色/三色自定义渐变

* Colormap 新增 **`双色渐变（自定义两端）`** 与 **`三色渐变（自定义两端+中间）`**。
* 选中后可用 Plot Settings 里的三个取色按钮指定颜色：双色用前两个（两端），
  三色用三个（起点 / 中间 / 终点）；其余色阶时按钮禁用并给出提示。
* 越界颜色（under/over）与自定义渐变可同时使用；非法颜色自动退回默认色。

### 批量预览：修复 2D 热图不应用自定义渐变

* 修：选"双色/三色渐变"后 **2D 热图与色标仍用内置色阶** ——
  `color_limits` 内部调用 `build_cmap` 时没有转发自定义颜色，已补上。

### 批量预览：导出预览图（可选格式与分辨率）

* 第一行新增 **`💾 Export`** 按钮：把当前预览图导出为 **PNG / TIFF / JPEG / PDF / SVG / EPS**。
* 可选 **DPI**（30–2400，默认 300）与**透明背景**（JPEG 自动降级为白底并提示）。
* 位图会提示"输出像素 = 图幅(英寸) × dpi"；矢量格式提示与 DPI 无关。
* 导出后写入日志并弹出完成提示（含路径、格式、DPI、文件大小）。

### 批量预览：颜色条样式（双击颜色条打开）

* **平头**选项：色条两端不再有三角箭头（像参考图那样齐平）；
* **手动刻度间隔**：例如填 50 就得到 50、100、…、400（0 = 自动）；
* **刻度长度 / 粗细**、**数值字号 / 字体**都可调；
* 入口：**双击预览图里的颜色条** 弹出 `Colorbar Settings` 窗。

### 批量预览：越界颜色修正 + 双击打开设置

* 修：**平头色条下"越界颜色"不生效**（超范围区域是白色空洞）。现在平头时会把数据夹到
  色标范围内，并把 under/over 颜色烤进色阶两端，因此越界值照样上色且色条齐平。
* Plot Settings 改为**双击绘图区**打开；第一行的 `⚙️ Plot` 按钮已取消。
* **双击上下左右边框不会弹窗**（8 px 边距判定），双击颜色条仍打开颜色条设置。

### 批量预览：轴控制拆成三个窗口，按双击位置弹出

* 原来的 `Axis Range` 拆成 **X Axis / Y Axis / Frame & Ratio** 三个窗口。
* **双击横轴**（底部轴带）→ X 轴控制；**双击纵轴**（左侧轴带）→ Y 轴控制；
  **双击绘图区**→ Plot Settings；**双击图面空白**→ Ratio（画框/边框/字体）。
* 手动范围改为 **X / Y 各自一个开关**：只勾 X 就只固定 X。
* 双击上/右边框不弹窗。

### 批量预览：取消第一行的 Axes 按钮

* 拆窗后轴设置可直接双击打开，`📐 Axes` 按钮已撤销；
  第一行现在是 `Display View | 📈 Curve | 💾 Export`。

### 批量预览：配色反转 + 自定义渐变合并

* 新增 `反转配色（冷 ↔ 暖）` 开关：把内置色阶的着色顺序倒过来
  （对自定义双色/三色渐变无效，选它时会自动禁用并提示）。
* 原来下拉里的"双色渐变 / 三色渐变"两项合并为一项 **`自定义渐变（双色 / 三色）`**；
  旁边一个 **`🎨 自定义渐变…`** 按钮，点开弹窗里选双色或三色并设颜色。
* 两者都在 **Plot Settings** 窗口中。

### 批量预览：标签控件（内容 / 字号 / 上下标）

* 横轴、纵轴、颜色条各有一个 **`🏷️ …标签…`** 按钮，点开设置窗可改：
  **内容**（支持 `$…$` 上下标，如 `$H_2O$`、`$x^{2}$`、`$\tau$`）、**字号**、**显示与否**。
* 横轴/纵轴标签的**字号与字体种类都可以各自独立**控制（字体下拉在各自的标签窗里，没装的字体会自动回退）。
* `$` 不成对时会退化成纯文本并给出提示，不会让整张图渲染失败。
* 修：颜色条标签的**字号与字体此前不生效**（标签窗与颜色条窗的控件同名互相覆盖，且标签字体误读刻度字体）。现在标签字号/字体/内容独立生效，刻度**数字**字号另有单独控件。
* 颜色条的**刻度数字字体**与**标签字体**现在完全独立（各有下拉、互不回落）。

### 批量预览：山脉图支持电压纵轴

* 修：山脉图（Ridge Plot）勾选"纵轴用电压"后，**纵轴标签与刻度数字也会跟着变** ——
  标签变 `Potential (V)`，刻度变 `1.5 / 4.3 / 1.5`（折叠轴），不再是
  `Gamma_Ohm + Cascade Offset` 与一串普通数值。

### 批量预览：新增"立体阴影面"渲染风格

* Render Style 新增 **`3D Relief (立体阴影面)`**：**二维坐标框 + `LightSource` 山体阴影**，
  画出带光影的强度场。
  * 保留完整矩形边框（四边 spine 可见），**不是三维轴、不可拖动旋转**；
  * 横轴取 `log10(τ)`（最多 4 个十年刻度，避免拥挤）；
  * 继承配色设置（自定义渐变/反转/越界色/手动范围）与颜色条设置（双击可调）；
    电压纵轴同样生效（`1.5 / 4.3 / 1.5`）；
  * 修：等比例坐标会把该风格的画框压成细条（已强制 `aspect='auto'`）；
    修：手动 X 范围在 log10 坐标上被二次换算（已按 log10 语义重设）。
* 已移除此前的"平滑色彩面"（与 2D Map 重复）与"三维曲面"（无边框、可拖动）。

### 批量预览：3D Relief 改为"曲面着色、下方不填充"

* **3D Relief** 现在把曲面几何（基线 + γ）交给 `pcolormesh` 着色，
  但**不做"基线→曲线"的填充**，并把强度低于 12% 的单元掩掉：
  于是曲线下方是白的，只有曲面本身有颜色 —— 与山脉图（每条曲线下方填色）不同。
* 仍是普通二维轴：**有完整边框、不可拖动**；对数 τ 轴正常；等比例不会压扁画框。
* 山脉图（Ridge Plot）恢复原样（填色 + 黑色描边 + `Gamma_Ohm + Cascade Offset`）。
* 修：3D Relief 勾选"纵轴用电压"时，三个电压标签曾**全挤在轴底部** ——刻度按行号设置，而该轴坐标是"层基线 + γ"；现改为落在基线上（0 / 中 / 顶）。

### 批量预览：颜色条间距控件 + 颜色条创建入口收敛

* Colorbar Settings 新增 **`与图间距`**（0~0.40，默认 0.02）：调大后主图变窄、色条远离图。
* 颜色条的创建/应用收敛到 `_create_colorbar`：Nyquist 叠加、2D Map、3D Relief 统一走同一入口，
  因此"平头 / 刻度长度 / 刻度粗细 / 数字字号 / 与图间距"对所有带色条的风格一致生效
  （2D Map 以前用固定 `add_axes`，间距控件对它无效）。
* 修：切换风格后 `self._colorbar` 可能残留**已销毁**的旧色条引用（双击会操作失效对象）；
  现在每次渲染先清空。

### 批量预览：修颜色条标签不显示 + 整组图居中

* 修：在「颜色条标签…」里填的内容/字号**不生效** —— 默认标签（列名）在套样式之后又被
  `set_label` 覆盖了。现在先设默认标签、再套自定义样式。
* 新增：**主图与颜色条作为一个整体水平居中**，不会再因为调 Ratio 或色条占位而看着偏右。

### 批量预览：颜色条纵向长短控件

* Colorbar Settings 新增 **`与图长度`**（0~1，默认 0）：**0 = 与主图等高**，
  数值越小色条越短（纵向自动居中）。
* 复核"平头（不显示两端箭头）"：代码路径正常（设了越界颜色时也能从 `both` 变 `neither`）。
  **提示：改的是 Python 源码，需重启应用才生效。**

### 批量预览：颜色条精确跟随主图

* 修：颜色条与主图**高矮对不上**（改 Ratio 后更明显）—— 原因是 `ax=` 方式的色条
  会在每次重绘时按旧框重算位置，而 Ratio 是绘制时才生效的。
* 现在改用 `cax=` 自建轴：纵向与主图等高（或按 `与图长度` 精确缩放并居中），
  横向按 `与图间距` 摆放并整体居中；`与图长度` 也变成严格线性（0.5 = 恰好一半高）。

### CHI 宏生成器：导出文件被占用时给出可操作提示

* 修：目标文件正被其它程序打开（MobaXterm/记事本/Excel）时，导出只报
  `[Errno 13] Permission denied`，用户不知道该怎么办。
* 现在会说明三种常见原因（被占用 / 只读 / 杀软拦截），并可**另存为**换路径重试；
  文件被锁时不会强行写入。

### 批量预览：刻度方向/颜色与标签分别加粗

* 颜色条新增 **刻度方向**（向外 / 向内 / 不显示）与 **刻度颜色**（只改刻度线，不改数字）。
* 纵轴新增 **刻度线三档**（无 / 向外 / 向内）；「不显示」时主/次刻度长度都归零。
* 轴标签加粗改为 **X / Y 分别控制**（默认都加粗，保持原观感）。

### 批量预览：修"颜色条刻度颜色选了没反应"

* 该按钮原本被做成"再点一次 = 恢复默认"的开关，用户选完颜色再点确认就把颜色清掉了。
* 现在每次点击都打开取色器，恢复默认改用独立的 **↺** 按钮；按钮上显示当前色号。

### 批量预览：修刻度颜色"改了没变化"

* 两个真原因：① 直接给刻度 artist 设色会被 `Colorbar.update_ticks()` 在绘制时重建冲掉
  （改用 `tick_params(color=…)`，并还原 `labelcolor` 保证"只改线"）；
  ② `方向=向内` 的刻度 zorder 低于色块，被整片颜色盖住（已提到 10）。
* 验证方式也升级：从"读属性"改为**在最终画布上数像素**，避免"属性对但画面没变"。

### 批量预览：山脉图补颜色条

* Ridge Plot 的颜色编码"第几条谱"，但一直没有色标；现在补上
  （标签 `Step index (p → n)`，与主图等高居中），并同样受颜色条设置控制。
* 顺手删掉该分支里重复的两行初始化。

### 批量预览：修山脉图电压刻度挤在一起

* 根因：Ridge 分支末尾残留了一段"连续场实验"的收尾代码，用**行号**设刻度，
  覆盖了正确的"行号 × 层间距"换算，三个标签全落在轴底部。
* 删掉重复代码后：`0 / 1040 / 2081` 均匀铺开，非电压模式标签恢复 `Gamma_Ohm + Cascade Offset`。

### 审查修复（数值主干 / 配置续跑 / 渲染 / 批处理）

* **ARD 贝叶斯路径可用**（原来必崩 `UnboundLocalError`）；诊断字段按实际执行分支填写。
* **基块列名修正**：只开扩散模型时 `R_diff` 不再恒为 0，Re Data 不再丢扩散列。
* **批处理**：取消按钮真正调用 worker.cancel()；非法配置不再把 Run 按钮锁死；
  输入优先用本次预处理产物；加前缀的预处理文件能被重新发现。
* **渲染**：自定义色阶在平面曲线 / 山脉图 / 3D 瀑布不再报错；等比例开启时手动轴范围生效；
  DRT 预览按 mtime 缓存解析结果，调整样式设置不再重复读全部 CSV。
* **分峰/区间**：反演峰追踪遵循 `peak_model`；`Bootstrap Residuals` 可复现；
  Bayesian MAP + Bayesian Posterior 不再落空；Frequency 任意顺序与 NaN/0 输入被正确处理。
* **配置与续跑**：模板浮点往返精确；缺配置快照时拒绝续跑；本次成功的文件不再残留在 Skipped。
* **CHI 宏**：支持带表头 CSV；首点边界时仍生成反向对齐 CP；模式 1/3 目标越界在导出前被拦下。
* **工程化**：`osqp` 列入依赖；并发测试可 pickle；`lint_probe` 问题返回非 0 并扫描 `style/`；
  CI 增加 lint 步骤；覆盖率纳入 `style/`。

### 结构拆分与体验后续项

* `modules/drt_batch.py`（2412 行）拆分为 `batch_worker`（后台线程与文件发现）、
  `batch_view`（渲染与样式适配，`BatchViewMixin`）与薄 UI 壳；旧导入路径保持可用。
* 单谱模块：有计算在跑时不再允许并发启动第二个任务或加载/裁剪数据；重新反演、换数据、
  裁剪都会清掉按旧结果算出的分峰/稳健性/交互峰。
* 主题、全局字体与字号现在会保存到 QSettings，重启后恢复；窗口大小与左右分隔条位置也会恢复。
* 批量预览的控件重绘加 60 ms 防抖（一次操作只渲染一次）；直接调用渲染入口仍为同步。
* GUI 批量与命令行写出的曲线 CSV 列完全一致；项目清单只记录真正写出的曲线文件。
* 3D 瀑布视图遵循曲线样式设置；OSQP 回退到慢速求解器时日志会提示一次。
* 续跑改为以输入文件全路径（`Source_Path`）作为完成键，并在汇总表记录实际曲线名（`Curve_File`）；同名但不同目录的谱不再互相跳过或覆盖输出（重复 basename 输出加 `_1`/`_2` 后缀），旧汇总表仍按 basename 兼容续跑。
* `_init_ui` 的四个弹窗（Plot / Curve / Export / 轴与标签）拆成独立构建方法，主界面初始化从 668 行降到 228 行；控件与行为不变。

### 视图设置、Skipped 路径与渲染测试收尾

* `Skipped` 页新增 `Source_Path` 列并按输入全路径去重；同名不同目录的跳过记录不再合并，
  旧两列表格/旧 2 元组记录仍可读取。
* 批处理视图设置（色阶/色标范围/轴范围/标签/曲线样式/颜色条等）保存到 QSettings，
  启动并首次打开批量模块时恢复；同时写入 `Project_Manifest.json` 的 `view_settings` 供复现。
* 补强渲染级测试（画面上的标签显隐/字体、回填设置后的热图范围/色条/曲线属性），
  并修正 DRT 平面曲线忽略曲线样式的缺陷。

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
