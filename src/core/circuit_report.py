# src/core/circuit_report.py
"""自动建电路的分析报告（自包含 HTML：表格 + 内嵌 PNG 图，无 Qt 依赖）。

报告对象是 `CircuitSearchResult` 中当前选中的 `CircuitCandidate`。每次生成都包含：
数据概况、所选电路/拟合指标、参数 ± 标准误差、自动诊断 flags 及解释、候选排名、
Nyquist/Bode/残差图（base64 内嵌 PNG）、搜索预算与可复现信息。

诚实边界：自动报告不能替代物理判断。BIC/AICc 只是同一加权/线性损失下的工作信息准则；
flags（尤其 residual_structure / high_correlation / near_boundary）必须和残差图、
参数意义一起看；报告不会把“自动第一名”写成绝对正确。
"""

from __future__ import annotations

import base64
import html
import io
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from core.circuit_schematic import circuit_schematic_base64
from core.circuit_search import CircuitCandidate, CircuitSearchResult

FLAG_EXPLANATIONS: Dict[str, str] = {
    "not_converged": "优化器未报告收敛；该候选不应作为最终拟合结论。",
    "near_boundary": "至少一个参数贴近物理边界，可能受限或不可辨识。",
    "stderr_unavailable": "协方差奇异或自由度不足，部分参数标准误差无法估计。",
    "high_stderr": "部分参数相对标准误差 >50%，参数估值不稳定。",
    "high_relative_error": "按 |Z| 归一化的 RMSE >10%，曲线对高/低频小阻抗点的相对贴合不足；"
                           "R² 可能仍被大阻抗点抬高，请查看相对残差图并考虑 Weighting=Modulus。",
    "high_correlation": "参数强相关（|相关系数|>0.98），不宜脱离其它参数单独解释。",
    "residual_structure": "按频率排序的归一化残差仍有强 lag-1 自相关，提示模型缺项或系统误差；请结合残差图并比较其它候选。",
    "low_frequency_tail_misfit": "最低 20% 频率点的相对残差 RMS >3%：Nyquist 图右侧低频端仍不贴合；"
                                  "可能缺少串联 C/CPE、有限扩散等低频元件，或搜索预算不足。",
    "duplicate_tau": "两个支路的时间常数比值 <2，可能过度参数化或不可区分。",
    "tau_outside_band": "支路 τ 超出测量频段两端 10 倍以上，属于外推，需谨慎。",
}


def _num(value, sig: int = 6) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    if number == 0:
        return "0"
    if abs(number) < 1e-3 or abs(number) >= 1e4:
        return f"{number:.{max(1, sig - 1)}e}"
    return f"{number:.{sig}g}"


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _figure_base64(figure: Figure) -> str:
    """把 Figure 以 PNG 编成 data-URI 可用的 base64（不经过 pyplot 全局后端）。"""
    canvas = FigureCanvasAgg(figure)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight",
                   facecolor="white")
    canvas.draw()
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _plot_nyquist(result) -> str:
    order = np.argsort(result.freq)
    z_exp = np.asarray(result.z_exp, dtype=complex)[order]
    z_fit = np.asarray(result.z_fit, dtype=complex)[order]
    figure = Figure(figsize=(7.2, 4.4))
    ax = figure.add_subplot(111)
    ax.plot(np.real(z_exp), -np.imag(z_exp), "o", color="#2F6F8F",
            markersize=4.8, label="Measured")
    ax.plot(np.real(z_fit), -np.imag(z_fit), "-", color="#D95319",
            linewidth=1.8, label="Fit")
    ax.set_xlabel("Z' (Ω)", fontweight="bold")
    ax.set_ylabel("-Z'' (Ω)", fontweight="bold")
    ax.set_title("EIS Nyquist — measured + fit", fontweight="bold")
    ax.grid(True, alpha=0.3)
    try:
        ax.set_aspect("equal", adjustable="box")
    except ValueError:
        pass
    ax.legend()
    return _figure_base64(figure)


def _plot_bode(result) -> str:
    order = np.argsort(result.freq)
    freq = np.asarray(result.freq, dtype=float)[order]
    z_exp = np.asarray(result.z_exp, dtype=complex)[order]
    z_fit = np.asarray(result.z_fit, dtype=complex)[order]
    figure = Figure(figsize=(7.2, 5.0))
    mag, phase = figure.subplots(2, 1)
    mag.loglog(freq, np.abs(z_exp), "o", color="#2F6F8F", markersize=4.2,
               label="Measured")
    mag.loglog(freq, np.abs(z_fit), "-", color="#D95319", linewidth=1.8,
               label="Fit")
    mag.set_ylabel("|Z| (Ω)", fontweight="bold")
    mag.set_title("EIS Bode — magnitude & phase", fontweight="bold")
    phase.semilogx(freq, np.degrees(np.angle(z_exp)), "o", color="#2F6F8F",
                   markersize=4.2, label="Measured")
    phase.semilogx(freq, np.degrees(np.angle(z_fit)), "-", color="#D95319",
                   linewidth=1.8, label="Fit")
    phase.set_xlabel("Frequency (Hz)", fontweight="bold")
    phase.set_ylabel("Phase (°)", fontweight="bold")
    for axis in (mag, phase):
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
    return _figure_base64(figure)


def _plot_residuals(result) -> str:
    order = np.argsort(result.freq)
    freq = np.asarray(result.freq, dtype=float)[order]
    residual = np.asarray(result.residuals, dtype=complex)[order]
    z_exp = np.asarray(result.z_exp, dtype=complex)[order]
    relative = residual / np.maximum(np.abs(z_exp), 1e-30) * 100.0
    figure = Figure(figsize=(7.2, 4.2))
    ax = figure.add_subplot(111)
    ax.semilogx(freq, relative.real, "o-", markersize=3.2, label="Re residual")
    ax.semilogx(freq, relative.imag, "s-", markersize=3.2, label="Im residual")
    ax.axhline(0.0, color="#555555", linewidth=0.8)
    ax.set_xlabel("Frequency (Hz)", fontweight="bold")
    ax.set_ylabel("Residual / |Z| (%)", fontweight="bold")
    ax.set_title("Fit residuals (relative to |Z|)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    return _figure_base64(figure)


def _parameter_rows(candidate: CircuitCandidate):
    result = candidate.result
    rows = []
    if result is None:
        return rows
    for spec in result.model.params:
        value = result.params.get(spec.name)
        error = result.stderr.get(spec.name)
        relative = (error / abs(value)
                    if math.isfinite(error) and value not in (None, 0) else float("nan"))
        rows.append((spec.name, _num(value), spec.unit, _num(error),
                     (f"{relative * 100:.3g}%" if math.isfinite(relative) else "—")))
    return rows


def _candidate_flags(candidate: CircuitCandidate) -> str:
    if not candidate.flags:
        return '<span class="ok">无自动警告 flags</span>'
    return " ".join(f'<span class="badge">{_esc(flag)}</span>'
                    for flag in candidate.flags)


def _ranking_rows(search_result: CircuitSearchResult, selected_index: int) -> str:
    rows = []
    for index, candidate in enumerate(search_result.candidates):
        fit = candidate.result
        cls = ' class="selected"' if index == selected_index else ""
        r2 = fit.r2 if fit is not None else float("nan")
        rows.append(
            f"<tr{cls}><td>{index + 1}</td><td class=\"circuit\">{_esc(candidate.formula)}</td>"
            f"<td>{_num(candidate.bic, 8)}</td><td>{_num(candidate.delta_bic, 5)}</td>"
            f"<td>{_num(candidate.aicc, 8)}</td><td>{_num(r2, 6)}</td>"
            f"<td>{candidate.n_params}</td><td>{'是' if candidate.feasible else '否'}</td>"
            f"<td>{_esc(', '.join(candidate.flags) or '—')}</td>"
            f"<td>{_esc(candidate.origin)}</td></tr>"
        )
    return "\n".join(rows)


def _flags_section(flags) -> str:
    if not flags:
        return ('<p class="ok">自动诊断未发现上述 flags。仍请结合残差图、物理机理和实验重复性判断；'
                'BIC/AICc 不是物理正确性的证明。</p>')
    items = []
    for flag in flags:
        items.append(f"<li><code>{_esc(flag)}</code>：{_esc(FLAG_EXPLANATIONS.get(flag, '未登记诊断项'))}</li>")
    return '<ul class="flags">' + "".join(items) + "</ul>"


def _method_section(search_result: CircuitSearchResult, selected: CircuitCandidate) -> str:
    config = search_result.config
    result = selected.result
    details = ""
    if result is not None:
        details += (f"<li>优化成功标志：{_esc(result.success)}；状态 {_esc(result.status)}；"
                    f"信息：{_esc(result.message)}</li>"
                    f"<li>起点数：{result.n_starts}；函数评估次数：{result.nfev}</li>")
    hints = ", ".join(_num(value, 4) for value in search_result.tau_hints) or "无"
    return f"""
      <ul>
        <li>拟合引擎：复数加权非线性最小二乘（TRF，多起点；正值参数 log10 参数化并设物理边界）。</li>
        <li>加权：<code>{_esc(config.weighting)}</code>；损失：<code>{_esc(config.loss)}</code>
            （自动搜索只接受 linear loss；soft-L1 不用于 BIC/AICc）。</li>
        <li>搜索：15 个默认种子 + 邻域束搜索；max_rounds={config.max_rounds}，
            beam_width={config.beam_width}，max_evaluated={config.max_evaluated}，
            screen_starts={config.screen_starts}，refine_starts={config.refine_starts}，
            finalists={config.finalists}。</li>
        <li>本次搜索：筛选 {search_result.n_evaluated} 个不同拓扑、精修
            {search_result.n_refined} 个、完成 {search_result.rounds_completed} 轮；
            停止原因：<code>{_esc(search_result.stop_reason)}</code>；τ 提示：{_esc(hints)}。</li>
        <li>BIC/AICc：n_obs=2N（实部+虚部残差），S=同数据/同加权/线性损失的加权残差平方和，
            BIC = n·ln(S/n)+p·ln(n)，AICc = n·ln(S/n)+2p+2p(p+1)/(n−p−1)。
            当前数值是工作信息准则，不是严格测量统计推断。</li>
        {details}
      </ul>
    """


def build_fit_report_html(search_result: CircuitSearchResult, selected_index: int = 0, *,
                           source_name: str = "", generated_at: Optional[str] = None) -> str:
    """构建自包含 HTML 报告字符串；selected_index 为 search_result.candidates 下标。"""
    if not search_result.candidates:
        raise ValueError("没有候选电路，无法生成分析报告")
    if selected_index < 0 or selected_index >= len(search_result.candidates):
        raise IndexError(f"selected_index 超出范围: {selected_index}")
    candidate = search_result.candidates[selected_index]
    result = candidate.result
    if result is None:
        raise ValueError("所选候选没有拟合结果（fit failed）")
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source = source_name or "(未提供文件名)"
    params_rows = "".join(
        "<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in row) + "</tr>"
        for row in _parameter_rows(candidate)
    )
    derived_rows = ""
    if result.derived:
        derived_rows = "".join(
            f"<tr><td>{_esc(label)}</td><td>{_num(value)}</td><td>{_esc(unit)}</td></tr>"
            for label, value, unit in result.derived_rows()
        )
        derived_rows = (
            "<h3>派生量</h3><table><thead><tr><th>名称</th><th>数值</th><th>单位</th></tr></thead>"
            f"<tbody>{derived_rows}</tbody></table>"
        )
    selected_note = "（BIC 第一 / 搜索第一行）" if selected_index == 0 else "（不是搜索第一行）"
    nyquist = _plot_nyquist(result)
    bode = _plot_bode(result)
    residual = _plot_residuals(result)
    schematic = circuit_schematic_base64(candidate.circuit)
    flags_html = _flags_section(candidate.flags)
    feasible_note = "" if candidate.feasible else (
        '<p class="warn"><strong>该候选 feasible=False</strong>：优化器报告不收敛或无有限指标，'
        '不应作为最终拟合结论。</p>'
    )
    report = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EIS 等效电路自动拟合分析报告 — {_esc(source)}</title>
<style>
:root {{ color-scheme: light; }}
body {{ font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; margin: 0;
       color: #1f2937; background: #f3f4f6; line-height: 1.55; }}
main {{ max-width: 1120px; margin: 0 auto; background: white; padding: 28px 36px 50px; }}
h1 {{ color: #1e3a8a; margin: 0 0 4px; font-size: 27px; }}
h2 {{ color: #1e3a8a; border-bottom: 2px solid #dbeafe; padding-bottom: 5px; margin-top: 30px; }}
h3 {{ color: #374151; margin-bottom: 8px; }}
.sub {{ color: #6b7280; margin-top: 0; }}
.summary {{ background: #eff6ff; border-left: 5px solid #2563eb; padding: 12px 18px; margin: 18px 0; }}
.formula {{ font-size: 17px; font-weight: 600; color: #111827; word-break: break-word; }}
.warn {{ background: #fff7ed; border-left: 5px solid #f59e0b; padding: 10px 16px; }}
.ok {{ color: #166534; }}
.badge {{ display: inline-block; background: #fef3c7; border: 1px solid #f59e0b; color: #92400e;
          padding: 1px 8px; border-radius: 10px; margin: 2px 4px 2px 0; font-family: monospace; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0 20px; font-size: 13.5px; }}
th, td {{ border: 1px solid #d1d5db; padding: 6px 8px; text-align: left; vertical-align: top; }}
th {{ background: #eef2ff; }}
td.circuit {{ max-width: 330px; word-break: break-word; }}
tr.selected {{ background: #ecfdf5; font-weight: 600; }}
.metrics {{ display: grid; grid-template-columns: repeat(4, minmax(140px, 1fr)); gap: 8px 18px; }}
.metric {{ background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 6px; padding: 7px 10px; }}
.metric .k {{ color: #6b7280; font-size: 12px; }}
.metric .v {{ font-weight: 600; color: #111827; }}
figure {{ margin: 16px 0 22px; }}
figure img {{ max-width: 100%; height: auto; border: 1px solid #e5e7eb; }}
figcaption {{ color: #6b7280; font-size: 13px; margin-top: 3px; }}
code {{ background: #f3f4f6; padding: 1px 5px; border-radius: 4px; }}
.small {{ font-size: 12px; color: #6b7280; }}
@media print {{ body {{ background: white; }} main {{ padding: 0; max-width: none; }} }}
</style>
</head>
<body><main>
<h1>EIS 等效电路自动拟合分析报告</h1>
<p class="sub">源文件：{_esc(source)}　|　生成时间：{_esc(generated)}　|　软件：DRTexpress</p>

<div class="summary">
<p><strong>所选候选 #{selected_index + 1}{selected_note}</strong></p>
<p class="formula">{_esc(candidate.formula)}</p>
<p>BIC = {_num(candidate.bic, 8)}　|　ΔBIC = {_num(candidate.delta_bic, 5)}　|　
AICc = {_num(candidate.aicc, 8)}　|　R² = {_num(result.r2, 7)}　|　
自由参数 p = {candidate.n_params}　|　元件数 = {candidate.n_elements}</p>
<p>feasible = {_esc(candidate.feasible)}　|　refined = {_esc(candidate.refined)}　|　
origin = <code>{_esc(candidate.origin)}</code></p>
<p>自动诊断 flags：{_candidate_flags(candidate)}</p>
{feasible_note}
</div>

<h2>1. 数据与搜索概况</h2>
<ul>
<li>源文件：<code>{_esc(source)}</code></li>
<li>参与拟合的有效频点：{len(result.freq)}；频率范围：
{_num(np.min(result.freq))}–{_num(np.max(result.freq))} Hz</li>
<li>搜索：共 {len(search_result.candidates)} 个候选；最佳可行候选：
{_esc(search_result.best.formula) if search_result.best is not None else '无'}</li>
<li>实际使用的 τ 提示：{_num(len(search_result.tau_hints))} 个
（{_esc(', '.join(_num(v, 4) for v in search_result.tau_hints) or '无')}）</li>
</ul>

<h2>2. 所选电路与拟合结果</h2>
<p><strong>电路公式：</strong><span class="formula">{_esc(candidate.formula)}</span></p>
<p><strong>规范形式：</strong><code>{_esc(candidate.canonical)}</code></p>
<figure><img alt="Equivalent circuit" src="data:image/png;base64,{schematic}">
<figcaption>所选候选的等效电路原理图：R 为锯齿、C 为平行极板、Q 为标有 CPE 的方框、
L 为线圈、W/Ws/Wo 为标有相应符号的方框；元件上方是参数名 tag。</figcaption></figure>
<div class="metrics">
<div class="metric"><div class="k">R²</div><div class="v">{_num(result.r2, 7)}</div></div>
<div class="metric"><div class="k">RMSE</div><div class="v">{_num(result.rmse)} Ω</div></div>
<div class="metric"><div class="k">相对 RMSE</div><div class="v">{_num(result.rmse_rel * 100, 5)}%</div></div>
<div class="metric"><div class="k">chi2/dof</div><div class="v">{_num(result.reduced_chi2, 6)}</div></div>
<div class="metric"><div class="k">加权 chi2</div><div class="v">{_num(result.chi2, 6)}</div></div>
<div class="metric"><div class="k">dof = 2N−p</div><div class="v">{result.dof}</div></div>
<div class="metric"><div class="k">BIC</div><div class="v">{_num(candidate.bic, 8)}</div></div>
<div class="metric"><div class="k">AICc</div><div class="v">{_num(candidate.aicc, 8)}</div></div>
</div>
<h3>拟合参数</h3>
<table><thead><tr><th>Parameter</th><th>Value</th><th>Unit</th>
<th>Std. Error</th><th>Rel. Std. Error</th></tr></thead>
<tbody>{params_rows}</tbody></table>
{derived_rows}
<p class="small">标准误差来自 Jacobian 协方差（按自由度校正；log 参数用 delta 方法换算回实际单位）；
不可估计时为“—”，不伪造数值。</p>

<h2>3. 自动诊断与风险提示</h2>
{flags_html}
<p class="small">flags 是自动警告，不会自动淘汰候选；上面的“最佳/所选”只按 BIC 工作信息准则排序。</p>

<h2>4. 拟合图</h2>
<figure><img alt="Nyquist" src="data:image/png;base64,{nyquist}">
<figcaption>Nyquist：实测点与拟合线；等比例坐标（若数据范围不允许则保留默认比例）。</figcaption></figure>
<figure><img alt="Bode" src="data:image/png;base64,{bode}">
<figcaption>Bode：|Z| 与相位（度）随频率变化，实测点 + 拟合线。</figcaption></figure>
<figure><img alt="Residuals" src="data:image/png;base64,{residual}">
<figcaption>相对残差：残差 / |Z_exp| × 100%（实部、虚部，对频率）。</figcaption></figure>

<h2>5. 候选排名（同一数据、加权与线性损失下的工作 BIC）</h2>
<table><thead><tr><th>#</th><th>Circuit</th><th>BIC</th><th>ΔBIC</th>
<th>AICc</th><th>R²</th><th>p</th><th>Feasible</th><th>Flags</th><th>Origin</th></tr></thead>
<tbody>{_ranking_rows(search_result, selected_index)}</tbody></table>
<p class="small">ΔBIC = 候选 BIC − 最佳可行候选 BIC；AICc 需 n_obs−p−1&gt;0；不可用值显示“—”。</p>

<h2>6. 方法、搜索预算与可复现信息</h2>
{_method_section(search_result, candidate)}

<h2>7. 解释边界</h2>
<ul>
<li>本报告是自动拟合的辅助分析，不构成物理机理或统计显著性的证明。自动排名第一仍需结合
实验背景、参数可解释性、残差图与重复测量确认。</li>
<li>加权采用 <code>{_esc(search_result.config.weighting)}</code>，权重不是实测噪声方差；
BIC/AICc 只是同一工作加权下的相对排序。</li>
<li>若 flags 含 <code>residual_structure</code>：说明仍有系统残差，考虑比较其它候选、
增加元件/过程或检查数据质量；<code>high_correlation</code>/<code>near_boundary</code>
说明参数可辨识性不足，不能孤立解释单个参数。</li>
<li>导出 CSV 与原始数据可复现本报告；参数上下界、初值与拟合引擎见 core/circuit_fit.py 与
core/circuit_search.py 的实现和测试。</li>
</ul>
<p class="small">仅用于科研辅助分析；报告由 DRTexpress 自动生成。</p>
</main></body></html>
"""
    return report


def write_fit_report(search_result: CircuitSearchResult, selected_index: int, path, *,
                     source_name: str = "", generated_at: Optional[str] = None) -> str:
    """写出自包含 HTML 分析报告，返回路径。"""
    report = build_fit_report_html(
        search_result, selected_index, source_name=source_name,
        generated_at=generated_at,
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding="utf-8")
    return str(target)


def default_report_path(source_path) -> str:
    """默认报告路径：与源数据同目录的 <stem>_EIS_Analysis_Report.html。"""
    source = Path(str(source_path))
    return str(source.with_name(f"{source.stem}_EIS_Analysis_Report.html"))
