# core/reporting.py
"""批处理结果的行构造与汇总表落盘（GUI 与命令行共用，避免两处漂移）。

调用方必须知道的事实：

* `parse_stage_key(filename)` 把文件名解析成 `(阶段, 序号)`：
  阶段 0=充电(p) / 1=放电(n) / 2=其他；无法解析时序号为 `None`。
* `summary_row(result, filename, sequence, ..., source_path, curve_file)` 产出一行汇总数据，列名固定；
  GUI 的批量模块与 `drtcli` 都用它，因此两边的汇总表逐列一致。
  `Source_Path`（输入全路径）是续跑/去重的唯一键，`Curve_File` 记录实际写出的曲线文件名。
* `write_summary_workbook(rows, skipped, path)` 写 `DRT_Summary`（首页）+ 可选 `Skipped` 页；
  **`DRT_Summary` 必须始终是第一页**，原位模块按首页读取。
* `write_curve_csv(result, path, area_cm2)` 是曲线 CSV 的唯一写出入口（GUI/CLI 共用）。
"""

from __future__ import annotations

import os
import pathlib
import re

import numpy as np
import pandas as pd

from core.capacitance import capacitance_summary
from core.dct import dct_inversion

_STAGE_PATTERN = re.compile(r'eis[\-_]?([pn])?[\-_]?(\d+)', re.IGNORECASE)
_ANY_NUMBER = re.compile(r'(\d+)')

STAGE_LABELS = {0: "Charge (p)", 1: "Discharge (n)", 2: "Unknown"}


def parse_stage_key(filename) -> tuple:
    """(阶段, 序号)：0=充电 / 1=放电 / 2=其他；解析不到序号时为 None。"""
    name = os.path.basename(str(filename or "")).strip()

    match = _STAGE_PATTERN.search(name)
    if match:
        direction = (match.group(1) or "").lower()
        stage = 0 if direction == "p" else (1 if direction == "n" else 2)
        return stage, int(match.group(2))

    match = _ANY_NUMBER.search(name)
    if match:
        return 2, int(match.group(1))
    return 2, None


def summary_row(result, filename, sequence: int, area_cm2: float = 0.0, stability=None,
                source_path=None, curve_file=None) -> dict:
    """把一次反演结果整理成汇总表的一行（列名与顺序即契约）。

    `area_cm2 > 0` 时额外给出按面积归一化的列（`*_Ohm_cm2`）：**拟合本身始终在实测单位下进行**，
    归一化只是报告层的换算，避免改变任何数值结果，也避免与下游列名（原位模块读 `R_inf_Ohm` 等）冲突。
    """
    stage, stage_index = parse_stage_key(filename)
    row = {
        "Sequence": int(sequence),
        "Stage": STAGE_LABELS.get(stage, "Unknown"),
        "Stage_Index": stage_index,
        "Filename": os.path.basename(str(filename)),
        # 续跑/去重的唯一键：同名不同目录的输入必须靠全路径区分；Curve_File 记录实际写出的曲线名
        "Source_Path": str(source_path) if source_path else "",
        "Curve_File": str(curve_file) if curve_file else "",
        "R_inf_Ohm": result.R_inf,
        "L0_uH": result.L_0 * 1e6,
        "C0_F": result.C_0,
        "R_diff_phys_Ohm": result.R_diff,
        "Lambda": result.lam,
        "Points_Used": result.n_points_used,
        "Points_Dropped": result.n_points_dropped,
        "Residual_RMS_Ohm": result.diagnostics.get("residual_rms"),
        "R2": result.diagnostics.get("r2"),
    }
    if "n_downweighted" in result.diagnostics:
        # 稳健加权模式：记录有多少个频点被判为坏点（便于批量筛"哪些谱有坏点"）
        row["Downweighted_Points"] = int(result.diagnostics["n_downweighted"])
    if result.peaks:
        row.update(result.peaks)

    # 电容：真正的 DCT 在导纳域反演（core.dct）；C_LF 来自复电容谱，作为独立交叉检验。
    # DCT 用较稀的 τ 网格（density=10）以控制批量成本。
    try:
        dct = dct_inversion(result.freq, result.z_exp, density=10)
        row["C_DCT_Total_F"] = dct.C_total
        row["C_DCT_Inf_F"] = dct.C_inf
        row["Y_inf_S"] = dct.Y_inf
        row["C_DCT_R2"] = dct.r2
        # 稳定性只放在界面里（批量里每条谱要多解 2 次，成本×3）
        for order, peak in enumerate(dct.peak_capacitances(), start=1):
            row[f"C_DCT_Peak_{order}_F"] = peak["capacitance"]
            row[f"Tau_C_DCT_Peak_{order}_s"] = peak["tau"]
    except Exception as exc:
        row["C_DCT_Note"] = f"未计算（{type(exc).__name__}: {exc}）"

    capacitance = capacitance_summary(result)
    if capacitance:
        row.update(capacitance)
        if area_cm2 and area_cm2 > 0:
            # 比电容（F/cm²）；质量比电容由原位模块按活性物质质量计算
            for key in list(capacitance):
                if key.startswith("C_") and key.endswith("_F"):
                    row[f"{key}_per_cm2"] = capacitance[key] / area_cm2

    row["Area_cm2"] = float(area_cm2 or 0.0)
    if area_cm2 and area_cm2 > 0:
        row["R_inf_Ohm_cm2"] = row["R_inf_Ohm"] * area_cm2
        row["R_diff_phys_Ohm_cm2"] = row["R_diff_phys_Ohm"] * area_cm2
        for key in list(row):
            if key.startswith("R_Peak_") and not key.endswith("_Err"):
                row[f"{key}_Ohm_cm2"] = row[key] * area_cm2
        peak_keys = [k for k in row if k.startswith("R_Peak_") and not k.endswith("_Err")
                     and not k.endswith("_cm2")]
        row["R_Total_Pol_Ohm_cm2"] = sum(row[key] for key in peak_keys) * area_cm2

    if stability is not None:
        # 峰稳健性评估结果（core.robustness）：批量筛选"哪些谱的峰不可信"
        row["Robust_Peaks"] = len(stability.robust_peaks())
        row["Fragile_Peaks"] = len(stability.fragile_peaks())
        survivals = [peak.survival for peak in stability.peaks]
        row["Min_Peak_Survival"] = float(min(survivals)) if survivals else float("nan")
        row["Peak_Stability_Note"] = "; ".join(
            f"tau={peak.tau:.2e}:"
            + ("robust" if peak.robust else "|".join(peak.reasons))
            for peak in stability.peaks
        )
    row["Quality_Flags"] = "; ".join(quality_flags(row))
    return row


def output_stems(paths) -> dict:
    """每个输入路径对应的输出文件名主干。

    同名不同目录的输入（例如 A/EIS-p-1.csv 与 B/EIS-p-1.csv）若不加区分，
    会写到同一个输出 CSV 里互相覆盖。这里在检测到重复 basename 时给主干加输入序号
    （1-based，按传入顺序），输入列表不变则名字稳定，便于续跑。
    """
    paths = [str(path) for path in (paths or [])]
    counts = {}
    for path in paths:
        base = os.path.splitext(os.path.basename(path))[0]
        counts[base.lower()] = counts.get(base.lower(), 0) + 1
    stems = {}
    for position, path in enumerate(paths, start=1):
        base = os.path.splitext(os.path.basename(path))[0]
        if counts[base.lower()] > 1:
            base = f"{base}_{position}"
        stems[os.path.abspath(path)] = base
    return stems


def curve_frame(result, area_cm2: float = 0.0) -> pd.DataFrame:
    """DRT 曲线 CSV 的统一列定义（GUI 批量与 drtcli 共用，避免两边列不一致）。"""
    frame = {
        "Freq_Hz": 1.0 / (2.0 * np.pi * result.tau),
        "Tau_s": result.tau,
        "Log_Tau": np.log10(result.tau),
        "Gamma_Ohm": result.gamma,
    }
    if area_cm2 and area_cm2 > 0:
        frame["Gamma_Ohm_cm2"] = result.gamma * area_cm2
    return pd.DataFrame(frame)


def write_curve_csv(result, path, area_cm2: float = 0.0) -> str:
    """写出单条谱的 DRT 曲线 CSV；返回路径。"""
    curve_frame(result, area_cm2).to_csv(path, index=False, float_format="%.8e")
    return str(path)


def quality_flags(row: dict, r2_warn: float = 0.99, rms_fraction_warn: float = 0.05) -> list:
    """给一行汇总数据打质量标记（空列表 = 无异常）。

    判据刻意保守且都可解释：
    * `R2` 低于阈值 → 拟合优度不足；
    * 残差 RMS 超过总阻抗的 `rms_fraction_warn` → 残差量级不合常理；
    * 频段裁剪丢点 → 提示（不算错误，但要让人看见）。
    """
    flags = []
    r2 = row.get("R2")
    rms = row.get("Residual_RMS_Ohm")
    # 求和只统计**实测单位**的峰阻抗：必须排除 _cm2 归一化列，否则同一份数据在
    # 有/无面积归一化时会得到不同的质量标记（这是实测踩到的）。
    total = (row.get("R_inf_Ohm") or 0.0) + sum(
        row[key] for key in row
        if key.startswith("R_Peak_") and not key.endswith("_Err") and "_cm2" not in key
    )
    if r2 is not None and r2 == r2 and r2 < r2_warn:
        flags.append(f"拟合优度低(R2={r2:.4f})")
    if rms is not None and rms == rms and total > 0 and rms > rms_fraction_warn * total:
        flags.append(f"残差偏大(RMS={rms:.3g}Ω)")
    if row.get("Points_Dropped"):
        flags.append(f"裁剪丢点({row['Points_Dropped']})")
    downweighted = row.get("Downweighted_Points")
    if downweighted:
        flags.append(f"降权频点({downweighted})")
    fragile = row.get("Fragile_Peaks")
    if fragile:
        flags.append(f"存在非稳健峰({fragile})")
    return flags


def skipped_record(entry) -> tuple:
    """把一条跳过记录统一成 `(Filename, Reason, Source_Path)`。

    内部新格式是 3 元组（带输入全路径）；旧的 2 元组 `(Filename, Reason)` 仍被接受，
    此时 `Source_Path` 为空串（写出的表与以前一致，可继续兼容读取）。
    """
    if len(entry) >= 3:
        name, reason, source = entry[0], entry[1], entry[2]
    else:
        name, reason, source = entry[0], entry[1], ""
    return str(name), str(reason), str(source or "")


def write_summary_workbook(rows, skipped, path) -> str:
    """写汇总表；`DRT_Summary` 永远是第一页（原位模块按首页读取）。"""
    rows = list(rows or [])
    skipped = list(skipped or [])
    if not rows and not skipped:
        return ""
    with pd.ExcelWriter(str(path)) as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="DRT_Summary", index=False)
        if skipped:
            records = []
            for entry in skipped:
                name, reason, source = skipped_record(entry)
                records.append({"Filename": name, "Reason": reason,
                                "Source_Path": source})
            pd.DataFrame(records, columns=["Filename", "Reason", "Source_Path"]).to_excel(
                writer, sheet_name="Skipped", index=False)
    return str(path)


# ------------------------------------------------------------ 会话与可复现性
def git_revision(start=None) -> str:
    """尽力读取当前 git 提交号（纯文件读取，不调用子进程）。"""
    root = pathlib.Path(start or __file__).resolve()
    for parent in [root] + list(root.parents):
        head = parent / ".git" / "HEAD"
        if not head.is_file():
            continue
        try:
            text = head.read_text(encoding="utf-8").strip()
        except OSError:
            return "unknown"
        if text.startswith("ref:"):
            ref = parent / ".git" / text.split(" ", 1)[1].strip()
            try:
                return ref.read_text(encoding="utf-8").strip()[:12]
            except OSError:
                return "unknown"
        return text[:12]
    return "unknown"


def environment_lines() -> list:
    """运行环境快照：解释器与关键依赖版本（复现结果时需要）。"""
    import platform
    import sys

    import numpy
    import scipy

    lines = [
        f"python: {sys.version.split()[0]} ({platform.platform()})",
        f"numpy: {numpy.__version__}",
        f"scipy: {scipy.__version__}",
        f"pandas: {pd.__version__}",
    ]
    try:
        import sklearn
        lines.append(f"scikit-learn: {sklearn.__version__}")
    except ImportError:
        pass          # 可选依赖，没装就不记录
    try:
        import qpsolvers
        lines.append(f"qpsolvers: {qpsolvers.__version__} (solvers: {qpsolvers.available_solvers})")
    except ImportError:
        pass          # 可选依赖，没装就不记录
    return lines


def session_info_text(config, outputs=None) -> str:
    """本次运行的完整溯源信息：时间、版本、git 提交、环境、配置与产物清单。"""
    from datetime import datetime, timezone

    lines = [
        "# DRTexpress session record",
        f"# generated (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"# git revision  : {git_revision()}",
        "#",
        "# environment",
    ]
    lines += [f"#   {line}" for line in environment_lines()]
    lines += ["#", "# configuration (same content as Session_Parameters.txt)"]
    lines += [f"#   {line}" for line in config.to_text().splitlines()]
    if outputs:
        lines += ["#", "# outputs"]
        lines += [f"#   {os.path.basename(str(path))}" for path in outputs]
    lines.append("")
    return "\n".join(lines)


def write_session_files(out_dir, config, outputs=None) -> list:
    """把会话记录与**这次真正生效的配置**写进输出目录。

    批量结果过一段时间就没人记得当初用的什么参数了；写两份文件（人类可读记录 + 可直接
    被 `DRTConfig.from_file` 读回的模板）是成本最低的复现手段。
    """
    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    info_path = os.path.join(out_dir, "Session_Info.txt")
    params_path = os.path.join(out_dir, "Session_Parameters.txt")
    with open(info_path, "w", encoding="utf-8") as handle:
        handle.write(session_info_text(config, outputs))
    config.to_file(params_path)
    return [info_path, params_path]
