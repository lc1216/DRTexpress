"""B 组第三项：断点续跑。

正确性判据只有一条，但它必须成立：**续跑出来的最终结果，与一次跑完完全一致**
（同样的行、同样的数值、逐位相同的 gamma）。另外：

* 进度记录复用已有的汇总表（`DRT_Summary` 已完成 + `Skipped` 已跳过），不引入额外状态文件；
* **配置变了必须拒绝续跑**（对比 Session_Parameters.txt 快照）—— 否则会把不同参数的结果
  混进同一张汇总表，这比慢一点危险得多；
* 被取消的批次留下的部分汇总表，正好是续跑的输入（两片功能配套）。
"""

import os

import numpy as np
import pandas as pd
import pytest

from core.config import DRTConfig
from core.resume import load_progress, merge_rows


def _write_spectrum(path, r_ct=150.0, n=18):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / r_ct + 1j * w * 1e-4)
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    return str(path)


def _run_batch(files, out_dir, config, **kwargs):
    from modules.drt_batch import BatchDRTWorker

    worker = BatchDRTWorker(files, str(out_dir), "", config, **kwargs)
    payloads = []
    worker.work_done.connect(lambda count, path, skipped: payloads.append((count, path, skipped)))
    worker.run()
    return worker, payloads[0]


# --------------------------------------------------------------- load_progress
def test_no_progress_record_means_full_run(tmp_workdir):
    state = load_progress(tmp_workdir, DRTConfig())
    assert state.usable is False
    assert state.done_files == {}
    assert state.reason


@pytest.mark.slow
def test_progress_is_read_back_from_the_summary(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv", r_ct=100.0 + 30 * i) for i in (1, 2)]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig())

    state = load_progress(out_dir, DRTConfig())

    assert state.usable is True, state.reason
    # 完成键是输入文件的全路径（同名不同目录不能互相冒充已完成）
    assert sorted(os.path.basename(key) for key in state.done_files) == [
        "EIS-p-1.csv", "EIS-p-2.csv"]
    row = next(value for key, value in state.done_files.items()
               if os.path.basename(key) == "EIS-p-1.csv")
    assert row["R_inf_Ohm"] > 0


def test_progress_is_refused_when_the_config_changed(tmp_workdir):
    """配置变了还续跑，会把不同参数的结果混进同一张表 —— 必须拒绝。"""
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1,)]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig(density=20))

    state = load_progress(out_dir, DRTConfig(density=40))

    assert state.usable is False
    assert "配置" in state.reason, state.reason


def test_progress_drops_rows_whose_spectrum_file_is_missing(tmp_workdir):
    """汇总表里有行、但对应的曲线文件不存在 → 该文件视为未完成，需要重算。"""
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1, 2)]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig())
    (out_dir / "EIS-p-2_DRT.csv").unlink()

    state = load_progress(out_dir, DRTConfig(),
                          csv_resolver=lambda name: out_dir / f"{name.rsplit('.', 1)[0]}_DRT.csv")

    assert state.usable is True
    assert sorted(os.path.basename(key) for key in state.done_files) == ["EIS-p-1.csv"]


def test_merge_rows_keeps_the_union_sorted_by_sequence():
    resumed = [{"Filename": "b.csv", "Sequence": 2, "R_inf_Ohm": 1.0},
               {"Filename": "a.csv", "Sequence": 1, "R_inf_Ohm": 2.0}]
    fresh = [{"Filename": "c.csv", "Sequence": 3, "R_inf_Ohm": 3.0},
             {"Filename": "a.csv", "Sequence": 1, "R_inf_Ohm": 9.0}]

    merged = merge_rows(resumed, fresh)

    assert [row["Filename"] for row in merged] == ["a.csv", "b.csv", "c.csv"]
    assert [row["Sequence"] for row in merged] == [1, 2, 3]
    assert merged[0]["R_inf_Ohm"] == 9.0, "本次结果应覆盖旧行"


# ------------------------------------------------------------------ 续跑行为
@pytest.mark.slow
def test_resume_skips_finished_files_and_keeps_the_full_summary(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv", r_ct=100.0 + 30 * i) for i in (1, 2, 3)]
    out_dir = tmp_workdir / "out"

    # 第一次只做前两个（模拟中断）
    full_dir = tmp_workdir / "full"
    full_worker, _ = _run_batch(files, full_dir, DRTConfig())
    first_worker, _ = _run_batch(files[:2], out_dir, DRTConfig())

    # 续跑：只剩第三个要做
    worker, (count, summary_path, skipped) = _run_batch(files, out_dir, DRTConfig(), resume=True)

    assert count == 1, f"续跑应只处理 1 个文件，实际 {count}"
    assert len(worker.results) == 1
    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    assert list(summary["Filename"]) == ["EIS-p-1.csv", "EIS-p-2.csv", "EIS-p-3.csv"]
    assert list(summary["Sequence"]) == [1, 2, 3]

    # 续跑出来的结果必须与"一次跑完"逐值一致
    reference = pd.read_excel(full_dir / "Batch_DRT_Summary_Report.xlsx")
    for column in reference.columns:
        for one, other in zip(reference[column], summary[column]):
            if isinstance(one, float) or isinstance(other, float):
                assert (pd.isna(one) and pd.isna(other)) or one == other, column
            else:
                assert one == other, column


def test_resume_carries_the_previous_skipped_list(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    bad = tmp_workdir / "EIS-p-2.csv"
    bad.write_text("garbage\n", encoding="utf-8")
    out_dir = tmp_workdir / "out"

    _run_batch(files + [str(bad)], out_dir, DRTConfig())
    new_file = _write_spectrum(tmp_workdir / "EIS-p-3.csv")
    _run_batch(files + [str(bad), new_file], out_dir, DRTConfig(), resume=True)

    sheets = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx", sheet_name=None)
    assert sorted(sheets["Skipped"]["Filename"]) == ["EIS-p-2.csv"], sheets["Skipped"].to_dict()
    assert "garbage" in " ".join(sheets["Skipped"]["Reason"]) or "解析失败" in " ".join(
        sheets["Skipped"]["Reason"])


@pytest.mark.slow
def test_resume_with_a_changed_config_refuses_and_reruns_everything(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1, 2)]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig(density=20))

    logs = []
    worker, (count, _, _) = _run_batch(files, out_dir, DRTConfig(density=40), resume=True)
    worker.error.connect(logs.append)

    assert count == 2, "配置不同时必须整批重跑"
    assert pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx").shape[0] == 2


@pytest.mark.slow
def test_resume_after_a_cancelled_run_finishes_the_batch(tmp_workdir):
    """与取消配套：取消后留下的部分汇总表就是续跑的输入。"""
    import modules.drt_batch as batch_module
    import modules.batch_worker as batch_worker_module

    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv", r_ct=100.0 + 30 * i) for i in (1, 2, 3)]
    out_dir = tmp_workdir / "out"
    full_dir = tmp_workdir / "full"
    full = _run_batch(files, full_dir, DRTConfig())[0]

    worker = batch_module.BatchDRTWorker(files, str(out_dir), "", DRTConfig(), workers=1)
    original = batch_worker_module.invert_file

    def cancel_after_first(job):
        worker.cancel()
        return original(job)

    batch_worker_module.invert_file = cancel_after_first
    try:
        worker.run()
    finally:
        batch_worker_module.invert_file = original
    assert pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx").shape[0] == 1

    resumed, (count, _, _) = _run_batch(files, out_dir, DRTConfig(), resume=True)

    assert count == 2, f"续跑应补齐剩下 2 个，实际 {count}"
    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    assert list(summary["Filename"]) == ["EIS-p-1.csv", "EIS-p-2.csv", "EIS-p-3.csv"]
    reference = pd.read_excel(full_dir / "Batch_DRT_Summary_Report.xlsx")
    assert list(summary["R_inf_Ohm"]) == list(reference["R_inf_Ohm"])


# ------------------------------------------------------------------- CLI 接线
def test_cli_resume_flag_exists_and_skips_finished_files(tmp_workdir, capsys):
    import drtcli

    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1, 2)]
    template = tmp_workdir / "Template.txt"
    DRTConfig().to_file(template)
    out_dir = tmp_workdir / "out"

    base = ["invert", "--config", str(template), "--output", str(out_dir), "--quiet"]
    assert drtcli.main(base + ["--input", files[0]]) == drtcli.EXIT_OK

    code = drtcli.main(base + ["--input", *files, "--resume"])
    capsys.readouterr()

    assert code == drtcli.EXIT_OK
    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    assert list(summary["Filename"]) == ["EIS-p-1.csv", "EIS-p-2.csv"]

    with pytest.raises(SystemExit):
        drtcli.main(["invert", "--help"])
    assert "--resume" in capsys.readouterr().out


# ------------------------------------------------------------------ GUI 入口
def test_batch_panel_has_a_resume_checkbox(qapp):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    assert hasattr(module, "cb_resume")
    assert module.cb_resume.isChecked() is False, "续跑必须显式勾选（默认整批）"
    assert "断点续跑" in module.cb_resume.toolTip()


def test_panel_passes_resume_and_jobs_to_the_worker(qapp, tmp_workdir, monkeypatch):
    """钉住接线：勾上 Resume 后，构造 worker 时必须把 resume=True 传下去。"""
    import modules.drt_batch as batch_module
    from modules.drt_batch import ModDrtBatch

    _write_spectrum(tmp_workdir / "EIS-p-1.csv")
    captured = {}

    class FakeSignal:
        def connect(self, *args, **kwargs):
            return None

    class FakeWorker:
        def __init__(self, files, out_dir, prefix, config, workers=1, resume=False,
                     view_settings=None):
            captured.update(files=files, out_dir=out_dir, workers=workers, resume=resume,
                            view_settings=view_settings)

        def __getattr__(self, name):        # 信号对象：只需要有 connect()
            return FakeSignal()

        def start(self):
            captured["started"] = True

    monkeypatch.setattr(batch_module, "BatchDRTWorker", FakeWorker)
    module = ModDrtBatch()
    module.edit_pre_dir.setText(str(tmp_workdir))
    module.edit_drt_dir.setText(str(tmp_workdir / "out"))
    module.cb_resume.setChecked(True)
    module.spin_jobs.setValue(2)

    module._handle_batch_drt()

    assert captured.get("started") is True, "未启动 worker"
    assert captured["resume"] is True, "Resume 勾选框未传到 worker"
    assert captured["workers"] == 2, captured["workers"]
    assert isinstance(captured["view_settings"], dict), "视图设置应随 worker 写入项目清单"
