"""B 组第五项：Session 升级为项目。

现状：输出目录里只有 `Session_Info.txt`（给人看）与 `Session_Parameters.txt`（能读回的配置）。
升级后多一份**机器可读的项目清单**，于是这个目录可以被"验证 / 重跑 / 对比"：

* `verify_project`：参数是否与当前一致、产物是否齐全、清单版本是否兼容、git 是否变了（仅警告）；
* `plan_rerun`：拿回当初的配置与输入文件 —— 重跑就是一条命令；
* `compare_projects`：两个项目逐谱逐列对比，用来回答"我改了参数，结果到底变了没有"。

关键判据：**用同一清单重跑，结果必须与原始项目逐值一致**（用 compare 自己验证自己）。
"""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from core.config import DRTConfig
from core.project import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    compare_projects,
    load_manifest,
    plan_rerun,
    verify_project,
    write_manifest,
)


def _write_spectrum(path, r_ct=150.0, n=18):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / r_ct + 1j * w * 1e-4)
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    return str(path)


def _run_batch(files, out_dir, config):
    from modules.drt_batch import BatchDRTWorker

    worker = BatchDRTWorker(files, str(out_dir), "", config)
    payloads = []
    worker.work_done.connect(lambda count, path, skipped: payloads.append((count, path, skipped)))
    worker.run()
    return payloads[0]


# ------------------------------------------------------------------ 清单读写
@pytest.mark.slow
def test_manifest_round_trip(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1, 2)]
    out_dir = tmp_workdir / "out"
    config = DRTConfig(density=25)
    count, summary_path, skipped = _run_batch(files, out_dir, config)

    manifest = load_manifest(out_dir)

    assert manifest.config == config, (manifest.config, config)
    assert sorted(manifest.input_basename) == ["EIS-p-1.csv", "EIS-p-2.csv"]
    assert manifest.counts["ok"] == 2
    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.git_revision
    assert manifest.environment
    assert (out_dir / MANIFEST_FILENAME).exists()


def test_manifest_records_absolute_input_paths_for_rerun(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig())

    manifest = load_manifest(out_dir)
    assert manifest.input_paths and all(str(path) for path in manifest.input_paths)
    assert manifest.input_paths[0].endswith("EIS-p-1.csv")


def test_missing_manifest_is_reported_not_crashed(tmp_workdir):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_workdir)


def test_corrupt_manifest_is_reported(tmp_workdir):
    (tmp_workdir / MANIFEST_FILENAME).write_text("{ not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(tmp_workdir)


# ------------------------------------------------------------------ 验证
def test_verify_passes_for_a_fresh_project(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    out_dir = tmp_workdir / "out"
    config = DRTConfig()
    _run_batch(files, out_dir, config)

    report = verify_project(out_dir, config=config)

    assert report.ok is True, report.errors
    assert report.errors == []


def test_verify_detects_a_config_mismatch(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig(density=20))

    report = verify_project(out_dir, config=DRTConfig(density=40))

    assert report.ok is False
    assert any("参数" in message for message in report.errors), report.errors


def test_verify_detects_missing_outputs(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig())
    (out_dir / "EIS-p-1_DRT.csv").unlink()

    report = verify_project(out_dir)

    assert report.ok is False
    assert any("产物" in message or "缺失" in message for message in report.errors), report.errors


def test_verify_warns_when_the_git_revision_changed(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig())

    raw = json.loads((out_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    raw["git_revision"] = "deadbeef"
    (out_dir / MANIFEST_FILENAME).write_text(json.dumps(raw), encoding="utf-8")

    report = verify_project(out_dir)

    assert report.ok is True, "git 不同不该判失败"
    assert any("git" in message.lower() or "提交" in message for message in report.warnings), report.warnings


def test_verify_rejects_an_incompatible_manifest_version(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig())

    raw = json.loads((out_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    raw["schema_version"] = MANIFEST_SCHEMA_VERSION + 99
    (out_dir / MANIFEST_FILENAME).write_text(json.dumps(raw), encoding="utf-8")

    report = verify_project(out_dir)

    assert report.ok is False
    assert any("版本" in message for message in report.errors), report.errors


# ------------------------------------------------------------------ 重跑
@pytest.mark.slow
def test_plan_rerun_returns_the_recorded_config_and_inputs(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1, 2)]
    out_dir = tmp_workdir / "out"
    config = DRTConfig(density=33, use_L0=True)
    _run_batch(files, out_dir, config)

    plan = plan_rerun(out_dir)

    assert plan.config == config
    assert [path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for path in plan.inputs] == \
        ["EIS-p-1.csv", "EIS-p-2.csv"]
    assert plan.missing_inputs == []


def test_plan_rerun_reports_missing_input_files(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig())
    shutil.move(files[0], str(tmp_workdir / "moved.csv"))

    plan = plan_rerun(out_dir)

    assert plan.missing_inputs == ["EIS-p-1.csv"]


# ------------------------------------------------------------------ 对比
@pytest.mark.slow
def test_compare_reports_identical_projects(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1, 2)]
    config = DRTConfig()
    first = tmp_workdir / "a"
    second = tmp_workdir / "b"
    _run_batch(files, first, config)
    _run_batch(files, second, config)

    report = compare_projects(first, second)

    assert report.identical is True, report.summary()
    assert sorted(report.common_files) == ["EIS-p-1.csv", "EIS-p-2.csv"]
    assert report.only_in_first == [] and report.only_in_second == []


@pytest.mark.slow
def test_compare_detects_a_parameter_change(tmp_workdir):
    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    first = tmp_workdir / "a"
    second = tmp_workdir / "b"
    _run_batch(files, first, DRTConfig(density=20, use_L0=False))
    _run_batch(files, second, DRTConfig(density=60, use_L0=True))

    report = compare_projects(first, second)

    assert report.identical is False
    assert report.summary()
    assert any(abs(delta) > 0 for delta in report.max_relative_difference.values()), \
        report.max_relative_difference


@pytest.mark.slow
def test_compare_handles_different_file_sets(tmp_workdir):
    one = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    two = one + [_write_spectrum(tmp_workdir / "EIS-p-2.csv")]
    first = tmp_workdir / "a"
    second = tmp_workdir / "b"
    _run_batch(one, first, DRTConfig())
    _run_batch(two, second, DRTConfig())

    report = compare_projects(first, second)

    assert report.common_files == ["EIS-p-1.csv"]
    assert report.only_in_second == ["EIS-p-2.csv"]
    assert report.identical is False


# ------------------------------------------------------------------ CLI 接线
@pytest.mark.slow
def test_cli_project_verify_and_compare(tmp_workdir, capsys):
    import drtcli

    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1, 2)]
    template = tmp_workdir / "Template.txt"
    DRTConfig().to_file(template)
    out_dir = tmp_workdir / "out"
    assert drtcli.main(["invert", "--config", str(template), "--input", *files,
                        "--output", str(out_dir), "--quiet"]) == drtcli.EXIT_OK
    capsys.readouterr()

    assert drtcli.main(["project", "verify", str(out_dir)]) == drtcli.EXIT_OK
    assert "通过" in capsys.readouterr().out

    assert drtcli.main(["project", "compare", str(out_dir), str(out_dir)]) == drtcli.EXIT_OK
    assert "一致" in capsys.readouterr().out


def test_cli_project_verify_fails_on_a_changed_config(tmp_workdir, capsys):
    import drtcli

    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    template = tmp_workdir / "Template.txt"
    DRTConfig(density=20).to_file(template)
    out_dir = tmp_workdir / "out"
    assert drtcli.main(["invert", "--config", str(template), "--input", *files,
                        "--output", str(out_dir), "--quiet"]) == drtcli.EXIT_OK

    other = tmp_workdir / "Other.txt"
    DRTConfig(density=45).to_file(other)
    capsys.readouterr()

    code = drtcli.main(["project", "verify", str(out_dir), "--config", str(other)])

    assert code == drtcli.EXIT_PARTIAL
    # 注意：readouterr() 会清空缓冲 —— 只能读一次
    captured = capsys.readouterr()
    assert "参数" in captured.out or "参数" in captured.err, captured


@pytest.mark.slow
def test_cli_project_rerun_reproduces_the_results(tmp_workdir, capsys):
    import drtcli

    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv") for i in (1, 2)]
    template = tmp_workdir / "Template.txt"
    DRTConfig(density=30).to_file(template)
    first = tmp_workdir / "first"
    assert drtcli.main(["invert", "--config", str(template), "--input", *files,
                        "--output", str(first), "--quiet"]) == drtcli.EXIT_OK
    capsys.readouterr()

    second = tmp_workdir / "second"
    code = drtcli.main(["project", "rerun", str(first), "--output", str(second), "--quiet"])

    assert code == drtcli.EXIT_OK, capsys.readouterr().out
    report = compare_projects(first, second)
    assert report.identical is True, report.summary()


# ------------------------------------------------------------------ GUI 接线
def test_batch_panel_can_verify_the_output_project(qapp, tmp_workdir):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    assert hasattr(module, "btn_verify_project")

    files = [_write_spectrum(tmp_workdir / "EIS-p-1.csv")]
    out_dir = tmp_workdir / "out"
    _run_batch(files, out_dir, DRTConfig())
    module.edit_drt_dir.setText(str(out_dir))
    logs = []
    module.log_ready.connect(logs.append)

    module._verify_project()

    assert any("项目" in message for message in logs), logs
