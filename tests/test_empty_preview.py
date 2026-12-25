"""批量模块无数据时的右侧画布：只显示干净占位，不出现假标题/坐标轴/刻度。"""


def test_batch_preview_starts_as_clean_placeholder_without_axes(qapp, tmp_workdir):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    module.edit_pre_dir.setText(str(tmp_workdir / "empty_eis"))
    module.edit_drt_dir.setText(str(tmp_workdir / "empty_drt"))

    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    module._render_current_view()

    assert module.ax.axison is False, "空 EIS 预览不应显示坐标轴/刻度"
    assert module.ax.get_title() == ""
    assert module.ax.get_xlabel() == "" and module.ax.get_ylabel() == ""
    assert not module.ax.lines and not module.ax.collections
    assert module._colorbar is None
    texts = [item.get_text() for item in module.ax.texts]
    assert any("No EIS data to preview" in text for text in texts), texts

    # 截图中的初始状态：Display View = DRT Results Overlay，但还没有任何 DRT 结果
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    module._render_current_view()

    assert module.ax.axison is False, "空 DRT 预览不应出现 DRT Result Preview 假刻度"
    assert module.ax.get_title() == ""
    assert module.ax.get_xlabel() == "" and module.ax.get_ylabel() == ""
    assert not module.ax.lines and not module.ax.collections
    assert module._colorbar is None
    texts = [item.get_text() for item in module.ax.texts]
    assert any("No DRT results to preview" in text for text in texts), texts


def test_drt_preview_with_no_usable_columns_is_a_clean_placeholder(qapp, tmp_workdir):
    from modules.drt_batch import ModDrtBatch

    work = tmp_workdir / "bad_drt"
    work.mkdir()
    (work / "EIS-p-1_drt.csv").write_text("Foo,Bar\n1,2\n", encoding="utf-8")
    module = ModDrtBatch()
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    module.dd_drt_x.setCurrentText("Tau_s")
    module.dd_drt_y.setCurrentText("Gamma_Ohm")

    module._render_current_view()

    assert module.ax.axison is False
    assert module.ax.get_title() == ""
    texts = [item.get_text() for item in module.ax.texts]
    assert any("No usable DRT curves" in text for text in texts), texts
