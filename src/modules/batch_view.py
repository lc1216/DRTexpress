# modules/batch_view.py
"""批量模块的视图渲染与样式适配（BatchViewMixin）。

从 `modules/drt_batch` 拆出：那份文件原本同时承担"整页 UI 构建 + 渲染分支 +
颜色条几何 + 批处理线程 + 项目校验"。本模块只保留**渲染与样式状态读取**：
所有方法都只依赖 `self` 上的控件与图元，因此可以作为 mixin 复用，也便于单独测试。

`ModDrtBatch` 通过继承 `BatchViewMixin` 获得这些方法，调用路径不变。
"""

import os
import traceback

import numpy as np
import pandas as pd

from core.io import read_eis
from modules.batch_worker import (build_common_grid, get_valid_input_eis_files,
                                  get_valid_output_drt_files)
from style.axes import (AxisLimits, TextStyle, apply_axis_limits,
                        apply_text_and_frame, folded_tick_positions)
from style.colorbar import ColorbarStyle, apply_colorbar_style, resolve_extend
from style.colors import (YUAN_CHOICE_KEY, YUAN_PALETTES, bake_boundary_colors,
                          build_cmap, color_limits, parse_color)
from style.curves import CurveStyle, draw_curve_with_style, sequence_colors
from style.labels import LabelSpec

# 颜色条**标签**的默认字体 —— 与"刻度数字字体"完全独立，互不回落
DEFAULT_LABEL_FONT = "DejaVu Sans"


class BatchViewMixin:
    """渲染 / 样式适配（由 ModDrtBatch 继承）。"""

    def _effective_colormap_key(self) -> str:
        """当前真正用于着色的色阶键。

        Colormap 下拉里"鸢系列"只是一个入口（data = "yuan"），实际配色由
        `_yuan_key`（在配色选择窗里选中的 16 张配色卡之一）决定。
        """
        key = self.dd_cmap.currentData() if getattr(self, "dd_cmap", None) is not None else None
        if key == YUAN_CHOICE_KEY:
            return getattr(self, "_yuan_key", YUAN_PALETTES[0][0])
        return key

    def _axis_limits(self):
        """按控件状态构造坐标范围。

        X 与 Y **各自有手动开关**（拆窗后不再共用一个勾选框）：
        只勾 X 就只固定 X，Y 保持自动。
        """
        manual_x = (self.cb_axis_x_manual.isChecked()
                    if hasattr(self, "cb_axis_x_manual") else False)
        manual_y = (self.cb_axis_y_manual.isChecked()
                    if hasattr(self, "cb_axis_y_manual") else False)
        if not manual_x and not manual_y:
            return None
        return AxisLimits(
            x_min=float(self.spin_axis_x_min.value()) if manual_x else None,
            x_max=float(self.spin_axis_x_max.value()) if manual_x else None,
            y_min=float(self.spin_axis_y_min.value()) if manual_y else None,
            y_max=float(self.spin_axis_y_max.value()) if manual_y else None,
            log10_x=self.cb_axis_x_log10.isChecked(), log10_y=False,
            use_voltage_y=getattr(self, "cb_axis_voltage", None) is not None
            and self.cb_axis_voltage.isChecked(),
            voltage_start=float(self.spin_v_start.value()) if hasattr(self, "spin_v_start") else 1.5,
            voltage_end=float(self.spin_v_end.value()) if hasattr(self, "spin_v_end") else 4.3,
            voltage_back=float(self.spin_v_back.value()) if hasattr(self, "spin_v_back") else 1.5,
        )

    def _label_spec(self, which: str) -> LabelSpec:
        """X / Y 轴标签的设置（内容留空 = 沿用自动标签）。"""
        prefix = "x" if str(which).lower() == "x" else "y"
        edit = getattr(self, f"edit_{prefix}label", None)
        size = getattr(self, f"spin_{prefix}label_size", None)
        visible = getattr(self, f"cb_show_{prefix}label", None)
        text = edit.text().strip() if edit is not None else ""
        family = getattr(self, f"dd_{prefix}label_font", None)
        return LabelSpec(
            text=text if text else None,
            size=float(size.value()) if size is not None else None,
            visible=bool(visible.isChecked()) if visible is not None else True,
            family=family.currentText() if family is not None else None,
        )

    def _cbar_label_spec(self) -> LabelSpec:
        edit = getattr(self, "edit_cbar_label", None)
        size = getattr(self, "spin_cbar_label_size", None)
        visible = getattr(self, "cb_show_cbar_label", None)
        family = getattr(self, "dd_cbar_label_font", None)
        text = edit.text().strip() if edit is not None else ""
        return LabelSpec(
            text=text if text else None,
            size=float(size.value()) if size is not None else None,
            visible=bool(visible.isChecked()) if visible is not None else True,
            family=family.currentText() if family is not None else None,
        )

    def _text_style(self) -> TextStyle:
        """字体/刻度/边框外观；控件缺失时退回默认值。"""
        family = (self.dd_font_family.currentText()
                  if getattr(self, "dd_font_family", None) is not None else None)
        return TextStyle(
            family=family or "DejaVu Sans",
            size=float(self.spin_font_size.value()) if hasattr(self, "spin_font_size") else 11.0,
            tick_width_x=float(self.spin_tick_width_x.value()) if hasattr(self, "spin_tick_width_x") else 0.8,
            tick_width_y=float(self.spin_tick_width_y.value()) if hasattr(self, "spin_tick_width_y") else 0.8,
            spine_width=float(self.spin_spine_width.value()) if hasattr(self, "spin_spine_width") else 1.0,
            tick_length_x=(float(self.spin_tick_len_x.value())
                           if hasattr(self, "spin_tick_len_x") else 3.5),
            tick_length_y=(float(self.spin_tick_len_y.value())
                           if hasattr(self, "spin_tick_len_y") else 3.5),
            show_title=(self.cb_show_title.isChecked() if hasattr(self, "cb_show_title") else True),
            show_x_label=self._label_spec("x").visible,
            show_y_label=self._label_spec("y").visible,
            show_tick_labels_x=(self.cb_show_xtick_labels.isChecked()
                                if hasattr(self, "cb_show_xtick_labels") else True),
            show_tick_labels_y=(self.cb_show_ytick_labels.isChecked()
                                if hasattr(self, "cb_show_ytick_labels") else True),
            y_tick_direction=((self.dd_y_tick_dir.currentData() or "out")
                              if hasattr(self, "dd_y_tick_dir") else "out"),
            x_label_bold=(self.cb_x_label_bold.isChecked()
                          if hasattr(self, "cb_x_label_bold") else True),
            y_label_bold=(self.cb_y_label_bold.isChecked()
                          if hasattr(self, "cb_y_label_bold") else True),
            **self._label_style_kwargs(),
        )

    def _label_style_kwargs(self) -> dict:
        """只摊开"内容/字号"两类字段；显隐已在上面的 show_x_label/show_y_label 处理。

        （踩过：这里若也返回 show_x_label，会和显式关键字重复 ——
        `TypeError: got multiple values for keyword argument 'show_x_label'`。）
        """
        kwargs = {}
        for which in ("x", "y"):
            spec = self._label_spec(which)
            kwargs[f"{which}_label_text"] = spec.text
            kwargs[f"{which}_label_size"] = spec.size
            kwargs[f"{which}_label_family"] = spec.family
        return kwargs

    def _voltage_axis(self):
        """纵轴是否用电压、以及 初/末/回 三个电位。与"手动坐标范围"开关**无关**。

        （踩过：第一版把电压设置塞进 `_axis_limits()`，而该函数在自动模式下返回 None，
        于是勾了"纵轴用电压"也没反应。）
        """
        if getattr(self, "cb_axis_voltage", None) is None:
            return False, 1.5, 4.3, 1.5
        return (self.cb_axis_voltage.isChecked(),
                float(self.spin_v_start.value()),
                float(self.spin_v_end.value()),
                float(self.spin_v_back.value()))

    def _refresh_axis_button(self, *_):
        limits = self._axis_limits()
        parts = []
        if limits is not None:
            parts.append(limits.describe())
        else:
            parts.append("auto")
        enabled, v_start, v_end, v_back = self._voltage_axis()
        if enabled:
            parts.append(f"V {v_start:g}→{v_end:g}→{v_back:g}")
        self.btn_axis_range.setText("📐 Axes: " + " | ".join(parts))

    def _refresh_plot_settings_button(self, *_):
        """按钮上摘要当前的非默认设置，免得每次都要点开看。"""
        bits = []
        if getattr(self, "cb_y_offset", None) is not None and self.cb_y_offset.isChecked():
            bits.append(f"Δ={self.spin_y_offset.value():g}")
        if getattr(self, "cb_equal_aspect", None) is not None and not self.cb_equal_aspect.isChecked():
            bits.append("free aspect")
        if getattr(self, "cb_cbar_manual", None) is not None and self.cb_cbar_manual.isChecked():
            bits.append(f"{self.spin_cbar_min.value():g}~{self.spin_cbar_max.value():g}")
        if getattr(self, "edit_under", None) is not None and (
                self.edit_under.text().strip() or self.edit_over.text().strip()):
            bits.append("custom colors")
        if getattr(self, "dd_curve_style", None) is not None:
            bits.append(self.dd_curve_style.currentText().split(" (")[0])
        self.btn_plot_settings.setText("⚙️ Plot: " + ", ".join(bits) if bits else "⚙️ Plot Settings")

    def _cmap_reverse(self) -> bool:
        """反转配色开关；自定义渐变时恒为 False（对它无意义）。"""
        if self._custom_cmap_selected():
            return False
        box = getattr(self, "cb_reverse_cmap", None)
        return bool(box is not None and box.isChecked())

    def _refresh_custom_color_buttons(self, *_):
        """刷新取色按钮外观与可用性；同时按是否自定义来启用/禁用反转开关。"""
        if not getattr(self, "btn_custom_colors", None):
            return
        active = self._custom_cmap_selected()
        if getattr(self, "cb_reverse_cmap", None) is not None:
            # 自定义渐变忽略反转，干脆禁用并提示，避免"勾了没反应"
            self.cb_reverse_cmap.setEnabled(not active)
        three = getattr(self, "_custom_mode", "two") == "three"
        for slot, button in enumerate(self.btn_custom_colors):
            enabled = active and (slot < 2 or three)
            button.setEnabled(enabled)
            rgba = parse_color(self._custom_colors[slot])
            if rgba is not None:
                r, g, b = (int(round(255 * value)) for value in rgba[:3])
                button.setStyleSheet(
                    f"background-color: rgb({r},{g},{b}); border: 1px solid #444;")
        if getattr(self, "label_custom_hint", None) is not None:
            self.label_custom_hint.setVisible(not active)
            if active:
                mode = "三色" if three else "双色"
                self.label_custom_hint.setText(f"（当前：{mode}渐变）")

    def _custom_colors_arg(self):
        """给 build_cmap / sequence_colors 的颜色参数（非自定义模式返回 None）。

        双色模式只给 2 个颜色（两端），三色模式给 3 个（起点/中间/终点）。
        """
        if not self._custom_cmap_selected():
            return None
        if getattr(self, "_custom_mode", "two") == "two":
            return [self._custom_colors[0], self._custom_colors[1]]
        return list(self._custom_colors)

    def _color_limits_for(self, values):
        """按控件状态算本次绘图的色标配置（范围 + 越界颜色 + extend）。"""
        vmin = vmax = None
        if getattr(self, "cb_cbar_manual", None) is not None and self.cb_cbar_manual.isChecked():
            vmin = float(self.spin_cbar_min.value())
            vmax = float(self.spin_cbar_max.value())
        return color_limits(
            values, self._effective_colormap_key(), vmin=vmin, vmax=vmax,
            under=self.edit_under.text() if hasattr(self, "edit_under") else None,
            over=self.edit_over.text() if hasattr(self, "edit_over") else None,
            # 自定义渐变（双色/三色）的颜色必须从这里传下去，
            # 否则 2D 热图用的还是内置色阶（用户报告过"二维颜色没被应用"）
            colors=self._custom_colors_arg(),
            reverse=self._cmap_reverse(),
        )

    def _colorbar_style(self) -> ColorbarStyle:
        """按控件状态构造颜色条样式；控件缺失时退回默认值。"""
        def _value(widget_name, fallback):
            widget = getattr(self, widget_name, None)
            return float(widget.value()) if widget is not None else fallback

        family = (self.dd_cbar_font.currentText()
                  if getattr(self, "dd_cbar_font", None) is not None else "DejaVu Sans")
        return ColorbarStyle(
            flat_ends=(self.cb_cbar_flat.isChecked()
                       if hasattr(self, "cb_cbar_flat") else False),
            tick_step=_value("spin_cbar_tick_step", 0.0),
            tick_length=_value("spin_cbar_tick_len", 3.5),
            tick_width=_value("spin_cbar_tick_width", 0.8),
            # 刻度数字字号（§54 的"刻度数字字号"控件）
            tick_font_size=_value("spin_cbar_tick_font_size", 11.0),
            # 刻度数字字体：只由颜色条窗的下拉决定
            tick_font_family=family or "DejaVu Sans",
            # 轴标签：字号/字体/内容/显隐都只来自标签窗（**不**回落到刻度字体）
            label_size=(self._cbar_label_spec().size or 11.0),
            label_family=(self._cbar_label_spec().family or DEFAULT_LABEL_FONT),
            label_text=self._cbar_label_spec().text,
            label_visible=self._cbar_label_spec().visible,
            pad=_value("spin_cbar_pad", 0.02),
            shrink=_value("spin_cbar_shrink", 0.0),
            tick_direction=((self.dd_cbar_tick_dir.currentData() or "out")
                            if hasattr(self, "dd_cbar_tick_dir") else "out"),
            tick_color=(getattr(self, "_cbar_tick_color", "") or ""),
        )

    def _create_colorbar(self, mappable, extend=None, label=None):
        """统一的颜色条创建入口：先给默认标签，再套"间距/外观/自定义标签"。

        **顺序很关键**：`cbar.set_label()` 会覆盖 `apply_colorbar_style()` 里设的文本。
        早先是"先套样式、后设默认标签"，于是用户在标签窗里填的内容被默认值顶掉
        （表现为"颜色条标签没有显示"）。
        """
        style = self._colorbar_style()
        # 用 **cax=** 自建轴，而不是 ax= + pad/fraction：
        # `ax=` 方式下每次 `canvas.draw()` 都会把色条位置重置（实测），
        # 导致"色条不跟图调整"。cax 一旦创建就由我们摆布，draw 不会动它。
        main = self.ax.get_position()
        provisional = [main.x1 + style.pad, main.y0, style.fraction, main.height]
        cax = self.fig.add_axes(provisional)
        cbar = self.fig.colorbar(
            mappable, cax=cax,
            extend=resolve_extend(extend if extend is not None
                                  else self._color_limits_for([0.0, 1.0]).extend,
                                  style.flat_ends))
        if label:
            cbar.set_label(label, fontweight='bold')     # 默认标签先设
        apply_colorbar_style(cbar, style)                # 自定义标签/字号/显隐后设
        self._colorbar = cbar
        return cbar

    def _center_plot_group(self):
        """让颜色条**纵向对齐主图**，并把"主图 + 色条"整体水平居中。

        两个坑：
        1. `Ratio(H:W)` 是通过 `set_box_aspect` 在**绘制时**才收缩主图的，
           而色条是按收缩**之前**的框定位的 —— 于是图变高变矮后色条对不上
           （用户报"颜色bar没有根据图调整"）。这里先手动 `apply_aspect()` 取到
           实际框，再按它摆放色条。
        2. `fig.colorbar(ax=…)` 会在右侧占位，而各风格 `subplots_adjust` 左右边距不等，
           整组会偏右 —— 平移两者使合起来的中点落在画布中线。
        """
        if getattr(self, "_colorbar", None) is None:
            return
        try:
            main = self.ax.get_position()
            bar = self._colorbar.ax.get_position()
        except Exception:
            return

        style = self._colorbar_style()
        # 纵向：shrink=0 时与主图等高；否则按比例收缩并纵向居中
        if style.shrink <= 0:
            bar_h = main.height
        else:
            bar_h = main.height * float(np.clip(style.shrink, 0.05, 1.0))
        bar_y0 = main.y0 + (main.height - bar_h) / 2.0

        # 横向：主图右侧留 pad，然后把"主图 + 色条"整体居中
        bar_x0 = main.x1 + style.pad
        width = (bar_x0 + style.fraction) - main.x0
        shift = (1.0 - width) / 2.0 - main.x0 if width > 0 else 0.0

        self.ax.set_position([main.x0 + shift, main.y0, main.width, main.height])
        self._colorbar.ax.set_position(
            [bar_x0 + shift, bar_y0, style.fraction, bar_h])

    def _hit_region(self, event, tick_band: float = 55.0, margin_px: float = 8.0) -> str:
        """双击位置的归属：'x' / 'y' / 'inside' / 'none' / 'outside'。

        判定用的是**像素**（`ax.bbox` 是显示坐标），因此与对数轴、数据范围无关。

        * `x`：底部轴带 —— 底边内侧 `margin_px`，或下方 `tick_band` 内的刻度/标签区；
        * `y`：左侧轴带 —— 左边内侧 `margin_px`，或左侧 `tick_band` 内的刻度/标签区；
        * `none`：上方/右方的边框（没有刻度文字，按用户要求不弹窗）；
        * `inside`：绘图区内部（留给 Plot Settings）；
        * `outside`：坐标轴之外的图面空白（留给 Ratio）。
        """
        axes = getattr(self, "ax", None)
        if axes is None:
            return "outside"
        try:
            bbox = axes.bbox
            x, y = float(event.x), float(event.y)
        except Exception:
            return "outside"

        in_x_span = bbox.x0 <= x <= bbox.x1
        in_y_span = bbox.y0 <= y <= bbox.y1

        # 底部：横轴带（含下方刻度与标签区）
        if in_x_span and (bbox.y0 - tick_band) <= y <= (bbox.y0 + margin_px):
            return "x"
        # 左侧：纵轴带
        if in_y_span and (bbox.x0 - tick_band) <= x <= (bbox.x0 + margin_px):
            return "y"
        # 上方/右侧边框：不弹窗
        if in_x_span and y >= bbox.y1 - margin_px:
            return "none"
        if in_y_span and x >= bbox.x1 - margin_px:
            return "none"
        if in_x_span and in_y_span:
            return "inside"
        return "outside"

    def _on_figure_double_click(self, event):
        """figure 上的双击分流（用户要求按位置弹不同窗口）。

        | 双击位置 | 弹窗 |
        |---|---|
        | 颜色条 | Colorbar Settings |
        | 横轴（底部轴带） | X Axis |
        | 纵轴（左侧轴带） | Y Axis |
        | 绘图区内部 | Plot Settings（颜色/色标/网格） |
        | 图面空白（轴外） | Frame & Ratio |
        | 上/右边框 | 不弹窗 |

        注意：`extend`（尖头/平头）必须在创建 colorbar 时决定，
        所以改完样式会触发重绘，而不是就地改三角形。
        """
        if not getattr(event, "dblclick", False):
            return

        colorbar = getattr(self, "_colorbar", None)
        if colorbar is not None and getattr(event, "inaxes", None) is getattr(colorbar, "ax", None):
            self._open_colorbar_dialog()
            return

        region = self._hit_region(event)
        if region == "x":
            self._open_x_axis_dialog()
        elif region == "y":
            self._open_y_axis_dialog()
        elif region == "inside":
            self._open_plot_settings()
        elif region == "outside":
            self._open_ratio_dialog()

    def _curve_style(self) -> CurveStyle:
        """线与点**分开**控制：线宽/线型/透明度 与 标记形状/大小/边宽各管各的。"""
        def _value(widget_name, fallback):
            widget = getattr(self, widget_name, None)
            return float(widget.value()) if widget is not None else fallback

        marker_label = (self.dd_marker_shape.currentText()
                        if hasattr(self, "dd_marker_shape") else "圆点")
        line_style = self.dd_line_style.currentData() if hasattr(self, "dd_line_style") else "-"
        return CurveStyle(
            linewidth=_value("spin_line_width", 1.2),
            linestyle=line_style or "-",
            alpha=_value("spin_alpha", 0.85),
            marker=marker_label,
            markersize=_value("spin_marker_size", 2.4),
            markeredgewidth=_value("spin_marker_edge", 0.0),
            show_edge=(self.cb_marker_edge.isChecked()
                       if hasattr(self, "cb_marker_edge") else True),
        )

    def _y_offset_step(self) -> float:
        """电流的纵向偏移步长；未勾选时返回 0。"""
        if not getattr(self, "cb_y_offset", None) or not self.cb_y_offset.isChecked():
            return 0.0
        return float(self.spin_y_offset.value())

    def _offset_suffix(self, step: float) -> str:
        return f" (+ k×{step:g} $\\Omega$)" if step > 0 else ""

    def _show_grid(self) -> bool:
        """是否画网格：由 Plot Settings 的开关决定（默认关 —— 热图不该被网格盖住）。"""
        box = getattr(self, "cb_show_grid", None)
        return True if box is None else bool(box.isChecked())

    def _apply_scientific_grid(self, ax, title, xlabel, ylabel, is_3d=False, show_grid=None):
        if show_grid is None:
            show_grid = self._show_grid()
        if show_grid:
            ax.grid(True, which='major', color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
            if not is_3d:
                ax.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.2)
        else:
            ax.grid(False)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(xlabel, fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')

        # 字体 / 刻度（粗细·长度·数字显隐）/ 边框粗细 —— 必须放在所有 return **之前**。
        # 之前它排在"等比例"分支后面，而该分支会提前 return，
        # 导致开了等比例时字体/刻度设置全部被静默跳过（用户报告"纵轴数字关不掉"）。
        apply_text_and_frame(ax, self._text_style())
        
        h_val = self.spin_aspect_h.value()
        w_val = self.spin_aspect_w.value()
        # 有纵向偏移时纵轴不再是纯 -Z''，等比例没有意义 -> 自动退出
        offset_on = self._y_offset_step() > 0
        equal_aspect = bool(getattr(self, "cb_equal_aspect", None) is not None
                            and self.cb_equal_aspect.isChecked() and not offset_on)

        # 手动坐标范围必须在"等比例"提前 return **之前**应用：
        # 等比例默认勾选，早先它先 return，手动轴范围就被静默跳过（Nyquist 上完全失效）。
        if not is_3d:
            # 手动坐标范围（style/axes.py）：对数轴按 log10 输入换算成数据值。
            # 电压折叠轴的纵轴单位是"位置"，所以这时不套用手动 Y 范围（只套用 X）。
            limits = self._axis_limits()
            voltage_mode = bool(getattr(self, "cb_axis_voltage", None) is not None
                                and self.cb_axis_voltage.isChecked())
            if limits is not None and voltage_mode:
                limits = AxisLimits(x_min=limits.x_min, x_max=limits.x_max,
                                    log10_x=limits.log10_x)
            apply_axis_limits(ax, limits)
            self._refresh_axis_button()

        if not is_3d and equal_aspect and ax.get_xscale() == "linear" \
                and ax.get_yscale() == "linear":
            # 关键：等比例让 1 Ω 在横纵方向一样长，Nyquist 弧才不会被竖向拉长。
            # 之前只用 Ratio(H:W) 定画框：数据 x 跨 4000、y 跨 1400 而画框 3:4 时，
            # 纵向放大倍率约 2.1 倍 —— 用户看到的就是"每条线在纵轴明显拉得更开"。
            ax.set_aspect('equal', adjustable='box')
            return
        if w_val > 0:
            if is_3d:
                ax.set_box_aspect((w_val, w_val * 0.75, h_val))
            else:
                ax.set_box_aspect(h_val / w_val)

    def _show_empty_preview(self, message: str):
        """无数据可预览时的干净占位：不画标题/坐标轴/刻度。

        早先空目录也会走 `_apply_scientific_grid`，于是初始界面出现带 0~100 刻度的
        "DRT Result Preview"/"EIS Data Preview" 假图，用户会误以为已有数据或刻度坏了。
        """
        self.ax = self.fig.add_subplot(111)
        self.ax.set_axis_off()
        self.ax.text(0.5, 0.5, message, ha='center', va='center',
                     transform=self.ax.transAxes, color='#6B7280', fontsize=12,
                     wrap=True)
        self.canvas.draw()

    def _load_overlay_curves(self, files):
        """用统一读取层加载叠加视图曲线；返回 (曲线列表, 跳过清单)。

        原先两处都是 `np.loadtxt(delimiter=... if .csv else None)` + 裸 `except: continue`：
        分隔符猜错或编码不符时曲线会**静默消失**。现在由 core.io 负责解析并回报原因。
        """
        curves, skipped = [], []
        read_notes = []
        for path in files:
            try:
                eis = read_eis(path)
            except Exception as exc:
                skipped.append(f"{os.path.basename(path)}（{exc}）")
                continue
            # 读取层的说明（编码回退、剔除无效行、合并重复频点、虚部符号约定…）
            # 必须让用户看到：叠加图里"点变少了"多半就是这些原因，不能静默
            for note in (eis.notes or []):
                read_notes.append(f"{os.path.basename(path)}：{note}")
            curves.append({
                0: eis.freq,
                1: np.real(eis.z_exp),
                2: np.imag(eis.z_exp),
                3: np.abs(eis.z_exp),
                4: np.degrees(np.angle(eis.z_exp)),
                5: -np.imag(eis.z_exp),
            })
        if skipped:
            shown = "；".join(skipped[:5])
            more = f" 等 {len(skipped)} 个" if len(skipped) > 5 else ""
            self.log_ready.emit(f"⚠️ EIS 叠加视图跳过 {len(skipped)} 个文件: {shown}{more}")
        if read_notes:
            shown_notes = "；".join(read_notes[:3])
            more_notes = f" 等 {len(read_notes)} 条" if len(read_notes) > 3 else ""
            self.log_ready.emit(
                f"ℹ️ EIS 读取说明（点变少的常见来源）: {shown_notes}{more_notes}")
        return curves, skipped

    def _schedule_render(self, *args, **kwargs):
        """控件信号触发的重绘入口：**60 ms 防抖**后再真正渲染。

        一次操作往往连锁改多个参数（例如套用曲线预设会一次改 4 个 spinbox，
        每个都连着渲染），早先每个变化都立刻重读数据并重绘，拖动/输入时明显卡顿。
        直接调用 `_render_current_view()`（测试与程序内部调用）仍保持同步语义。
        """
        timer = getattr(self, "_render_timer", None)
        if timer is None:
            from PyQt6.QtCore import QTimer

            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(60)
            timer.timeout.connect(self._render_current_view)
            self._render_timer = timer
        timer.start()

    def _render_current_view(self):
        """绘图槽入口：任何绘图异常都就地降级为日志 + 画布提示，绝不抛出槽外。

        抛出槽外会让 PyQt6 终止整个进程（实测 0xC0000409），用户会丢掉所有未导出的结果。
        """
        timer = getattr(self, "_render_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()          # 已经渲染了，取消排队中的重复渲染
        try:
            self._render_current_view_impl()
        except Exception as exc:
            traceback.print_exc()
            self.log_ready.emit(f"❌ 绘图失败（已拦截，程序继续运行）: {type(exc).__name__}: {exc}")
            self.fig.clear()
            self.ax = self.fig.add_subplot(111)
            self.ax.text(0.5, 0.5, f"Plot failed (caught, app still running):\n{type(exc).__name__}: {exc}",
                         ha='center', va='center', transform=self.ax.transAxes,
                         color='#D95319', fontsize=11, wrap=True)
            self.ax.axis('off')
            self.canvas.draw()

    def _render_current_view_impl(self):
        """按当前 Display View 分发到 EIS / DRT 两个渲染分支（各自独立方法）。"""
        self.fig.clear()
        # 清掉上一次的颜色条引用：`fig.clear()` 已把它销毁，
        # 若不清空，双击颜色条会去操作一个已销毁的轴（且测试里会误判"设置生效"）。
        self._colorbar = None
        current_mode = self.dd_panel_view.currentText()
        style = self.dd_render_style.currentText()
        cmap_key = self._effective_colormap_key()

        if not style:
            return

        if current_mode == "EIS Data Overlay":
            self._render_eis_overlay(style, cmap_key)
        else:
            self._render_drt_overlay(style, cmap_key)

    def _render_eis_overlay(self, style, cmap_key):
        """EIS 数据叠加：Nyquist Overlay / 3D Waterfall / Plane Curve。"""
        pre_dir = self.edit_pre_dir.text()
        files = get_valid_input_eis_files(pre_dir, prefix=self.edit_pre_prefix.text())
        if not files:
            self._show_empty_preview(
                "No EIS data to preview\nSelect a folder with EIS-prefixed files "
                "(or run Preprocessing), then click Preview EIS.")
            return

        x_idx = self.dd_eis_x.currentIndex()
        y_idx = self.dd_eis_y.currentIndex()
        x_label = self.dd_eis_x.currentText()
        y_label = self.dd_eis_y.currentText()
        curves, _ = self._load_overlay_curves(files)
        total_lines = len(curves)

        if "Nyquist Overlay" in style:
            # 原位 EIS 演化的标准画法：-Z'' vs Z'，按序列用统一色阶叠加 + 色标
            self.fig.subplots_adjust(left=0.14, right=0.86, top=0.92, bottom=0.14)
            self.ax = self.fig.add_subplot(111)
            sequence_palette = sequence_colors(max(1, total_lines), cmap_key,
                                      colors=self._custom_colors_arg(),
                                      reverse=self._cmap_reverse())
            offset_step = self._y_offset_step()
            drawn = 0
            for idx, v in enumerate(curves):
                try:
                    z_real = np.asarray(v[1], dtype=float)          # Z'/ohm
                    z_imag = np.asarray(v[5], dtype=float)          # -Z''/ohm
                    if not np.isfinite(z_imag).any() or np.allclose(z_imag, 0.0):
                        z_imag = -np.asarray(v[2], dtype=float)     # 退化为 -Z''
                    mask = np.isfinite(z_real) & np.isfinite(z_imag)
                    if mask.sum() < 2:
                        continue
                    y_shift = idx * offset_step
                    # 每个频点都画标记（用户明确要求：不要把点稀疏化）。
                    # 之前用 markevery=step 每 ~12 点才标一个，看起来像"点被删了"。
                    # 统一走 style.curves 的绘制入口：标记选"球体（3D 近似）"时
                    # 会用三层叠加伪造球面明暗（matplotlib 的 marker 本身没有明暗）。
                    draw_curve_with_style(
                        self.ax, z_real[mask], z_imag[mask] + y_shift,
                        sequence_palette[min(idx, len(sequence_palette) - 1)],
                        self._curve_style())
                    drawn += 1
                except Exception:
                    continue

            if drawn == 0:
                self.ax.text(0.5, 0.5,
                             "No Nyquist curves drawn:\nno usable Z' / Z'' columns in these files",
                             ha='center', va='center', transform=self.ax.transAxes,
                             color='#D95319', fontsize=11)
                self.ax.set_title("Nyquist Overlay (0 spectra)", fontweight='bold')
                self.canvas.draw()
                return

            # 色标：序列（时间）方向；色阶来自 style.colors（含 under/over 边界色）
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize
            cbar_style = self._colorbar_style()
            bar_cmap = build_cmap(cmap_key, colors=self._custom_colors_arg(),
                                  reverse=self._cmap_reverse())
            sm = ScalarMappable(norm=Normalize(vmin=1, vmax=max(2, total_lines)),
                                cmap=bar_cmap)
            sm.set_array([])
            bar = self._create_colorbar(sm, extend="neither",
                                        label="Sequence / Time index")
            # 只有不做纵向上移时才是真正的 Nyquist，等比例才有意义
            equal_checked = bool(getattr(self, "cb_equal_aspect", None) is not None
                                 and self.cb_equal_aspect.isChecked())
            if offset_step <= 0 and equal_checked:
                self.ax.set_aspect('equal', adjustable='box')   # 等比例但不改数据范围
            self.ax.margins(0.05)
            self._apply_scientific_grid(
                self.ax, f"Nyquist Overlay ({drawn} spectra)", "Z' ($\\Omega$)",
                "-Z'' ($\\Omega$)" + self._offset_suffix(offset_step))
            self.canvas.draw()
            return

        if "3D Waterfall Point-Line" in style and total_lines >= 3:
            self.fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
            self.ax = self.fig.add_subplot(111, projection='3d')
            # 统一走 sequence_colors：直接 plt.get_cmap("custom") 会抛 ValueError
            waterfall_palette = sequence_colors(max(1, total_lines), cmap_key,
                                                colors=self._custom_colors_arg(),
                                                reverse=self._cmap_reverse())
            # 曲线样式（线宽/线型/透明度/标记）在 3D 瀑布上也必须生效
            waterfall_style = self._curve_style().as_plot_kwargs()

            for idx, v in enumerate(curves):
                line_color = waterfall_palette[min(idx, len(waterfall_palette) - 1)]
                x_data = v[x_idx]
                y_data = np.full_like(x_data, idx, dtype=float)
                z_data = v[y_idx]
                self.ax.plot(x_data, y_data, z_data, color=line_color,
                             **waterfall_style)
            
            self.ax.set_zlabel(y_label, fontweight='bold')
            self._apply_scientific_grid(self.ax, f"EIS 3D Waterfall Profile ({total_lines} lines)", x_label, "Sequential Chronological Index", is_3d=True)
        else:
            self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
            self.ax = self.fig.add_subplot(111)

            offset_step = self._y_offset_step()
            plane_palette = sequence_colors(max(1, total_lines), cmap_key,
                                           colors=self._custom_colors_arg(),
                                       reverse=self._cmap_reverse())
            for idx, v in enumerate(curves):
                draw_curve_with_style(
                    self.ax, v[x_idx], v[y_idx] + idx * offset_step,
                    plane_palette[min(idx, len(plane_palette) - 1)],
                    self._curve_style())

            if x_idx == 0: 
                self.ax.set_xscale('log')
            if y_idx == 0: 
                self.ax.set_yscale('log')
            self._apply_scientific_grid(
                self.ax, f"EIS Plane Curve Overlay ({total_lines} lines)", x_label,
                y_label + self._offset_suffix(offset_step), is_3d=False)
            
        self.canvas.draw()
        self._refresh_plot_settings_button()

    def _render_drt_overlay(self, style, cmap_key):
        """DRT 结果预览：Plane Curve / 2D Map / Ridge / 3D Relief。"""
        drt_dir = self.edit_drt_dir.text()
        files = get_valid_output_drt_files(drt_dir)
        if not files:
            self._show_empty_preview(
                "No DRT results to preview\nRun the batch pipeline first, "
                "then click Preview DRT.")
            return

        x_col = self.dd_drt_x.currentText()
        y_col = self.dd_drt_y.currentText()

        # 每次调整色标/字号/坐标范围都会重新触发本函数 —— 早先每次都把目录里所有 CSV
        # 重新读一遍。按 (文件列表, mtime, 列名) 缓存解析结果，控件抖动时不再重复读盘。
        try:
            cache_key = (tuple(files), tuple(os.path.getmtime(f) for f in files), x_col, y_col)
        except OSError:
            cache_key = None
        cached = getattr(self, "_drt_preview_cache", None)
        if cache_key is not None and cached is not None and cached[0] == cache_key:
            all_data, skipped_curves = cached[1]
        else:
            all_data = []
            skipped_curves = []
            for fpath in files:
                name = os.path.basename(fpath)
                try:
                    df = pd.read_csv(fpath)
                except Exception as exc:
                    skipped_curves.append(f"{name} (读取失败: {exc})")
                    continue
                if x_col not in df.columns or y_col not in df.columns:
                    skipped_curves.append(f"{name} (缺少列 {x_col} / {y_col})")
                    continue
                all_data.append((df[x_col].values, df[y_col].values))
            if cache_key is not None:
                self._drt_preview_cache = (cache_key, (all_data, skipped_curves))

        if skipped_curves:
            shown = "; ".join(skipped_curves[:5])
            more = f" ... 另有 {len(skipped_curves) - 5} 个" if len(skipped_curves) > 5 else ""
            self.log_ready.emit(f"⚠️ DRT 预览跳过 {len(skipped_curves)} 个文件: {shown}{more}")

        valid_files_count = len(all_data)
        if valid_files_count == 0:
            self._show_empty_preview(
                "No usable DRT curves\nNone of the DRT files contain the selected "
                f"X/Y columns ({x_col} / {y_col}).")
            return

        self.ax = self.fig.add_subplot(111)

        if "Plane Curve" in style:
            self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
            plane_palette = sequence_colors(max(1, valid_files_count), cmap_key,
                                            colors=self._custom_colors_arg(),
                                            reverse=self._cmap_reverse())
            # 曲线样式（线宽/线型/透明度/标记）在 DRT 平面曲线分支也必须生效
            plane_style = self._curve_style()
            for idx, (xv, yv) in enumerate(all_data):
                line_color = plane_palette[min(idx, len(plane_palette) - 1)]
                draw_curve_with_style(self.ax, xv, yv, line_color, plane_style)
            
            if x_col in ["Tau_s", "Freq_Hz"]:
                self.ax.set_xscale('log')
            self.ax.set_ylim(bottom=0)
            self._apply_scientific_grid(self.ax, f"DRT Plane Curves ({valid_files_count} lines)", x_col, y_col)
            
        elif "2D Map" in style:
            self.fig.subplots_adjust(left=0.15, right=0.82, top=0.92, bottom=0.15)

            if valid_files_count < 2:
                # contourf 要求 z 至少为 (2, 2)；只有一个谱时必须给提示而不是抛异常。
                self.ax.text(0.5, 0.5, "2D Map requires at least 2 spectra\n(only 1 DRT result found in the folder)",
                             ha='center', va='center', transform=self.ax.transAxes,
                             color='#D95319', fontsize=12)
                self._apply_scientific_grid(self.ax, "DRT 2D Contour Map", x_col, "Chronological Step Index (p -> n)")
                return

            x_mesh, _, z_matrix = build_common_grid(all_data, x_col)
            if z_matrix is None:
                self.ax.text(0.5, 0.5, "No usable DRT curves to map.", ha='center', va='center',
                             transform=self.ax.transAxes, color='gray', fontsize=12)
                self._apply_scientific_grid(self.ax, "DRT 2D Contour Map", x_col, "Chronological Step Index (p -> n)")
                return

            v_enabled, v_start, v_end, v_back = self._voltage_axis()
            n_steps = int(z_matrix.shape[0])
            # 纵轴坐标始终是**位置**（0 = 下边沿）；电压是贴在位置上的**刻度标签**。
            # 这样才是"下边沿 1.5V / 中间 4.3V / 上边沿 1.5V" —— 折叠轴。
            # （若把电压直接当坐标，4.3 只能落在顶端，不可能在中间。）
            y_axis_values = np.arange(n_steps)
            y_axis_label = "Potential (V)" if v_enabled else "Chronological Step Index (p -> n)"
            X_mesh, Y_mesh = np.meshgrid(x_mesh, y_axis_values)

            # 色标范围钳制：超出 [vmin, vmax] 用边界颜色（默认），也可手动设范围与越界色
            cbar_style = self._colorbar_style()
            limits = self._color_limits_for(z_matrix)
            # 平头要把 extend 作用在 **contour 本身**：contourf 的 colorbar 会从
            # ContourSet 推导 extend，单给 fig.colorbar(extend=…) 会被忽略（实测）。
            extend_mode = resolve_extend(limits.extend, cbar_style.flat_ends)
            plot_cmap = limits.cmap
            z_plot = z_matrix
            if cbar_style.flat_ends:
                # 平头（extend='neither'）时 contourf **不画**超范围值 —— 会留白色空洞，
                # 于是"over 颜色没生效"（用户报告）。改法：数据夹到范围内，
                # 再把 under/over 颜色烤进色阶两端，这样越界值也上色且色条齐平。
                plot_cmap = bake_boundary_colors(
                    limits.cmap,
                    self.edit_under.text() if hasattr(self, "edit_under") else None,
                    self.edit_over.text() if hasattr(self, "edit_over") else None)
                z_plot = np.clip(z_matrix, limits.vmin, limits.vmax)
            levels = np.linspace(limits.vmin, limits.vmax, 101)
            contour_plot = self.ax.contourf(
                X_mesh, Y_mesh, z_plot, levels=levels, cmap=plot_cmap,
                vmin=limits.vmin, vmax=limits.vmax, extend=extend_mode)

            # 以前用固定 add_axes([0.85, …]) —— 那样"与图间距"控件就管不到它。
            # 改成 ax= + pad/fraction，让颜色条设置对所有风格一致生效。
            cbar = self._create_colorbar(contour_plot, extend=extend_mode,
                                         label=y_col)     # 双击颜色条可弹设置窗
            self.log_ready.emit(f"ℹ️ 色标 {limits.describe()}")

            if x_col in ["Tau_s", "Freq_Hz"]:
                self.ax.set_xscale('log')
            self._apply_scientific_grid(self.ax, "DRT 2D Contour Map", x_col, y_axis_label)

            if v_enabled and n_steps >= 2:
                # 折叠轴：位置 0 → 电压初；位置中点 → 电压末；位置末 → 电压回
                # 只标三处：下边沿、折返点、上边沿（中间电压不显示）；
                # 上下边沿的标签位置可分别上下移动（style/axes.folded_tick_positions）
                bottom_shift = (float(self.spin_bottom_label_shift.value())
                                if hasattr(self, "spin_bottom_label_shift") else 0.0)
                top_shift = (float(self.spin_top_label_shift.value())
                             if hasattr(self, "spin_top_label_shift") else 0.0)
                stops = folded_tick_positions(n_steps, bottom_shift, top_shift)
                self.ax.set_yticks(stops)
                self.ax.set_yticklabels([f"{v_start:g}", f"{v_end:g}", f"{v_back:g}"])
            
        elif "Ridge Plot" in style:
            self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
            
            max_peak = np.max([np.max(yv) for _, yv in all_data]) if len(all_data) > 0 else 1.0
            vertical_spacing = max_peak * 0.12

            max_peak = np.max([np.max(yv) for _, yv in all_data]) if len(all_data) > 0 else 1.0
            vertical_spacing = max_peak * 0.12
            ridge_cmap = build_cmap(cmap_key, colors=self._custom_colors_arg(),
                                    reverse=self._cmap_reverse())

            for idx in range(valid_files_count - 1, -1, -1):
                xv, yv = all_data[idx]
                y_base = idx * vertical_spacing
                y_wave = yv + y_base
                line_color = ridge_cmap(idx / max(1, valid_files_count - 1))

                self.ax.fill_between(xv, y_base, y_wave, facecolor=line_color, edgecolor='whitesmoke', linewidth=0.3, alpha=0.85, zorder=idx)
                self.ax.plot(xv, y_wave, color='black', linewidth=0.8, alpha=0.9, zorder=idx + 0.5)


            # 颜色编码"第几条谱"（层序号），却没有色标 —— 这里补一条
            if valid_files_count >= 2:
                from matplotlib.cm import ScalarMappable
                from matplotlib.colors import Normalize

                mappable = ScalarMappable(
                    norm=Normalize(vmin=0, vmax=valid_files_count - 1),
                    cmap=ridge_cmap)
                mappable.set_array([])
                self._create_colorbar(mappable, extend="neither",
                                      label="Step index (p → n)")
            if x_col in ["Tau_s", "Freq_Hz"]:
                self.ax.set_xscale('log')
            # 纵轴用电压时，标签也要跟着变成电位
            v_enabled, v_start, v_end, v_back = self._voltage_axis()
            ridge_ylabel = ("Potential (V)" if v_enabled
                            else f"{y_col} + Cascade Offset")
            self._apply_scientific_grid(
                self.ax, "DRT Ridge Plot Profile", x_col, ridge_ylabel)

            if v_enabled and valid_files_count >= 2:
                # 山脉图的纵轴是"序号 × 层间距"，所以折叠刻度要换算到数值位置
                bottom_shift = (float(self.spin_bottom_label_shift.value())
                                if hasattr(self, "spin_bottom_label_shift") else 0.0)
                top_shift = (float(self.spin_top_label_shift.value())
                             if hasattr(self, "spin_top_label_shift") else 0.0)
                index_positions = folded_tick_positions(
                    valid_files_count, bottom_shift, top_shift)
                self.ax.set_yticks([p * vertical_spacing for p in index_positions])
                self.ax.set_yticklabels(
                    [f"{v_start:g}", f"{v_end:g}", f"{v_back:g}"])
                
            if x_col in ["Tau_s", "Freq_Hz"]:
                self.ax.set_xscale('log')

        elif "3D Relief" in style:
            # 用户要求：**只给曲面着色，曲线下方不填充**。
            # 做法：把每条曲线当作曲面的一个"行"，用 pcolormesh 连接相邻行（曲面本身），
            # 并把强度低于阈值的单元**掩掉**（不画）—— 于是低强度区域是白的，
            # 而不是把"基线到曲线"整片填实。
            x_mesh, _, z_matrix = build_common_grid(all_data, x_col)
            if z_matrix is None or not z_matrix.size:
                self.ax.text(0.5, 0.5, "No usable DRT curves to map.",
                             ha='center', va='center',
                             transform=self.ax.transAxes, color='gray', fontsize=12)
                self.canvas.draw()
                return

            v_enabled, v_start, v_end, v_back = self._voltage_axis()
            n_rows = int(z_matrix.shape[0])
            limits = self._color_limits_for(z_matrix)
            x_row = np.asarray(x_mesh, dtype=float)
            rows = np.arange(n_rows, dtype=float)

            # 曲面几何：每一行的 y 就是该行的 γ（不叠基线、不向下填充）
            X_mesh, _ = np.meshgrid(x_row, rows)
            vertical_spacing = max(float(np.nanmax(z_matrix)) * 0.12, 1e-9)
            baselines = rows * vertical_spacing
            Y_mesh = baselines[:, None] + z_matrix

            # 低于 12% 强度的区域不画（留白）；掩码后 pcolormesh 不会填这些格子
            span = max(limits.vmax - limits.vmin, 1e-9)
            floor = limits.vmin + 0.12 * span
            masked = np.ma.masked_less(z_matrix, floor)

            mesh = self.ax.pcolormesh(X_mesh, Y_mesh, masked, shading='gouraud',
                                      cmap=limits.cmap, vmin=limits.vmin,
                                      vmax=limits.vmax)
            cbar = self._create_colorbar(mesh, extend=limits.extend, label=y_col)

            if x_col in ["Tau_s", "Freq_Hz"]:
                self.ax.set_xscale('log')
            self._apply_scientific_grid(
                self.ax, "DRT 3D Relief Surface", x_col,
                "Potential (V)" if v_enabled else "Chronological Step Index (p -> n)")
            # 场图不适用等比例：x 跨多个数量级、y 跨几十行，equal 会把画框压成细条
            self.ax.set_aspect('auto')
            if v_enabled and n_rows >= 2:
                bottom_shift = (float(self.spin_bottom_label_shift.value())
                                if hasattr(self, "spin_bottom_label_shift") else 0.0)
                top_shift = (float(self.spin_top_label_shift.value())
                             if hasattr(self, "spin_top_label_shift") else 0.0)
                # 这条轴的坐标是"层基线 + γ"（0 … n·层间距+γmax），
                # 所以刻度要落在**基线**上：行号 × 层间距。
                # （早先直接用行号当刻度，三个标签全挤在轴底部 —— 用户报过。）
                stops = folded_tick_positions(n_rows, bottom_shift, top_shift)
                self.ax.set_yticks([p * vertical_spacing for p in stops])
                self.ax.set_yticklabels(
                    [f"{v_start:g}", f"{v_end:g}", f"{v_back:g}"])
            self.log_ready.emit(f"ℹ️ 立体阴影面 {limits.describe()}")

        # 先画一次：此时 box_aspect（Ratio）才真正作用到主图位置上；
        # 之后按实际位置对齐色条并重画。
        # 注意：每次 draw 都会重新套用 box_aspect，位置可能再漂一点，
        # 所以这里迭代到"色条与主图等高"收敛为止（最多 3 轮）。
        self.canvas.draw()
        if getattr(self, "_colorbar", None) is not None:
            for _ in range(3):
                self._center_plot_group()
                self.canvas.draw()
                if abs(self._colorbar.ax.get_position().height
                       - self.ax.get_position().height) < 1e-3:
                    break
