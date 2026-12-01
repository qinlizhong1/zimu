"""设置对话框（spec §12.2）：全部管线参数可视化编辑与持久化。"""
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton,
                               QSpinBox, QVBoxLayout)

from app.utils.config import AppConfig, save_config


def _build_dialog():
    class SettingsDialog(QDialog):
        """编辑 AppConfig 并保存到用户 JSON。"""

        def __init__(self, cfg: AppConfig, config_path: Path, parent=None):
            super().__init__(parent)
            self.cfg = cfg
            self.config_path = Path(config_path)
            self.setWindowTitle("设置")
            form = QFormLayout()

            self.primary = QComboBox()
            self.primary.addItems(["mms_ctc", "whisper_dp"])
            self.primary.setCurrentText(cfg.aligner.get("primary", "mms_ctc"))
            form.addRow("对齐主引擎:", self.primary)

            self.asr_size = QComboBox()
            self.asr_size.addItems(["tiny", "base", "small", "medium", "large-v3"])
            self.asr_size.setCurrentText(cfg.asr.get("model_size", "small"))
            form.addRow("ASR 档位:", self.asr_size)

            self.chars_per_line = QSpinBox()
            self.chars_per_line.setRange(8, 60)
            self.chars_per_line.setValue(cfg.segment.get("max_chars_per_line", 18))
            form.addRow("每行字数上限:", self.chars_per_line)

            self.max_lines = QSpinBox()
            self.max_lines.setRange(1, 3)
            self.max_lines.setValue(cfg.segment.get("max_lines", 2))
            form.addRow("行数上限:", self.max_lines)

            self.min_dur = QDoubleSpinBox()
            self.min_dur.setRange(0.1, 5.0)
            self.min_dur.setSingleStep(0.1)
            self.min_dur.setValue(cfg.segment.get("min_duration", 0.8))
            form.addRow("最短时长(s):", self.min_dur)

            self.max_dur = QDoubleSpinBox()
            self.max_dur.setRange(1.0, 30.0)
            self.max_dur.setSingleStep(0.5)
            self.max_dur.setValue(cfg.segment.get("max_duration", 6.0))
            form.addRow("最长时长(s):", self.max_dur)

            font_row = QHBoxLayout()
            self.font = QLineEdit(cfg.burn.get("font", "Hiragino Sans GB"))
            self.font_ratio = QDoubleSpinBox()
            self.font_ratio.setRange(0.02, 0.12)
            self.font_ratio.setSingleStep(0.005)
            self.font_ratio.setDecimals(3)
            self.font_ratio.setValue(cfg.burn.get("font_size_ratio", 0.05))
            font_row.addWidget(self.font, stretch=1)
            font_row.addWidget(QLabel("字号占宽:"))
            font_row.addWidget(self.font_ratio)
            form.addRow("字体:", font_row)

            self.primary_color = QLineEdit(
                cfg.burn.get("primary_color", "&H00FFFFFF"))
            form.addRow("字幕颜色(&H00BBGGRR):", self.primary_color)
            self.outline_color = QLineEdit(
                cfg.burn.get("outline_color", "&H00000000"))
            form.addRow("描边颜色:", self.outline_color)

            self.outline_width = QSpinBox()
            self.outline_width.setRange(0, 8)
            self.outline_width.setValue(cfg.burn.get("outline_width", 2))
            form.addRow("描边宽度:", self.outline_width)

            self.margin_v = QSpinBox()
            self.margin_v.setRange(0, 400)
            self.margin_v.setValue(cfg.burn.get("margin_v", 40))
            form.addRow("垂直边距:", self.margin_v)

            self.crf = QSpinBox()
            self.crf.setRange(0, 51)
            self.crf.setValue(cfg.burn.get("crf", 20))
            form.addRow("编码质量(CRF, 越小越清晰):", self.crf)

            self.gen_srt = QCheckBox("生成独立 SRT")
            self.gen_srt.setChecked(cfg.output.get("generate_srt", True))
            self.keep_mid = QCheckBox("保留中间结果")
            self.keep_mid.setChecked(cfg.output.get("keep_intermediates", False))
            out_row = QHBoxLayout()
            out_row.addWidget(self.gen_srt)
            out_row.addWidget(self.keep_mid)
            form.addRow("输出:", out_row)

            wf_row = QHBoxLayout()
            self.wf_engine = QComboBox()
            self.wf_engine.addItems(["edge-tts", "chat-tts", "cosyvoice"])
            self.wf_engine.setCurrentText(cfg.workflow.get("tts_engine", "edge-tts"))
            self.wf_speed = QDoubleSpinBox()
            self.wf_speed.setRange(1.0, 2.5)
            self.wf_speed.setSingleStep(0.01)
            self.wf_speed.setValue(cfg.workflow.get("tts_speed_up_limit", 1.53))
            wf_row.addWidget(QLabel("TTS 引擎:"))
            wf_row.addWidget(self.wf_engine)
            wf_row.addWidget(QLabel("变速上限:"))
            wf_row.addWidget(self.wf_speed)
            self.wf_review = QCheckBox("审校遍")
            self.wf_review.setToolTip(
                "两遍审校：翻译后全文稀疏修订（漏译/术语不一致/翻译腔），"
                "每次翻译多一轮 API 调用")
            self.wf_review.setChecked(cfg.workflow.get("deepseek_review", True))
            wf_row.addWidget(self.wf_review)
            form.addRow("翻译工作流:", wf_row)

            seg_row = QHBoxLayout()
            self.wf_seg_min = QSpinBox()
            self.wf_seg_min.setRange(5, 90)
            self.wf_seg_min.setValue(cfg.workflow.get("segment_min", 15))
            self.wf_seg_min.setSuffix(" s")
            self.wf_seg_max = QSpinBox()
            self.wf_seg_max.setRange(20, 180)
            self.wf_seg_max.setValue(cfg.workflow.get("segment_max", 35))
            self.wf_seg_max.setSuffix(" s")
            seg_row.addWidget(QLabel("分段下限:"))
            seg_row.addWidget(self.wf_seg_min)
            seg_row.addWidget(QLabel("分段上限:"))
            seg_row.addWidget(self.wf_seg_max)
            form.addRow("翻译分段:", seg_row)
            form.addRow(QLabel("（分段时长只影响之后跑的步骤①；变速上限对①②均生效）"),
                        QLabel(""))

            btns = QDialogButtonBox(QDialogButtonBox.Save
                                    | QDialogButtonBox.Cancel)
            btns.accepted.connect(self._save)
            btns.rejected.connect(self.reject)
            lay = QVBoxLayout(self)
            lay.addLayout(form)
            lay.addWidget(btns)

        def apply_to(self) -> AppConfig:
            self.cfg.aligner["primary"] = self.primary.currentText()
            self.cfg.asr["model_size"] = self.asr_size.currentText()
            self.cfg.segment.update({
                "max_chars_per_line": self.chars_per_line.value(),
                "max_lines": self.max_lines.value(),
                "min_duration": self.min_dur.value(),
                "max_duration": self.max_dur.value()})
            self.cfg.burn.update({
                "font": self.font.text(),
                "font_size_ratio": self.font_ratio.value(),
                "primary_color": self.primary_color.text(),
                "outline_color": self.outline_color.text(),
                "outline_width": self.outline_width.value(),
                "margin_v": self.margin_v.value(), "crf": self.crf.value()})
            self.cfg.workflow.update({
                "tts_engine": self.wf_engine.currentText(),
                "tts_speed_up_limit": self.wf_speed.value(),
                "deepseek_review": self.wf_review.isChecked(),
                "segment_min": self.wf_seg_min.value(),
                "segment_max": self.wf_seg_max.value()})
            self.cfg.output.update({
                "generate_srt": self.gen_srt.isChecked(),
                "keep_intermediates": self.keep_mid.isChecked()})
            return self.cfg

        def _save(self):
            if self.wf_seg_min.value() >= self.wf_seg_max.value():
                QMessageBox.warning(
                    self, "分段参数无效",
                    f"分段下限（{self.wf_seg_min.value()}s）必须小于"
                    f"分段上限（{self.wf_seg_max.value()}s）")
                return
            try:
                save_config(self.apply_to(), self.config_path)
            except Exception as ex:  # noqa: BLE001 槽内异常不弹窗=静默丢失
                QMessageBox.critical(
                    self, "保存失败", f"配置写入 {self.config_path} 失败：\n{ex}")
                return
            self.accept()

    return SettingsDialog


SettingsDialog = None


def get_settings_dialog_class():
    global SettingsDialog
    if SettingsDialog is None:
        SettingsDialog = _build_dialog()
    return SettingsDialog
