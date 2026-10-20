# -*- coding: utf-8 -*-
"""SmartSubtitleSync 入口：视频工作台（两入口：翻译工作流 / 讲稿对齐）。"""
import sys

from PySide6.QtWidgets import QApplication


def main() -> int:
    app = QApplication(sys.argv)
    from app.ui.workflow_window import WorkflowWindow
    win = WorkflowWindow()
    win.resize(920, 600)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
