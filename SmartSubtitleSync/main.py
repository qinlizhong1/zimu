# -*- coding: utf-8 -*-
"""SmartSubtitleSync 入口：PySide6 主窗口。"""
import sys

from PySide6.QtWidgets import QApplication


def main() -> int:
    app = QApplication(sys.argv)
    from app.ui.main_window import MainWindow
    win = MainWindow()
    win.resize(760, 560)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
