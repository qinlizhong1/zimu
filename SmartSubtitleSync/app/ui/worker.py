"""后台管线 Worker：QThread 包装 TaskManager，信号转发到 UI（spec §12）。"""
import threading

from PySide6.QtCore import QThread, Signal

from app.core.task_manager import STAGE_ORDER, TaskInputs, TaskManager


class PipelineWorker(QThread):
    stage_changed = Signal(str)
    progress = Signal(float)
    log = Signal(str)
    finished = Signal(object)   # TaskResult
    failed = Signal(str)

    def __init__(self, inputs: TaskInputs, manager_factory=None, parent=None):
        super().__init__(parent)
        self._inputs = inputs
        self._factory = manager_factory or (lambda i: TaskManager(i))
        self.cancel_event = threading.Event()
        self._last_stage = None

    def cancel(self):
        self.cancel_event.set()

    def _on_progress(self, frac: float):
        self.progress.emit(frac)
        idx = min(int(frac * len(STAGE_ORDER)), len(STAGE_ORDER) - 1)
        stage = STAGE_ORDER[idx]
        if stage != self._last_stage:
            self._last_stage = stage
            self.stage_changed.emit(stage)
            self.log.emit(f"阶段: {stage}")

    def run(self):
        try:
            mgr = self._factory(self._inputs)
            res = mgr.run(progress=self._on_progress,
                          cancel=self.cancel_event)
        except Exception as ex:  # UI 层不得因管线异常崩溃
            self.failed.emit(f"任务异常: {ex}")
            return
        if res.ok:
            self.log.emit(f"完成: {res.message}")
            self.finished.emit(res)
        else:
            self.failed.emit(f"{res.stage.value}: {res.message}")
