import tempfile
from pathlib import Path
import pytest
from video_translator.services.state_manager import StateManager
from video_translator.models.task import TaskConfig, PipelineStatus
from video_translator.models.segment import RawSegment, SubtitleSegment


@pytest.fixture
def db_path():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp) / "state.db"


@pytest.fixture
async def state_manager(db_path):
    sm = StateManager(db_path)
    await sm.initialize()
    return sm


class TestStateManager:
    async def test_create_and_get_task(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig(asr_model="large-v3"))
        assert len(task_id) == 12
        state = await state_manager.get_task(task_id)
        assert state.status == PipelineStatus.IDLE
        assert state.config.asr_model == "large-v3"

    async def test_update_status(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        await state_manager.update_task_status(task_id, PipelineStatus.TRANSCRIBING)
        state = await state_manager.get_task(task_id)
        assert state.status == PipelineStatus.TRANSCRIBING

    async def test_save_and_get_subtitles(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        segments = [
            SubtitleSegment(index=0, start=0.0, end=15.0, text="Hello"),
            SubtitleSegment(index=1, start=15.0, end=30.0, text="World"),
        ]
        await state_manager.save_subtitles(task_id, segments)
        loaded = await state_manager.get_subtitles(task_id)
        assert len(loaded) == 2
        assert loaded[0].text == "Hello"
        assert loaded[0].duration == 15.0

    async def test_update_single_subtitle(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        segments = [SubtitleSegment(index=0, start=0.0, end=15.0, text="Original")]
        await state_manager.save_subtitles(task_id, segments)
        await state_manager.update_subtitle(task_id, 0, translated_text="Translation", locked=True)
        loaded = await state_manager.get_subtitles(task_id)
        assert loaded[0].translated_text == "Translation"
        assert loaded[0].locked is True
        assert loaded[0].text == "Original"

    async def test_node_versions(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        await state_manager.bump_node_version(task_id, "transcribe")
        await state_manager.bump_node_version(task_id, "transcribe")
        versions = await state_manager.get_node_versions(task_id)
        assert versions["transcribe"] == 2

    async def test_raw_segments_roundtrip(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        raw = [RawSegment(start=0.0, end=2.0, text="Hi", confidence=0.9)]
        await state_manager.save_raw_segments(task_id, raw)
        state = await state_manager.get_task(task_id)
        assert len(state.raw_segments) == 1
        assert state.raw_segments[0].text == "Hi"

    async def test_nonexistent_task(self, state_manager):
        with pytest.raises(KeyError):
            await state_manager.get_task("nonexistent")
