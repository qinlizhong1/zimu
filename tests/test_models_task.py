from video_translator.models.task import (
    VideoSource, TaskConfig, PipelineState, PipelineStatus,
)


class TestVideoSource:
    def test_local_source(self):
        vs = VideoSource(type="local", path="/tmp/video.mp4")
        assert vs.type == "local"
        assert vs.url is None

    def test_online_source(self):
        vs = VideoSource(type="youtube", url="https://youtube.com/watch?v=abc")
        assert vs.type == "youtube"


class TestTaskConfig:
    def test_defaults(self):
        cfg = TaskConfig()
        assert cfg.asr_model == "large-v3-turbo"
        assert cfg.tts_engine == "cosyvoice"
        assert cfg.segment_min == 15.0

    def test_tts_speed_range(self):
        import pytest
        with pytest.raises(Exception):
            TaskConfig(tts_speed=3.0)


class TestPipelineState:
    def test_initial_state(self):
        state = PipelineState(config=TaskConfig())
        assert state.status == PipelineStatus.IDLE
        assert len(state.task_id) == 12
        assert state.node_versions == {}
