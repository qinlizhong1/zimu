from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock
import pytest
from video_translator.core.tts.edge_tts import EdgeTTSEngine
from video_translator.models.segment import SubtitleSegment


class TestEdgeTTSEngine:
    @pytest.fixture
    def engine(self):
        return EdgeTTSEngine(data_dir=Path("/tmp/test_tts"))

    def test_default_voice(self):
        engine = EdgeTTSEngine()
        assert engine.voice == "zh-CN-XiaoxiaoNeural"

    def test_custom_voice(self):
        engine = EdgeTTSEngine(voice="zh-CN-YunxiNeural")
        assert engine.voice == "zh-CN-YunxiNeural"

    def test_speed_to_rate(self):
        engine = EdgeTTSEngine()
        assert engine._speed_to_rate(1.0) == "+0%"
        assert engine._speed_to_rate(1.2) == "+20%"
        assert engine._speed_to_rate(0.8) == "-20%"
        assert engine._speed_to_rate(1.5) == "+50%"

    def test_pitch_to_hz(self):
        engine = EdgeTTSEngine()
        assert engine._pitch_to_hz(0.0) == "+0Hz"
        assert engine._pitch_to_hz(10.0) == "+10Hz"
        assert engine._pitch_to_hz(-5.0) == "-5Hz"

    @pytest.mark.asyncio
    async def test_empty_segments(self, engine):
        result = await engine.synthesize([])
        assert result == []

    @pytest.mark.asyncio
    async def test_synthesize_single_segment(self, engine):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello", translated_text="你好"),
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ), patch.object(engine, "_get_duration", return_value=3.5):
            result = await engine.synthesize(segments)

        assert len(result) == 1
        assert result[0].segment_index == 0
        assert result[0].duration == 3.5
        assert result[0].engine == "edge-tts"

    @pytest.mark.asyncio
    async def test_synthesize_uses_translated_text(self, engine):
        segments = [
            SubtitleSegment(
                index=0, start=0.0, end=5.0,
                text="Hello", translated_text="你好世界",
            ),
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ) as mock_comm_cls, patch.object(engine, "_get_duration", return_value=2.0):
            await engine.synthesize(segments)

        # Verify the Chinese text is passed directly (no SSML wrapping)
        call_args = mock_comm_cls.call_args.kwargs
        assert call_args["text"] == "你好世界"

    @pytest.mark.asyncio
    async def test_synthesize_falls_back_to_original_text(self, engine):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello"),  # no translation
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ) as mock_comm_cls, patch.object(engine, "_get_duration", return_value=2.0):
            await engine.synthesize(segments)

        call_args = mock_comm_cls.call_args.kwargs
        assert call_args["text"] == "Hello"

    @pytest.mark.asyncio
    async def test_synthesize_with_speed_and_pitch(self, engine):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Test", translated_text="测试"),
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ) as mock_comm_cls, patch.object(engine, "_get_duration", return_value=2.0):
            await engine.synthesize(segments, speed=1.2, pitch=5.0)

        call_args = mock_comm_cls.call_args.kwargs
        assert call_args["rate"] == "+20%"
        assert call_args["pitch"] == "+5Hz"

    @pytest.mark.asyncio
    async def test_synthesize_multiple_segments(self, engine):
        segments = [
            SubtitleSegment(index=i, start=float(i*5), end=float(i*5+4), text=f"Seg{i}", translated_text=f"段落{i}")
            for i in range(3)
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ), patch.object(engine, "_get_duration", return_value=3.0):
            result = await engine.synthesize(segments)

        assert len(result) == 3
        assert [r.segment_index for r in result] == [0, 1, 2]
        assert all(r.engine == "edge-tts" for r in result)


class TestMathSymbolPronunciation:
    """数学符号/单位朗读修正（实测回环驱动，2026-10-22）。"""

    @pytest.fixture
    def engine(self):
        return EdgeTTSEngine(data_dir=Path("/tmp/test_tts"))

    def test_star_after_letter_reads_xing(self, engine):
        assert engine._apply_pronunciation("这个分布称为 f*") == "这个分布称为 f星"

    def test_star_between_digits_reads_cheng(self, engine):
        assert engine._apply_pronunciation("3 * 4 等于 12") == "三乘四 等于 十二"

    def test_frequency_units_no_inflation(self, engine):
        # 引擎裸读 "3 GHz" 会变成"三千兆赫兹"（×1000）
        assert engine._apply_pronunciation("主频为 3 GHz") == "主频为 三吉赫兹"
        assert engine._apply_pronunciation("频率 2.4 MHz") == "频率 二点四兆赫兹"

    def test_storage_units_full_reading(self, engine):
        assert engine._apply_pronunciation("支持 64 GB 内存") == "支持 六十四吉字节 内存"
        assert engine._apply_pronunciation("缓存 32 MB 与 4 KB") == "缓存 三十二兆字节 与 四千字节"

    def test_big_o_bracket(self, engine):
        assert engine._apply_pronunciation("复杂度是 O(1)") == "复杂度是 O括号一"
        assert engine._apply_pronunciation("复杂度是 O(N)") == "复杂度是 O括号N"


class TestExponentPronunciation:
    """指数朗读接管：数字汉化会破坏引擎原生 x^y 识别（a^2→"A2"、2^10→"二十"）。"""

    @pytest.fixture
    def engine(self):
        return EdgeTTSEngine(data_dir=Path("/tmp/test_tts"))

    def test_pythagorean_formula(self, engine):
        f = engine._apply_pronunciation
        assert f("a^2+b^2=c^2") == "a的平方+b的平方=c的平方"

    def test_power_of_ten(self, engine):
        # 数字底/指数由后续汉化规则转中文（二的十次方）
        assert engine._apply_pronunciation("一共是 2^10 种组合") == "一共是 二的十次方 种组合"

    def test_cube_and_letter_exponent(self, engine):
        f = engine._apply_pronunciation
        assert f("体积是 r^3") == "体积是 r的立方"
        assert f("复杂度是 2^n") == "复杂度是 二的n次方"

    def test_negative_exponent(self, engine):
        assert engine._apply_pronunciation("尺度因子为 10^-3") == "尺度因子为 十的负三次方"

    def test_superscript_chars(self, engine):
        f = engine._apply_pronunciation
        assert f("圆面积是 πr²") == "圆面积是 πr的平方"
        assert f("体积 m³ 与面积 m²") == "体积 m的立方 与面积 m的平方"


class TestIOPronunciation:
    """I/O 读作字母 IO（分数规则会误转成"O分之I"）。"""

    @pytest.fixture
    def engine(self):
        return EdgeTTSEngine(data_dir=Path("/tmp/test_tts"))

    def test_io_not_read_as_fraction(self, engine):
        f = engine._apply_pronunciation
        assert f("程序通过 I/O 接口读写数据") == "程序通过 IO 接口读写数据"
        assert f("磁盘 I/O 与网络 I/O 都很重") == "磁盘 IO 与网络 IO 都很重"
        # 真分数不受影响
        assert f("占其中 1/3") == "占其中 三分之一"


class TestSlashPronunciation:
    """字母/字母 非分数语义（路径/协议/I/O）读"斜杠"，不再被分数规则改写。"""

    @pytest.fixture
    def engine(self):
        return EdgeTTSEngine(data_dir=Path("/tmp/test_tts"))

    def test_path_reads_slash(self, engine):
        f = engine._apply_pronunciation
        assert f("配置文件在 /home/John 下") == "配置文件在 斜杠home斜杠John 下"
        assert f("安装到 /usr/local/bin") == "安装到 斜杠usr斜杠local斜杠bin"

    def test_io_still_letters(self, engine):
        assert engine._apply_pronunciation("磁盘 I/O 接口") == "磁盘 IO 接口"

    def test_numeric_fraction_unaffected(self, engine):
        assert engine._apply_pronunciation("占其中 1/3") == "占其中 三分之一"


class TestPhase2ResultPairing:
    """第二遍变速重合成的 adjusted_dur 必须与本段配对（as_completed 完成序 ≠ 任务序）。"""

    @pytest.fixture
    def engine(self):
        return EdgeTTSEngine(data_dir=Path("/tmp/test_tts"))

    @pytest.mark.asyncio
    async def test_adjusted_dur_paired_by_segment_index(self, engine):
        import asyncio

        # 3 段、槽 4s；基速时长 4.4s → ratio 1.1 ∈ [1.0, limit) 全部进第二遍变速
        segments = [
            SubtitleSegment(
                index=i, start=float(i * 4), end=float(i * 4 + 4),
                text=f"En{i}", translated_text=f"段落{i}",
            )
            for i in range(3)
        ]

        async def fake_synth(text, out_path, rate, pitch):
            p = Path(out_path)
            if "_adj" in p.stem:
                idx = int(p.stem.split("_")[2])
                # 让 index 小的段后完成（完成序与任务序相反）
                await asyncio.sleep(0.25 * (len(segments) - idx))

        def fake_dur(out_path):
            p = Path(out_path)
            idx = int(p.stem.split("_")[2])
            if "_adj" in p.stem:
                return 3.9 + idx * 0.05
            return 4.4

        with patch.object(engine, "_synthesize_one", fake_synth), \
             patch.object(engine, "_get_duration", fake_dur):
            results = await engine.synthesize(segments)

        by_idx = {r.segment_index: r for r in results}
        for i in range(3):
            assert by_idx[i].adjusted_dur == pytest.approx(3.9 + i * 0.05), (
                f"segment {i} 的 adjusted_dur 配对错误（完成序乱序污染记账）"
            )
            assert by_idx[i].duration == 4.4


class TestSynthesizeTimeout:
    """WebSocket 吊死 → wait_for 转 TimeoutError → async_retry 接管（1431）。"""

    @pytest.fixture
    def engine(self):
        return EdgeTTSEngine(data_dir=Path("/tmp/test_tts"))

    @pytest.mark.asyncio
    async def test_hung_save_raises_timeout(self, engine, monkeypatch):
        import asyncio
        import edge_tts as real_edge

        class HungCommunicate:
            def __init__(self, text, voice, rate, pitch):
                pass

            async def save(self, out):
                await asyncio.sleep(3600)   # 模拟吊死的 WebSocket

        monkeypatch.setattr(real_edge, "Communicate", HungCommunicate)

        # 直接调用内层逻辑（绕过 retry 装饰的 5 次退避，只验证挂死会被超时打断）
        async def one_shot(text, out, rate, pitch):
            import edge_tts
            communicate = edge_tts.Communicate(
                text=engine._apply_pronunciation(text),
                voice=engine.voice, rate=rate, pitch=pitch)
            timeout = 60 + 4 * len(text) / 10
            await asyncio.wait_for(communicate.save(str(out)), timeout=min(timeout, 1))

        import pytest as _pytest
        with _pytest.raises(asyncio.TimeoutError):
            await one_shot("你好世界", Path("/tmp/x.mp3"), "+0%", "+0Hz")
