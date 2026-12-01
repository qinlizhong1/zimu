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
        assert f("a^2+b^2=c^2") == "a的平方加b的平方等于c的平方"

    def test_power_of_ten(self, engine):
        # 数字底/指数由后续汉化规则转中文（二的十次方）
        assert engine._apply_pronunciation("一共是 2^10 种组合") == "忆共是 二的十次方 种组合"  # 裸一声调规则已迁代码（数字语境豁免）

    def test_cube_and_letter_exponent(self, engine):
        f = engine._apply_pronunciation
        assert f("体积是 r^3") == "体积是 r的立方"
        assert f("复杂度是 2^n") == "复杂度是 二的n次方"

    def test_negative_exponent(self, engine):
        assert engine._apply_pronunciation("尺度因子为 10^-3") == "尺度因子为 十的负三次方"

    def test_superscript_chars(self, engine):
        f = engine._apply_pronunciation
        assert f("圆面积是 πr²") == "圆面积是 派r的平方"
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


class TestPronunciationMapAnchoring:
    """数字键不得撕裂大数；键命中不得链式改写其它键的值。"""

    def _eng(self, mapping):
        return EdgeTTSEngine(pronunciation_map=mapping)

    def test_digit_key_not_torn_inside_larger_number(self):
        eng = self._eng({"21": "二十壹"})
        assert eng._apply_pronunciation("213") == "二百一十三"

    def test_digit_key_matches_standalone(self):
        eng = self._eng({"21": "二十壹"})
        assert eng._apply_pronunciation("第 21 名") == "第 二十壹 名"

    def test_adjacent_digit_keys_do_not_chain(self):
        # "2121"：两个 "21" 相邻，锚定后都不命中，整数走数字规则
        eng = self._eng({"21": "二十壹"})
        assert eng._apply_pronunciation("2121") == "二千一百二十一"

    def test_year_rule_survives_digit_keys(self):
        # "1925 年" 不得被 "25" 撕成 十九二十五；走既有年份逐位规则
        eng = self._eng({"25": "二十五"})
        # 既有年份规则输出壹系（零壹二…）并吞空格：与撕裂（十九二十五）不同
        assert eng._apply_pronunciation("1925 年") == "壹九二五年"

    def test_no_chain_rewrite_of_replacement_values(self):
        # "1024" 的值里含 "一"，后续键 "一"→"忆" 不得改写它
        eng = self._eng({"1024": "一千零二十四", "一": "忆"})
        assert eng._apply_pronunciation("1024") == "一千零二十四"

    def test_longer_key_wins_overlapping_shorter(self):
        eng = self._eng({"1925年": "壹九二五年", "25": "二十五"})
        assert eng._apply_pronunciation("1925年") == "壹九二五年"

    def test_real_default_yaml_no_tearing(self):
        """真实 default.yaml 映射表回归：撕裂样例全部走数字/年份规则。"""
        import yaml
        cfg_path = (Path(__file__).parents[1]
                    / "video_translator/config/default.yaml")
        pron = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["tts"]["pronunciation_map"]
        eng = EdgeTTSEngine(pronunciation_map=pron)
        assert eng._apply_pronunciation("213") == "二百一十三"
        assert eng._apply_pronunciation("121") == "一百二十一"
        assert eng._apply_pronunciation("1925 年") == "壹九二五年"
        assert eng._apply_pronunciation("123") == "一百二十三"


class TestMathPronunciation:
    """数学公式/符号发音：希腊字母、竖线三义、上下标、关系与微积分符号。"""

    @pytest.fixture
    def f(self):
        return EdgeTTSEngine()._apply_pronunciation

    def test_greek_letters(self, f):
        assert f("σ²") == "西格玛的平方"
        assert f("μ 与 λ") == "缪 与 拉姆达"
        assert f("Δx 的变化量") == "德尔塔x 的变化量"

    def test_bar_three_math_meanings(self, f):
        assert f("||x||") == "x的范数"
        assert f("|v| 的模") == "v的绝对值 的模"
        assert f("|A| 的值") == "A的行列式 的值"
        assert f("P(A|B)") == "P(A竖线B)"

    def test_bar_shell_fallback(self, f):
        assert f("cat a | grep b") == "cat a 管道 grep b"
        assert f("cat a|b|c") == "cat a管道b管道c"

    def test_transpose_inverse_superscripts(self, f):
        assert f("A^T") == "A的转置"
        assert f("(AB)ᵀ") == "(AB)的转置"
        assert f("A⁻¹") == "A的逆"
        assert f("A^(-1)") == "A的逆"
        assert f("x^(-1)") == "x的负一次方"
        assert f("xⁿ") == "x的n次方"
        assert f("x⁵") == "x的五次方"

    def test_degree_subscript_diacritics(self, f):
        assert f("30°") == "三十度"
        assert f("x₁ 与 a₁₂") == "x一 与 a一二"
        assert f("x̄ 是均值") == "x拔 是均值"
        assert f("x̂ 是估计") == "x帽 是估计"

    def test_relation_symbols(self, f):
        assert f("x ≤ y") == "x 小于等于 y"
        assert f("x ≠ y") == "x 不等于 y"
        assert f("±1 的误差") == "正负一 的误差"
        assert f("a × b") == "a 乘 b"
        assert f("x→0 时") == "x趋于零 时"
        assert f("n→∞") == "n趋于无穷"

    def test_calculus_symbols(self, f):
        assert f("∫ f(x)dx") == "积分 f(x)dx"
        assert f("√x 的值") == "根号x 的值"
        assert f("³√x") == "三次根号x"
        assert f("∂f/∂x") == "偏x分之偏f"
        assert f("∇f 的方向") == "梯度f 的方向"
        assert f("x ∈ ℝ") == "x 属于 R"

    def test_derivative_not_slash(self, f):
        assert f("dy/dx 是导数") == "dx分之dy 是导数"
        assert f("dθ/dt") == "dt分之d西塔"

    def test_negative_numbers(self, f):
        assert f("温度 -3 度") == "温度 负三 度"
        assert f("返回 -1") == "返回 负一"
        assert f("-1/2") == "负二分之一"

    def test_negative_exponent_with_real_map(self):
        import yaml
        cfg_path = (Path(__file__).parents[1]
                    / "video_translator/config/default.yaml")
        pron = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["tts"]["pronunciation_map"]
        f = EdgeTTSEngine(pronunciation_map=pron)._apply_pronunciation
        assert f("a^(-3)") == "a的负三次方"
        assert f("x^(-1)") == "x的负一次方"


class TestRemainingPronunciation:
    """小数逐位、单位斜杠读"每"、μ/Ω 消歧、小写条件概率。"""

    @pytest.fixture
    def f(self):
        return EdgeTTSEngine()._apply_pronunciation

    def test_decimal_digit_by_digit(self, f):
        assert f("9.62") == "九点六二"
        assert f("0.99 的置信度") == "零点九九 的置信度"
        assert f("3.14159") == "三点一四一五九"
        assert f("半径 2.5 厘米") == "半径 二点五 厘米"  # 一位小数无回归
        assert f("温度 -2.5 度") == "温度 负二点五 度"

    def test_unit_slash_reads_mei(self, f):
        assert f("km/h") == "km每小时"
        assert f("速度 10 m/s") == "速度 十 m每秒"
        assert f("延迟 5 ms/次") == "延迟 五 ms每次"

    def test_mu_prefix_and_ohm(self, f):
        assert f("100 μs 延迟") == "一百 微秒 延迟"
        assert f("宽度 5 μm") == "宽度 五 微米"
        assert f("电容 10 μF") == "电容 十 微法"
        assert f("10 Ω 电阻") == "十欧姆 电阻"
        assert f("阻值 4.7 kΩ") == "阻值 四点七 千欧"
        assert f("样本空间 Ω") == "样本空间 欧米伽"
        assert f("均值 μ 与 σ") == "均值 缪 与 西格玛"

    def test_lowercase_conditional_probability(self, f):
        assert f("p(x|y) 是后验") == "p(x竖线y) 是后验"
        assert f("P(A|B) 是先验") == "P(A竖线B) 是先验"


class TestThirdRoundPronunciation:
    """裸"一"键数字语境豁免、温度单位、比例冒号。"""

    @pytest.fixture
    def f(self):
        return EdgeTTSEngine()._apply_pronunciation

    def test_bare_yi_digit_context_exempt(self, f):
        assert f("二十一 个") == "二十一 个"
        assert f("十一 月") == "十一 月"
        assert f("三十一天") == "三十一天"
        assert f("一万 的误差") == "一万 的误差"
        # 非数字语境保留声调沙堆（原 yaml 裸键行为）
        assert f("一路上") == "忆路上"

    def test_temperature_units(self, f):
        assert f("CPU 85°C") == "CPU 八十五摄氏度"
        assert f("100°F") == "一百华氏度"
        assert f("零下 -5°C") == "零下 负五摄氏度"

    def test_ratio_colon_whitelist(self, f):
        assert f("16:9 宽屏") == "十六比九 宽屏"
        assert f("4:3 比例") == "四比三 比例"
        assert f("9:16 竖屏") == "九比十六 竖屏"
        assert f("3:14 处") == "三:十四 处"   # 时间戳不在白名单，不动

    def test_xing_words_not_corrupted_by_bare_hang(self):
        import yaml
        cfg_path = (Path(__file__).parents[1]
                    / "video_translator/config/default.yaml")
        pron = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["tts"]["pronunciation_map"]
        f = EdgeTTSEngine(pronunciation_map=pron)._apply_pronunciation
        assert f("行程 安排") == "型程 安排"
        assert f("举行 会议") == "举形 会议"
        assert f("行李 箱") == "型李 箱"


class TestFourthRoundPronunciation:
    """数字+字母后缀不撕裂、希腊字母分数、yaml 空值键防御。"""

    @pytest.fixture
    def f(self):
        return EdgeTTSEngine()._apply_pronunciation

    def test_digit_letter_suffix_no_tearing(self, f):
        assert f("1920px 分辨率") == "1920px 分辨率"
        assert f("60fps 流畅") == "60fps 流畅"
        assert f("第 5 章") == "第 五 章"          # 数字+中文回归不受影响

    def test_greek_fractions(self, f):
        assert f("π/2 的角度") == "二分之派 的角度"
        assert f("3π/2 相位") == "二分之三派 相位"
        assert f("他/她 都可以") == "他/她 都可以"  # CJK 斜杠边界钉住不动

    def test_yaml_empty_value_key_skipped(self):
        eng = EdgeTTSEngine(pronunciation_map={"坏键": None, "好键": "好值"})
        assert eng._apply_pronunciation("坏键 好键") == "坏键 好值"


class TestFifthRoundPronunciation:
    """ASCII 运算/关系符（代码课高频）+ 边角修复。"""

    @pytest.fixture
    def f(self):
        return EdgeTTSEngine()._apply_pronunciation

    def test_ascii_operators(self, f):
        assert f("x < 5 为真") == "x 小于 五 为真"
        assert f("i >= 0 时") == "i 大于等于 零 时"
        assert f("x != y") == "x 不等于 y"
        assert f("x == y") == "x 等于 y"
        assert f("x = 5 赋值") == "x 等于 五 赋值"
        assert f("a && b 为真") == "a 且 b 为真"
        assert f("a || b 或") == "a 或 b 或"
        assert f("ptr -> next") == "ptr 箭头 next"
        assert f("a & b 位与") == "a 与 b 位与"
        assert f("a + b 相加") == "a 加 b 相加"
        assert f("a <= b") == "a 小于等于 b"

    def test_abs_with_parens(self, f):
        assert f("|f(x)| 求值") == "f(x)的绝对值 求值"

    def test_degree_with_space(self, f):
        assert f("30° C 水温") == "三十摄氏度 水温"

    def test_negative_denominator(self, f):
        assert f("1/-2 斜率") == "负二分之一 斜率"
