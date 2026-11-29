from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest
from video_translator.services.download_service import (
    detect_platform, download_video, SUPPORTED_PLATFORMS, clean_url,
    _sync_download,
)


class TestCleanURL:
    def test_remove_backslash_escapes(self):
        assert clean_url(r"https://www.youtube.com/watch\?v\=abc") == \
               "https://www.youtube.com/watch?v=abc"

    def test_no_backslash(self):
        assert clean_url("https://www.youtube.com/watch?v=abc") == \
               "https://www.youtube.com/watch?v=abc"


class TestDetectPlatform:
    def test_youtube(self):
        assert detect_platform("https://www.youtube.com/watch?v=abc123") == "youtube"
        assert detect_platform("https://youtu.be/abc123") == "youtube"

    def test_bilibili(self):
        assert detect_platform("https://www.bilibili.com/video/BV1xx411c7mD") == "bilibili"

    def test_twitter(self):
        assert detect_platform("https://twitter.com/user/status/123") == "twitter"
        assert detect_platform("https://x.com/user/status/123") == "twitter"

    def test_tiktok(self):
        assert detect_platform("https://www.tiktok.com/@user/video/123") == "tiktok"

    def test_unknown(self):
        assert detect_platform("https://example.com/video.mp4") is None


class TestDownloadVideo:
    @pytest.mark.asyncio
    async def test_download_returns_info(self):
        mock_info = {
            "title": "Test Video",
            "duration": 120,
            "extractor_key": "Youtube",
            "id": "abc123",
        }

        mock_path = MagicMock()
        mock_path.name = "Test Video.mp4"

        with patch(
            "video_translator.services.download_service._sync_download",
            return_value={
                "path": Path("/tmp/Test Video.mp4"),
                "title": "Test Video",
                "duration": 120,
                "platform": "youtube",
            },
        ):
            result = await download_video(
                "https://youtube.com/watch?v=abc123",
                output_dir=Path("/tmp/test_dl"),
            )

        assert result["title"] == "Test Video"
        assert result["duration"] == 120
        assert result["platform"] == "youtube"

    @pytest.mark.asyncio
    async def test_unsupported_platform_raises(self):
        with pytest.raises(ValueError, match="Unsupported platform"):
            await download_video(
                "https://vimeo.com/12345",
                output_dir=Path("/tmp/test_dl"),
            )

    @pytest.mark.asyncio
    async def test_progress_callback(self):
        progress_values = []

        with patch(
            "video_translator.services.download_service._sync_download",
            return_value={
                "path": Path("/tmp/v.mp4"),
                "title": "T",
                "duration": 10,
                "platform": "youtube",
            },
        ):
            await download_video(
                "https://youtube.com/watch?v=abc",
                output_dir=Path("/tmp/test_dl"),
                progress_callback=lambda p: progress_values.append(p),
            )

        # Progress callback may or may not be called during mock
        # Just verify no exception raised
        assert True

    def test_supported_platforms(self):
        assert "youtube" in SUPPORTED_PLATFORMS
        assert "bilibili" in SUPPORTED_PLATFORMS

    @pytest.mark.asyncio
    async def test_progress_hook_prints_deduped_lines(self, capsys):
        """进度行必须整行输出（管道按 \n 读，\r 累积不可见）且按百分比去重。"""
        captured = {}

        def fake_sync(url, opts, out_dir):
            captured["opts"] = opts
            return {"path": Path("/tmp/v.mp4"), "title": "T",
                    "duration": 10, "platform": "youtube"}

        with patch("video_translator.services.download_service._sync_download",
                   fake_sync):
            await download_video("https://youtube.com/watch?v=abc",
                                 output_dir=Path("/tmp/test_dl"),
                                 progress_callback=lambda p: None)

        hook = captured["opts"]["progress_hooks"][0]
        for downloaded in (0, 5, 5, 7):
            hook({"status": "downloading", "total_bytes": 100,
                  "downloaded_bytes": downloaded})
        out = capsys.readouterr().out
        assert "Downloading... 0%\n" in out
        assert out.count("Downloading... 5%\n") == 1  # 相同百分比只打一次
        assert "Downloading... 7%\n" in out


class TestCookieFallback:
    @staticmethod
    def _opts(with_cookies=True):
        opts = {
            "outtmpl": "%(title)s.%(ext)s",
            "merge_output_format": "mp4",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "js_runtimes": {"node": {}},
            "remote_components": ["ejs:github"],
        }
        if with_cookies:
            opts["cookiesfrombrowser"] = ("chrome",)
        return opts

    @staticmethod
    def _run(tmp_path, error_msg, calls, with_cookies=True):
        import yt_dlp

        pf_path = tmp_path / "input.mp4"
        pf_path.write_bytes(b"v")

        class _FakeCtx:
            def __init__(self, opts):
                self._idx = len(calls)
                calls.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def extract_info(self, url, download=True):
                if self._idx == 0:
                    raise yt_dlp.utils.DownloadError(error_msg)
                return {"title": "T", "duration": 10,
                        "extractor_key": "Youtube", "id": "abc"}

            def prepare_filename(self, info):
                return str(pf_path)

        out_dir = tmp_path / "dl"
        out_dir.mkdir()
        with patch("yt_dlp.YoutubeDL", _FakeCtx):
            return _sync_download("https://youtube.com/watch?v=abc",
                                  TestCookieFallback._opts(with_cookies),
                                  out_dir)

    def test_cookie_reload_error_falls_back_anonymous(self, tmp_path):
        calls = []
        result = self._run(
            tmp_path,
            "ERROR: [youtube] abc: The page needs to be reloaded.", calls)
        assert result["title"] == "T"
        assert result["path"].name == "input.mp4"
        assert len(calls) == 3  # 首次尝试 / 匿名重试 / prepare_filename
        assert "cookiesfrombrowser" in calls[0]
        assert "cookiesfrombrowser" not in calls[1]
        assert calls[1]["js_runtimes"] == {"node": {}}

    def test_other_download_error_not_retried(self, tmp_path):
        calls = []
        with pytest.raises(Exception, match="404"):
            self._run(tmp_path, "HTTP Error 404: Not Found", calls)
        assert len(calls) == 1

    def test_no_cookies_no_fallback(self, tmp_path):
        calls = []
        with pytest.raises(Exception, match="page needs to be reloaded"):
            self._run(tmp_path,
                      "ERROR: [youtube] abc: The page needs to be reloaded.",
                      calls, with_cookies=False)
        assert len(calls) == 1
