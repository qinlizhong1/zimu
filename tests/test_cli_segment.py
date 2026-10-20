"""CLI --segment-min/--segment-max flags override segment duration config."""
from video_translator.app.main import build_parser, main_cli


def test_segment_flags_override_config(capsys, tmp_path):
    args = build_parser().parse_args(
        ["--segment-min", "80", "--segment-max", "100", "-o", str(tmp_path)]
    )
    main_cli(args)
    assert "Segment: 80.0-100.0s" in capsys.readouterr().out


def test_segment_defaults_to_config(capsys, tmp_path):
    args = build_parser().parse_args(["-o", str(tmp_path)])
    main_cli(args)
    assert "Segment: 15.0-35.0s" in capsys.readouterr().out
