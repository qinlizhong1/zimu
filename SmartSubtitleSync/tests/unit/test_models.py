from app.models.alignment import (
    AlignmentResult,
    Anomaly,
    CharSpan,
    MappingUnit,
    RawScore,
    RemovedChar,
)
from app.models.subtitle import EditRecord, SubtitleCue
from app.models.task import Stage, TaskResult


def test_raw_score_carries_engine_and_type():
    rs = RawScore(engine="mms_ctc", score_type="ctc_seg_avg_logprob",
                  value=-0.68, context={"window": 8000})
    assert rs.engine == "mms_ctc" and rs.score_type == "ctc_seg_avg_logprob"
    assert rs.context == {"window": 8000}


def test_char_span_defaults():
    cs = CharSpan(orig_start=3, orig_end=5, t0=1.0, t1=1.2, method="mms_ctc")
    assert cs.raw_score is None and cs.estimated is False
    assert cs.estimate_strategy is None and cs.needs_review is False
    assert cs.review_reason is None


def test_char_span_unaligned_allows_none_times():
    cs = CharSpan(orig_start=0, orig_end=2, t0=None, t1=None, method="whisper_dp",
                  needs_review=True, review_reason="no_match")
    assert cs.t0 is None and cs.needs_review


def test_mapping_unit_kinds():
    kinds = {"one_to_one", "one_to_many", "many_to_one", "many_to_many", "unmappable"}
    for k in kinds:
        mu = MappingUnit(orig_start=0, orig_end=1, next_start=0, next_end=1, kind=k)
        assert mu.kind == k


def test_removed_char_records_reason():
    rc = RemovedChar(orig_start=7, orig_end=8, reason="whitespace")
    assert rc.reason == "whitespace"


def test_anomaly_categories():
    for cat in ["script_unmatched", "audio_extra", "suspected_asr_error", "unknown"]:
        a = Anomaly(category=cat, t_range=None, orig_range=(0, 1),
                    context_before="", context_after="", engine="mms_ctc",
                    reason="test", evidence="test")
        assert a.category == cat


def test_alignment_result_holds_all_sections():
    ar = AlignmentResult(spans=[], engine="mms_ctc", status="PRIMARY_OK",
                         quality={"ratio_coverage": 0.9}, anomalies=[], meta={})
    assert ar.status == "PRIMARY_OK" and ar.quality["ratio_coverage"] == 0.9


def test_subtitle_cue_defaults_and_positional_order():
    cue = SubtitleCue(1, 0.0, 2.0, ["大家好"], "大家好", (0, 3), 0.8, 0.0, False)
    assert cue.index == 1 and cue.start == 0.0 and cue.end == 2.0
    assert cue.original_text == "大家好" and cue.source_span == (0, 3)
    assert cue.edited_by_user is False


def test_edit_record_fields():
    er = EditRecord(cue_id=3, kind="text", before="旧", after="新", at="2026-10-18T03:00:00")
    assert (er.cue_id, er.kind, er.before, er.after) == (3, "text", "旧", "新")


def test_stage_enum_complete():
    names = {s.name for s in Stage}
    assert names == {"PROBE", "EXTRACT", "ALIGN", "SEGMENT", "SRT", "BURN",
                     "VERIFY", "DONE", "FAILED", "CANCELLED"}


def test_task_result_fields():
    tr = TaskResult(ok=True, stage=Stage.DONE, message="done", outputs={})
    assert tr.ok and tr.stage == Stage.DONE
