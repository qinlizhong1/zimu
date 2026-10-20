from video_translator.models.segment import RawSegment, SubtitleSegment
from video_translator.models.audio import MergeAction
from pydantic import BaseModel


class OptimizeResult(BaseModel):
    segments: list[SubtitleSegment]
    merge_log: list[MergeAction]


class SegmentOptimizer:
    def __init__(
        self,
        min_duration: float = 15.0,
        max_duration: float = 35.0,
        semantic_split_chars: str = ".!?\n",
        min_silence_gap: float = 0.3,
    ) -> None:
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.semantic_split_chars = set(semantic_split_chars)
        self.min_silence_gap = min_silence_gap

    def optimize(
        self,
        raw_segments: list[RawSegment],
        silence_intervals: list[tuple[float, float]] | None = None,
    ) -> OptimizeResult:
        if not raw_segments:
            return OptimizeResult(segments=[], merge_log=[])

        merge_log: list[MergeAction] = []

        # Phase 1: Greedy merge
        groups: list[list[RawSegment]] = []
        current: list[RawSegment] = []
        current_dur = 0.0
        for seg in raw_segments:
            seg_dur = seg.end - seg.start
            if current_dur + seg_dur <= self.max_duration:
                current.append(seg)
                current_dur += seg_dur
            else:
                if current:
                    groups.append(current)
                current = [seg]
                current_dur = seg_dur
        if current:
            groups.append(current)

        for g_idx, group in enumerate(groups):
            indices = [raw_segments.index(s) for s in group]
            dur = sum(s.end - s.start for s in group)
            merge_log.append(MergeAction(
                action="merge",
                input_indices=indices,
                output_index=g_idx,
                reason=f"merged {indices} → group duration {dur:.1f}s",
            ))

        # Phase 2: Split oversized groups
        final_groups: list[list[RawSegment]] = []
        for g_idx, group in enumerate(groups):
            dur = sum(s.end - s.start for s in group)
            if dur > self.max_duration:
                sub = self._split_group(group, silence_intervals)
                merged_dur = sum(sum(s.end - s.start for s in sg) for sg in sub)
                final_groups.extend(sub)
                merge_log.append(MergeAction(
                    action="split",
                    input_indices=[raw_segments.index(s) for s in group],
                    output_index=len(final_groups) - len(sub),
                    reason=f"split group of {dur:.1f}s into {len(sub)} sub-groups (total {merged_dur:.1f}s)",
                ))
            else:
                final_groups.append(group)

        # Phase 3: Adjust short groups (borrow from neighbor)
        adjusted = self._adjust_short_groups(final_groups, merge_log)

        # Build output
        segments = []
        for idx, group in enumerate(adjusted):
            text = " ".join(s.text for s in group)
            segments.append(SubtitleSegment(
                index=idx,
                start=group[0].start,
                end=group[-1].end,
                text=text.strip(),
                confidence=min(s.confidence for s in group),
            ))

        return OptimizeResult(segments=segments, merge_log=merge_log)

    def _split_group(
        self, group: list[RawSegment], silence_intervals: list[tuple[float, float]] | None,
    ) -> list[list[RawSegment]]:
        """Split oversized group at sentence-ending boundaries, never mid-sentence."""
        sub_groups: list[list[RawSegment]] = []
        current: list[RawSegment] = []
        current_dur = 0.0
        hard_max = self.max_duration * 1.5

        for seg in group:
            seg_dur = seg.end - seg.start
            if current_dur + seg_dur > self.max_duration and current:
                split_idx = self._find_split_point(current)
                if split_idx > 0:
                    sub_groups.append(current[:split_idx])
                    current = current[split_idx:] + [seg]
                    current_dur = sum(s.end - s.start for s in current)
                elif current_dur + seg_dur <= hard_max:
                    # No good split found — keep going until next sentence boundary
                    current.append(seg)
                    current_dur += seg_dur
                else:
                    # Forced split at hard limit with comma/space fallback
                    split_idx = self._find_split_point(current, weak=True)
                    if split_idx > 0:
                        sub_groups.append(current[:split_idx])
                        current = current[split_idx:] + [seg]
                    else:
                        sub_groups.append(current)
                        current = [seg]
                    current_dur = sum(s.end - s.start for s in current)
            else:
                current.append(seg)
                current_dur += seg_dur
        if current:
            sub_groups.append(current)
        return sub_groups or [group]

    def _find_split_point(self, segments: list[RawSegment], weak: bool = False) -> int:
        """Return the best index to split AFTER.
        Prefers sentence-ending punctuation; weak mode also accepts commas/semicolons.
        """
        sentence_ends = {".", "!", "?", "。", "！", "？"}
        weak_ends = sentence_ends | {",", ";", ":", "，", "；", "：", "—"}
        chars = weak_ends if weak else sentence_ends

        best = -1
        for i, seg in enumerate(segments):
            text = seg.text.rstrip()
            if text and text[-1] in chars:
                best = i + 1
        return best

    def _adjust_short_groups(
        self, groups: list[list[RawSegment]], merge_log: list[MergeAction],
    ) -> list[list[RawSegment]]:
        if len(groups) <= 1:
            return groups
        result: list[list[RawSegment]] = []
        i = 0
        while i < len(groups):
            dur = sum(s.end - s.start for s in groups[i])
            if dur < self.min_duration:
                merged = False
                # Try forward merge first
                if i + 1 < len(groups):
                    next_dur = sum(s.end - s.start for s in groups[i + 1])
                    tolerance = 1.2 if dur < 5.0 else 1.0
                    if dur + next_dur <= self.max_duration * tolerance:
                        result.append(groups[i] + groups[i + 1])
                        merge_log.append(MergeAction(
                            action="adjust", input_indices=[i, i + 1],
                            output_index=len(result) - 1,
                            reason=f"merged short ({dur:.1f}s) forward → {dur + next_dur:.1f}s",
                        ))
                        i += 2
                        merged = True
                # Try backward merge with last group in result
                if not merged and result:
                    prev = result[-1]
                    prev_dur = sum(s.end - s.start for s in prev)
                    tolerance = 1.2 if dur < 5.0 else 1.0
                    if prev_dur + dur <= self.max_duration * tolerance:
                        result[-1] = prev + groups[i]
                        merge_log.append(MergeAction(
                            action="adjust", input_indices=[i - 1, i],
                            output_index=len(result) - 1,
                            reason=f"merged short ({dur:.1f}s) backward → {prev_dur + dur:.1f}s",
                        ))
                        i += 1
                        merged = True
                if merged:
                    continue
            result.append(groups[i])
            i += 1
        return result
