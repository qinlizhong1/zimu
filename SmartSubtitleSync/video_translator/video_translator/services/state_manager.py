import json
from pathlib import Path
from datetime import datetime, timezone

import aiosqlite

from video_translator.models.task import (
    PipelineState, TaskConfig, PipelineStatus, VideoSource,
)
from video_translator.models.segment import RawSegment, SubtitleSegment
from video_translator.models.audio import TTSResult


SCHEMA = """
CREATE TABLE IF NOT EXISTS task (
    task_id            TEXT PRIMARY KEY,
    status             TEXT NOT NULL DEFAULT 'IDLE',
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    config_json        TEXT NOT NULL,
    source_json        TEXT,
    raw_segments_json  TEXT,
    video_path         TEXT,
    audio_path         TEXT,
    error              TEXT,
    progress           REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS node_version (
    task_id   TEXT NOT NULL,
    node_name TEXT NOT NULL,
    version   INTEGER DEFAULT 0,
    PRIMARY KEY (task_id, node_name)
);

CREATE TABLE IF NOT EXISTS subtitle (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id         TEXT NOT NULL,
    segment_index   INTEGER NOT NULL,
    start_time      REAL NOT NULL,
    end_time        REAL NOT NULL,
    text            TEXT NOT NULL,
    translated_text TEXT,
    confidence      REAL DEFAULT 0.0,
    locked          INTEGER DEFAULT 0,
    edited_by_user  INTEGER DEFAULT 0,
    UNIQUE(task_id, segment_index)
);

CREATE TABLE IF NOT EXISTS tts_result (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id         TEXT NOT NULL,
    segment_index   INTEGER NOT NULL,
    audio_path      TEXT NOT NULL,
    duration        REAL NOT NULL,
    engine          TEXT NOT NULL
);

PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
"""


class StateManager:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(str(self.db_path))
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(SCHEMA)

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def create_task(self, config: TaskConfig) -> str:
        state = PipelineState(config=config)
        now = state.created_at.isoformat()
        await self._db.execute(
            """INSERT INTO task (task_id, status, created_at, updated_at, config_json)
               VALUES (?, ?, ?, ?, ?)""",
            (state.task_id, state.status.value, now, now, config.model_dump_json()),
        )
        await self._db.commit()
        return state.task_id

    async def get_task(self, task_id: str) -> PipelineState:
        row = await self._db.execute("SELECT * FROM task WHERE task_id = ?", (task_id,))
        row = await row.fetchone()
        if row is None:
            raise KeyError(f"Task {task_id} not found")

        config = TaskConfig.model_validate_json(row["config_json"])
        source = VideoSource.model_validate_json(row["source_json"]) if row["source_json"] else None

        raw_segments = None
        if row["raw_segments_json"]:
            raw_data = json.loads(row["raw_segments_json"])
            raw_segments = [RawSegment(**r) for r in raw_data]

        subtitles = await self._get_subtitles(task_id)
        tts_results = await self._get_tts_results(task_id)
        node_versions = await self._get_node_versions(task_id)

        return PipelineState(
            task_id=row["task_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            status=PipelineStatus(row["status"]),
            config=config,
            source=source,
            video_path=Path(row["video_path"]) if row["video_path"] else None,
            audio_path=Path(row["audio_path"]) if row["audio_path"] else None,
            raw_segments=raw_segments,
            subtitles=subtitles or None,
            tts_results=tts_results or None,
            node_versions=node_versions,
            error=row["error"],
        )

    async def update_task_status(self, task_id: str, status: PipelineStatus) -> None:
        now = datetime.now(timezone.utc).isoformat()
        await self._db.execute(
            "UPDATE task SET status = ?, updated_at = ? WHERE task_id = ?",
            (status.value, now, task_id),
        )
        await self._db.commit()

    async def save_subtitles(self, task_id: str, segments: list[SubtitleSegment]) -> None:
        await self._db.execute("DELETE FROM subtitle WHERE task_id = ?", (task_id,))
        for seg in segments:
            await self._db.execute(
                """INSERT INTO subtitle
                   (task_id, segment_index, start_time, end_time, text,
                    translated_text, confidence, locked, edited_by_user)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (task_id, seg.index, seg.start, seg.end, seg.text,
                 seg.translated_text, seg.confidence,
                 int(seg.locked), int(seg.edited_by_user)),
            )
        await self._db.commit()

    async def get_subtitles(self, task_id: str) -> list[SubtitleSegment]:
        return await self._get_subtitles(task_id)

    async def update_subtitle(self, task_id: str, index: int, **fields) -> None:
        field_map = {
            "text": "text", "translated_text": "translated_text",
            "start": "start_time", "end": "end_time",
            "confidence": "confidence", "locked": "locked",
            "edited_by_user": "edited_by_user",
        }
        set_clauses = []
        values = []
        for key, val in fields.items():
            db_col = field_map.get(key)
            if db_col:
                set_clauses.append(f"{db_col} = ?")
                values.append(int(val) if isinstance(val, bool) else val)
        if not set_clauses:
            return
        values.extend([task_id, index])
        await self._db.execute(
            f"UPDATE subtitle SET {', '.join(set_clauses)} "
            "WHERE task_id = ? AND segment_index = ?",
            values,
        )
        await self._db.commit()

    async def save_raw_segments(self, task_id: str, segments: list[RawSegment]) -> None:
        data = [s.model_dump() for s in segments]
        now = datetime.now(timezone.utc).isoformat()
        await self._db.execute(
            "UPDATE task SET raw_segments_json = ?, updated_at = ? WHERE task_id = ?",
            (json.dumps(data), now, task_id),
        )
        await self._db.commit()

    async def save_tts_results(self, task_id: str, results: list[TTSResult]) -> None:
        await self._db.execute("DELETE FROM tts_result WHERE task_id = ?", (task_id,))
        for r in results:
            await self._db.execute(
                """INSERT INTO tts_result
                   (task_id, segment_index, audio_path, duration, engine)
                   VALUES (?, ?, ?, ?, ?)""",
                (task_id, r.segment_index, str(r.audio_path), r.duration, r.engine),
            )
        await self._db.commit()

    async def bump_node_version(self, task_id: str, node_name: str) -> None:
        await self._db.execute(
            """INSERT INTO node_version (task_id, node_name, version)
               VALUES (?, ?, 1)
               ON CONFLICT(task_id, node_name) DO UPDATE SET version = version + 1""",
            (task_id, node_name),
        )
        await self._db.commit()

    async def get_node_versions(self, task_id: str) -> dict[str, int]:
        return await self._get_node_versions(task_id)

    async def _get_node_versions(self, task_id: str) -> dict[str, int]:
        rows = await self._db.execute(
            "SELECT node_name, version FROM node_version WHERE task_id = ?",
            (task_id,),
        )
        return {row["node_name"]: row["version"] async for row in rows}

    async def _get_subtitles(self, task_id: str) -> list[SubtitleSegment]:
        rows = await self._db.execute(
            "SELECT * FROM subtitle WHERE task_id = ? ORDER BY segment_index", (task_id,),
        )
        return [
            SubtitleSegment(
                index=row["segment_index"],
                start=row["start_time"], end=row["end_time"],
                text=row["text"], translated_text=row["translated_text"],
                confidence=row["confidence"],
                locked=bool(row["locked"]), edited_by_user=bool(row["edited_by_user"]),
            )
            async for row in rows
        ]

    async def _get_tts_results(self, task_id: str) -> list[TTSResult]:
        rows = await self._db.execute(
            "SELECT * FROM tts_result WHERE task_id = ? ORDER BY segment_index", (task_id,),
        )
        return [
            TTSResult(
                segment_index=row["segment_index"],
                audio_path=Path(row["audio_path"]),
                duration=row["duration"], engine=row["engine"],
            )
            async for row in rows
        ]
