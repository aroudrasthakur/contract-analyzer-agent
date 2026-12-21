"""LangGraph SQLite checkpoint helpers and resume guard."""

from __future__ import annotations

import asyncio
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal
from uuid import UUID

from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from contract_analysis.core.config import Settings
from contract_analysis.core.models import ARCHITECTURE_VERSION
from contract_analysis.core.state import build_checkpoint_serializer

REVIEW_CHECKPOINT_NAMESPACE = f"architecture_v{ARCHITECTURE_VERSION}"
CheckpointHealth = Literal["ok", "missing", "corrupted", "incompatible"]


def review_checkpoint_path(db_path: Path) -> Path:
    """Return the architecture-v2 SQLite path derived from the configured DB path."""
    return db_path.with_name(f"{db_path.stem}.v2{db_path.suffix}")


_LATEST_CHECKPOINT_SQL = """
SELECT c.thread_id, c.checkpoint_id, c.type, c.checkpoint
FROM checkpoints AS c
INNER JOIN (
    SELECT thread_id, MAX(checkpoint_id) AS checkpoint_id
    FROM checkpoints
    WHERE checkpoint_ns = ''
    GROUP BY thread_id
) AS latest
  ON c.thread_id = latest.thread_id
 AND c.checkpoint_ns = ''
 AND c.checkpoint_id = latest.checkpoint_id
"""


def _connect_checkpoint_db(path: Path, *, read_only: bool) -> sqlite3.Connection:
    # WAL readers need a normal connection so SQLite can use the shared-memory file.
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA busy_timeout=5000")
    if read_only:
        conn.execute("PRAGMA query_only=ON")
    return conn


def list_review_thread_ids(settings: Settings) -> list[str]:
    """Return analysis thread identifiers stored in the review checkpoint file."""
    path = review_checkpoint_path(settings.contract_analysis_db_path)
    if not path.exists():
        return []
    try:
        conn = _connect_checkpoint_db(path, read_only=True)
    except sqlite3.Error:
        return []
    try:
        rows = conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns = ''"
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [str(row[0]) for row in rows if row and row[0]]


_GREGORIAN_TO_UNIX_100NS = 0x01B21DD213814000


def checkpoint_id_timestamp(checkpoint_id: str) -> str | None:
    """Return an ISO timestamp from a LangGraph UUID v6 checkpoint identifier."""
    try:
        value = UUID(str(checkpoint_id))
    except (TypeError, ValueError, AttributeError):
        return None
    if value.version != 6:
        return None
    timestamp = (
        ((value.int >> 96) << 28)
        | (((value.int >> 80) & 0xFFFF) << 12)
        | ((value.int >> 64) & 0x0FFF)
    )
    unix_100ns = timestamp - _GREGORIAN_TO_UNIX_100NS
    if unix_100ns < 0:
        return None
    return datetime.fromtimestamp(unix_100ns / 10_000_000, tz=timezone.utc).isoformat()


def list_review_thread_updated_at(settings: Settings) -> dict[str, str]:
    """Map analysis identifiers to the latest checkpoint timestamp when available."""
    path = review_checkpoint_path(settings.contract_analysis_db_path)
    if not path.exists():
        return {}
    try:
        conn = _connect_checkpoint_db(path, read_only=True)
    except sqlite3.Error:
        return {}
    try:
        rows = conn.execute(
            """
            SELECT thread_id, MAX(checkpoint_id)
            FROM checkpoints
            WHERE checkpoint_ns = ''
            GROUP BY thread_id
            """
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    updated: dict[str, str] = {}
    for thread_id, checkpoint_id in rows:
        if not thread_id or not checkpoint_id:
            continue
        stamp = checkpoint_id_timestamp(str(checkpoint_id))
        if stamp:
            updated[str(thread_id)] = stamp
    return updated


@dataclass
class CheckpointInspection:
    """Result of locating one analysis identifier in the V2 checkpoint file."""

    analysis_id: str
    health: CheckpointHealth
    checkpoint_path: str | None = None
    state: dict[str, Any] | None = None
    error: str | None = None

    @property
    def found(self) -> bool:
        return self.health == "ok" and self.state is not None


def _channel_values(checkpoint: Any) -> dict[str, Any] | None:
    if checkpoint is None:
        return None
    if isinstance(checkpoint, dict):
        values = checkpoint.get("channel_values")
        if isinstance(values, dict):
            return dict(values)
        if "analysis_id" in checkpoint or "document" in checkpoint:
            return dict(checkpoint)
    values = getattr(checkpoint, "channel_values", None)
    if isinstance(values, dict):
        return dict(values)
    return None


async def inspect_review_checkpoint(
    analysis_id: str,
    *,
    settings: Settings,
) -> CheckpointInspection:
    """Read one V2 checkpoint thread without writing."""
    factory = CheckpointFactory(settings)
    path = factory.review_db_path
    inspection = CheckpointInspection(analysis_id=analysis_id, health="missing")
    if not path.exists():
        inspection.error = f"No analysis found for identifier {analysis_id!r}."
        return inspection

    lookup = {"configurable": {"thread_id": analysis_id}}
    try:
        async with factory.review_read_session() as checkpointer:
            tup = await checkpointer.aget_tuple(lookup)
    except FileNotFoundError:
        inspection.error = f"No analysis found for identifier {analysis_id!r}."
        return inspection
    except sqlite3.Error as exc:
        inspection.health = "corrupted"
        inspection.error = f"corrupted checkpoint database: {exc.__class__.__name__}"
        inspection.checkpoint_path = str(path)
        return inspection
    except Exception as exc:  # noqa: BLE001 - inspect must not crash the CLI
        message = str(exc).lower()
        inspection.checkpoint_path = str(path)
        if "not a database" in message or "malformed" in message or "corrupt" in message:
            inspection.health = "corrupted"
            inspection.error = f"corrupted checkpoint database: {exc.__class__.__name__}"
        else:
            inspection.health = "incompatible"
            inspection.error = f"incompatible checkpoint payload: {exc.__class__.__name__}"
        return inspection

    if tup is None:
        inspection.error = f"No analysis found for identifier {analysis_id!r}."
        inspection.checkpoint_path = str(path)
        return inspection
    try:
        values = _channel_values(tup.checkpoint)
    except Exception as exc:  # noqa: BLE001
        inspection.health = "incompatible"
        inspection.error = f"incompatible checkpoint payload: {exc.__class__.__name__}"
        inspection.checkpoint_path = str(path)
        return inspection
    if values is None:
        inspection.health = "incompatible"
        inspection.error = "incompatible checkpoint payload: missing channel values"
        inspection.checkpoint_path = str(path)
        return inspection
    version = str(values.get("architecture_version") or "")
    if version and version != ARCHITECTURE_VERSION:
        inspection.health = "incompatible"
        inspection.error = (
            f"checkpoint architecture_version {version!r} is not supported"
        )
        inspection.checkpoint_path = str(path)
        return inspection
    inspection.health = "ok"
    inspection.state = values
    inspection.checkpoint_path = str(path)
    return inspection


def _deserialize_checkpoint(serde: Any, type_name: Any, payload: Any) -> dict[str, Any] | None:
    if not type_name or payload is None:
        return None
    checkpoint = serde.loads_typed((type_name, payload))
    return _channel_values(checkpoint)


def load_latest_review_states(settings: Settings) -> dict[str, dict[str, Any]]:
    """Load the newest checkpoint for every analysis with one SQLite query."""
    path = review_checkpoint_path(settings.contract_analysis_db_path)
    if not path.exists():
        return {}
    serde = build_checkpoint_serializer()
    try:
        conn = _connect_checkpoint_db(path, read_only=True)
    except sqlite3.Error:
        return {}
    try:
        rows = conn.execute(_LATEST_CHECKPOINT_SQL).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        conn.close()

    states: dict[str, dict[str, Any]] = {}
    for thread_id, _checkpoint_id, type_name, payload in rows:
        if not thread_id:
            continue
        try:
            values = _deserialize_checkpoint(serde, type_name, payload)
        except Exception:
            continue
        if values:
            states[str(thread_id)] = values
    return states


async def load_latest_review_states_async(settings: Settings) -> dict[str, dict[str, Any]]:
    """Load latest checkpoint states without blocking the event loop."""
    return await asyncio.to_thread(load_latest_review_states, settings)


async def clear_analysis_thread(
    checkpointer: AsyncSqliteSaver,
    thread_id: str,
    settings: Settings,
) -> None:
    """
    Drop LangGraph checkpoints for ``thread_id`` and reset auxiliary runtime files.

    Used when ``analyze`` starts a new run so stale state is not merged into the
    fresh invocation.
    """
    await checkpointer.adelete_thread(thread_id)
    lock_path = settings.contract_analysis_db_path.parent / f"{thread_id}.resume.lock"
    if lock_path.exists():
        lock_path.unlink(missing_ok=True)


class CheckpointSession:
    """Async context manager that yields a configured ``AsyncSqliteSaver``."""

    def __init__(
        self,
        db_path: Path,
        *,
        serde: SerializerProtocol | None = None,
        read_only: bool = False,
    ) -> None:
        self._db_path = db_path
        self._serde = serde or build_checkpoint_serializer()
        self._read_only = read_only
        self._conn: Any = None
        self._saver: AsyncSqliteSaver | None = None

    async def __aenter__(self) -> AsyncSqliteSaver:
        import aiosqlite

        if self._read_only:
            if not self._db_path.exists():
                raise FileNotFoundError(f"checkpoint database not found: {self._db_path}")
            # AsyncSqliteSaver.setup() enables WAL. A URI mode=ro connection cannot
            # join that WAL on Windows and raises OperationalError during analysis.
            self._conn = await aiosqlite.connect(str(self._db_path))
            await self._conn.execute("PRAGMA busy_timeout=5000")
            self._saver = AsyncSqliteSaver(self._conn, serde=self._serde)
            return self._saver

        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        _restrict_permissions(self._db_path)
        self._conn = await aiosqlite.connect(str(self._db_path))
        await self._conn.execute("PRAGMA busy_timeout=5000")
        self._saver = AsyncSqliteSaver(self._conn, serde=self._serde)
        await self._saver.setup()
        return self._saver

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
            self._saver = None


class CheckpointFactory:
    """Create async SQLite checkpointers for an analysis thread."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._serializer = build_checkpoint_serializer()

    @property
    def db_path(self) -> Path:
        return self._settings.contract_analysis_db_path

    @property
    def review_db_path(self) -> Path:
        return review_checkpoint_path(self._settings.contract_analysis_db_path)

    def session(self) -> CheckpointSession:
        """Open the architecture-v2 checkpoint file."""
        return self.review_session()

    def review_session(self) -> CheckpointSession:
        """Open the architecture-v2 checkpoint file."""
        self._settings.ensure_runtime_dirs()
        path = self.review_db_path
        path.parent.mkdir(parents=True, exist_ok=True)
        return CheckpointSession(path, serde=self._serializer)

    def review_read_session(self) -> CheckpointSession:
        """Open the architecture-v2 checkpoint file read-only."""
        return CheckpointSession(
            self.review_db_path, serde=self._serializer, read_only=True
        )

    @property
    def serializer(self):
        return self._serializer


class ResumeGuard:
    """Prevent two processes from resuming the same analysis thread."""

    def __init__(self, lock_path: Path) -> None:
        self._lock_path = lock_path
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def acquire(self, thread_id: str) -> Iterator[None]:
        if self._lock_path.exists():
            existing = self._lock_path.read_text(encoding="utf-8").strip()
            if existing and existing != thread_id:
                raise RuntimeError(
                    "analysis thread resume already in progress elsewhere"
                )
        self._lock_path.write_text(thread_id, encoding="utf-8")
        try:
            yield
        finally:
            if self._lock_path.exists():
                self._lock_path.unlink(missing_ok=True)


def _restrict_permissions(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix" and path.exists():
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
