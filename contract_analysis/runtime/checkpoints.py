"""LangGraph SQLite checkpoint helpers and resume guard."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from contract_analysis.core.config import Settings
from contract_analysis.core.state import build_checkpoint_serializer
from contract_analysis.runtime.budget import LLMReservationLedger


async def clear_analysis_thread(
    checkpointer: AsyncSqliteSaver,
    thread_id: str,
    settings: Settings,
) -> None:
    """
    Drop LangGraph checkpoints for ``thread_id`` and reset auxiliary runtime files.

    Used when ``analyze`` starts a new run so stale budgets, errors, and plans are
    not merged into the fresh invocation.
    """
    await checkpointer.adelete_thread(thread_id)
    BudgetLedgerStore(
        settings.contract_analysis_db_path.parent / f"{thread_id}.ledger.sqlite"
    ).clear()
    lock_path = settings.contract_analysis_db_path.parent / f"{thread_id}.resume.lock"
    if lock_path.exists():
        lock_path.unlink(missing_ok=True)


class CheckpointSession:
    """Async context manager that yields a configured ``AsyncSqliteSaver``."""

    def __init__(
        self, db_path: Path, *, serde: SerializerProtocol | None = None
    ) -> None:
        self._db_path = db_path
        self._serde = serde or build_checkpoint_serializer()
        self._conn: Any = None
        self._saver: AsyncSqliteSaver | None = None

    async def __aenter__(self) -> AsyncSqliteSaver:
        import aiosqlite

        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        _restrict_permissions(self._db_path)
        self._conn = await aiosqlite.connect(str(self._db_path))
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

    def session(self) -> CheckpointSession:
        self._settings.ensure_runtime_dirs()
        return CheckpointSession(
            self._settings.contract_analysis_db_path, serde=self._serializer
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


class BudgetLedgerStore:
    """Persist in-flight LLM reservations across crashes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS in_flight_llm (
                    reservation_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, ledgers: list[LLMReservationLedger]) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("DELETE FROM in_flight_llm")
            for ledger in ledgers:
                conn.execute(
                    "INSERT INTO in_flight_llm (reservation_id, payload) VALUES (?, ?)",
                    (ledger.reservation_id, json.dumps(asdict(ledger))),
                )
            conn.commit()

    def load(self) -> list[LLMReservationLedger]:
        with sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(
                "SELECT payload FROM in_flight_llm"
            ).fetchall()
        ledgers: list[LLMReservationLedger] = []
        for (payload,) in rows:
            data = json.loads(payload)
            ledgers.append(LLMReservationLedger(**data))
        return ledgers

    def clear(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("DELETE FROM in_flight_llm")
            conn.commit()


def _restrict_permissions(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix" and path.exists():
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass