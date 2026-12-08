from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import RLock

from .core import OperationReceipt, State


class ReceiptStore:
    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS operation_receipts (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation_id TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    action TEXT NOT NULL,
                    result TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    provider_id TEXT,
                    reason TEXT,
                    previous_sha256 TEXT,
                    receipt_sha256 TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_receipts_op ON operation_receipts(operation_id, seq);"
            )

    def append(self, receipt: OperationReceipt) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO operation_receipts (
                    operation_id, operator, action, result, timestamp,
                    provider_id, reason, previous_sha256, receipt_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.operation_id,
                    receipt.operator,
                    receipt.action,
                    receipt.result,
                    receipt.timestamp,
                    receipt.provider_id,
                    receipt.reason,
                    receipt.previous_sha256,
                    receipt.sha256,
                ),
            )

    def load_all(self) -> list[OperationReceipt]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT operation_id, operator, action, result, timestamp,
                       provider_id, reason, previous_sha256
                FROM operation_receipts
                ORDER BY seq ASC
                """
            ).fetchall()
        receipts: list[OperationReceipt] = []
        for row in rows:
            state: State = row["result"]
            receipts.append(
                OperationReceipt(
                    operation_id=str(row["operation_id"]),
                    operator=str(row["operator"]),
                    action=str(row["action"]),
                    result=state,
                    timestamp=float(row["timestamp"]),
                    provider_id=row["provider_id"],
                    reason=row["reason"],
                    previous_sha256=row["previous_sha256"],
                )
            )
        return receipts

    def verify_stored_digests(self) -> bool:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT operation_id, operator, action, result, timestamp,
                       provider_id, reason, previous_sha256, receipt_sha256
                FROM operation_receipts
                ORDER BY seq ASC
                """
            ).fetchall()
        prior: str | None = None
        for row in rows:
            receipt = OperationReceipt(
                operation_id=str(row["operation_id"]),
                operator=str(row["operator"]),
                action=str(row["action"]),
                result=row["result"],
                timestamp=float(row["timestamp"]),
                provider_id=row["provider_id"],
                reason=row["reason"],
                previous_sha256=row["previous_sha256"],
            )
            if receipt.previous_sha256 != prior:
                return False
            if receipt.sha256 != str(row["receipt_sha256"]):
                return False
            prior = receipt.sha256
        return True

    def close(self) -> None:
        with self._lock:
            self._conn.close()
