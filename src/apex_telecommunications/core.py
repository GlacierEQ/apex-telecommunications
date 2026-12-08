"""Fail-closed operation receipts for the telecom control plane."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from .persistence import ReceiptStore

State = Literal["BLOCKED", "SUBMITTED", "COMPLETED", "FAILED", "UNCONFIRMED"]
ProviderState = Literal["queued", "ringing", "in-progress", "completed", "failed"]


@dataclass(frozen=True)
class ProviderObservation:
    """Adapter output; a status must come from the provider, not a local guess."""

    operation_id: str
    action: str
    provider_id: str
    status: ProviderState


class ProviderAdapterError(RuntimeError):
    """Wrap vendor-specific transport or decoding errors at the adapter boundary."""


Submit = Callable[[str, str, str, Any], ProviderObservation]
ReadBack = Callable[[str], ProviderObservation]


@dataclass(frozen=True)
class OperationReceipt:
    operation_id: str
    operator: str
    action: str
    result: State
    timestamp: float = field(default_factory=time.time)
    provider_id: str | None = None
    reason: str | None = None
    previous_sha256: str | None = None

    @property
    def sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @property
    def short_hash(self) -> str:
        return self.sha256[:12]


class ContractEnforcer:
    """Submit through an explicit adapter and check outcome by provider ID."""

    def __init__(self, store: ReceiptStore | None = None) -> None:
        self._store = store
        self._receipts: list[OperationReceipt] = store.load_all() if store is not None else []
        self._preconditions: dict[str, Callable[[Any], bool]] = {}
        self._routes: dict[str, tuple[Submit, ReadBack]] = {}
        self._attempts: dict[str, OperationReceipt] = {}
        for receipt in self._receipts:
            self._attempts[receipt.operation_id] = receipt
        self._lock = RLock()

    def register_precondition(self, action: str, check: Callable[[Any], bool]) -> None:
        self._preconditions[action] = check

    def register_route(self, action: str, submit: Submit, read_back: ReadBack) -> None:
        if cast(object, submit) is cast(object, read_back):
            raise ValueError("Submission and provider readback must be separate")
        with self._lock:
            if action in self._routes:
                raise ValueError(f"Provider route already registered for {action}")
            self._routes[action] = (submit, read_back)

    def execute(
        self, operation_id: str, operator: str, action: str, context: Any = None
    ) -> OperationReceipt:
        if not all(isinstance(v, str) and v.strip() for v in (operation_id, operator, action)):
            raise ValueError("Operation, operator and action are required")
        with self._lock:
            prior = self._attempts.get(operation_id)
            if prior is not None:
                if (prior.operator, prior.action) != (operator, action):
                    raise ValueError("Operation ID already bound to a different operator or action")
                return prior
            if action in self._preconditions and not self._preconditions[action](context):
                raise ValueError(f"Precondition failed for {action}")
            route = self._routes.get(action)
            if route is None:
                return self._record(operation_id, operator, action, "BLOCKED", "NO_PROVIDER_ROUTE")

            self._attempts[operation_id] = self._record(
                operation_id, operator, action, "UNCONFIRMED", "SUBMISSION_STARTED"
            )
            submit, read_back = route
            provider_id = None
            reason = None
            try:
                submission = submit(operation_id, operator, action, context)
                if not self._matches(submission, operation_id, action):
                    raise ValueError("Uncorrelated provider submission")
                provider_id = submission.provider_id
            except (OSError, ValueError, ProviderAdapterError):
                result: State = "UNCONFIRMED"
                reason = "SUBMISSION_UNVERIFIED"
            else:
                result, reason = self._observe(read_back, provider_id, operation_id, action)
            receipt = self._record(operation_id, operator, action, result, reason, provider_id)
            self._attempts[operation_id] = receipt
            return receipt

    def record_blocked(
        self, operation_id: str, operator: str, action: str, reason: str
    ) -> OperationReceipt:
        if not all(isinstance(v, str) and v.strip() for v in (operation_id, operator, action, reason)):
            raise ValueError("Operation, operator, action and reason are required")
        with self._lock:
            prior = self._attempts.get(operation_id)
            if prior is not None:
                if (prior.operator, prior.action) != (operator, action):
                    raise ValueError("Operation ID already bound to a different operator or action")
                return prior
            receipt = self._record(operation_id, operator, action, "BLOCKED", reason)
            self._attempts[operation_id] = receipt
            return receipt

    def reconcile(self, operation_id: str) -> OperationReceipt:
        """Recheck a dispatched operation without submitting it again."""
        with self._lock:
            prior = self._attempts[operation_id]
            if prior.provider_id is None or prior.result in {"COMPLETED", "FAILED"}:
                return prior
            _, read_back = self._routes[prior.action]
            result, reason = self._observe(
                read_back, prior.provider_id, operation_id, prior.action
            )
            if (result, reason) == (prior.result, prior.reason):
                return prior
            receipt = self._record(
                operation_id, prior.operator, prior.action, result, reason, prior.provider_id
            )
            self._attempts[operation_id] = receipt
            return receipt

    @classmethod
    def _observe(
        cls, read_back: ReadBack, provider_id: str, operation_id: str, action: str
    ) -> tuple[State, str | None]:
        try:
            observed = read_back(provider_id)
            if not cls._matches(observed, operation_id, action, provider_id):
                raise ValueError("Uncorrelated provider readback")
        except (OSError, ValueError, ProviderAdapterError):
            return "UNCONFIRMED", "READBACK_UNVERIFIED"
        if observed.status == "completed":
            return "COMPLETED", None
        if observed.status == "failed":
            return "FAILED", None
        return "SUBMITTED", None

    @staticmethod
    def _matches(
        observed: ProviderObservation, operation_id: str, action: str, provider_id: str | None = None
    ) -> bool:
        return (
            isinstance(observed, ProviderObservation)
            and observed.operation_id == operation_id
            and observed.action == action
            and isinstance(observed.provider_id, str)
            and bool(observed.provider_id.strip())
            and (provider_id is None or observed.provider_id == provider_id)
            and observed.status in {"queued", "ringing", "in-progress", "completed", "failed"}
        )

    def _record(
        self,
        operation_id: str,
        operator: str,
        action: str,
        result: State,
        reason: str | None,
        provider_id: str | None = None,
    ) -> OperationReceipt:
        receipt = OperationReceipt(
            operation_id, operator, action, result,
            provider_id=provider_id, reason=reason,
            previous_sha256=self._receipts[-1].sha256 if self._receipts else None,
        )
        self._receipts.append(receipt)
        if self._store is not None:
            self._store.append(receipt)
        return receipt

    @property
    def receipt_chain(self) -> list[OperationReceipt]:
        with self._lock:
            return list(self._receipts)

    def verify_chain_integrity(self) -> bool:
        """Check links; detecting tail replacement requires an external anchor."""
        with self._lock:
            prior = None
            for receipt in self._receipts:
                if receipt.previous_sha256 != prior:
                    return False
                prior = receipt.sha256
            return True
