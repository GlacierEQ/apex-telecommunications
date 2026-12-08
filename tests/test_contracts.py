from __future__ import annotations

import unittest
from dataclasses import replace
from typing import Any

from apex_telecommunications.core import (
    ContractEnforcer,
    OperationReceipt,
    ProviderObservation,
    ProviderState,
)


class ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enforcer = ContractEnforcer()

    def route(
        self, states: list[ProviderState | Exception | ProviderObservation]
    ) -> tuple[list[tuple[str, str, str, Any]], list[str]]:
        sent: list[tuple[str, str, str, Any]] = []
        reads: list[str] = []
        state_iter = iter(states)

        def submit(
            operation_id: str, operator: str, action: str, context: Any
        ) -> ProviderObservation:
            sent.append((operation_id, operator, action, context))
            return ProviderObservation(operation_id, action, "call-102", "queued")

        def read_back(provider_id: str) -> ProviderObservation:
            reads.append(provider_id)
            item = next(state_iter)
            if isinstance(item, Exception):
                raise item
            if isinstance(item, ProviderObservation):
                return item
            return ProviderObservation("op1", "CALL", provider_id, item)

        self.enforcer.register_route("CALL", submit, read_back)
        return sent, reads

    def test_unwired_call_does_not_complete(self) -> None:
        receipt = self.enforcer.execute("op1", "casey", "CALL")
        self.assertEqual(receipt.result, "BLOCKED")
        self.assertEqual(receipt.reason, "NO_PROVIDER_ROUTE")
        self.assertIsNone(receipt.provider_id)

    def test_queued_or_ringing_is_not_completed(self) -> None:
        sent, reads = self.route(["ringing", "completed"])
        receipt = self.enforcer.execute("op1", "casey", "CALL")
        self.assertEqual(receipt.result, "SUBMITTED")
        self.assertEqual(self.enforcer.reconcile("op1").result, "COMPLETED")
        self.assertEqual(len(sent), 1)
        self.assertEqual(reads, ["call-102", "call-102"])

    def test_terminal_status_is_read_back(self) -> None:
        sent, reads = self.route(["completed"])
        receipt = self.enforcer.execute("op1", "casey", "CALL")
        self.assertEqual(receipt.result, "COMPLETED")
        self.assertEqual(receipt.provider_id, "call-102")
        self.assertEqual(len(sent), 1)
        self.assertEqual(reads, ["call-102"])

    def test_provider_failure_is_not_completion(self) -> None:
        self.route(["failed"])
        self.assertEqual(self.enforcer.execute("op1", "casey", "CALL").result, "FAILED")

    def test_timeout_does_not_resubmit(self) -> None:
        sent, reads = self.route([TimeoutError("private provider details"), "completed"])
        receipt = self.enforcer.execute("op1", "casey", "CALL")
        self.assertEqual(receipt.result, "UNCONFIRMED")
        self.assertEqual(receipt.reason, "READBACK_UNVERIFIED")
        self.assertIs(self.enforcer.execute("op1", "casey", "CALL"), receipt)
        self.assertEqual(self.enforcer.reconcile("op1").result, "COMPLETED")
        self.assertEqual(len(sent), 1)
        self.assertEqual(len(reads), 2)

    def test_submission_timeout_stays_unconfirmed_without_resubmitting(self) -> None:
        attempts: list[tuple[Any, ...]] = []
        reads: list[str] = []

        def submit(*args: Any) -> ProviderObservation:
            attempts.append(args)
            raise TimeoutError("provider outcome unknown")

        def read_back(provider_id: str) -> ProviderObservation:
            reads.append(provider_id)
            return ProviderObservation("op1", "CALL", provider_id, "completed")

        self.enforcer.register_route("CALL", submit, read_back)
        receipt = self.enforcer.execute("op1", "casey", "CALL")
        self.assertEqual(receipt.result, "UNCONFIRMED")
        self.assertEqual(receipt.reason, "SUBMISSION_UNVERIFIED")
        self.assertIs(self.enforcer.execute("op1", "casey", "CALL"), receipt)
        self.assertIs(self.enforcer.reconcile("op1"), receipt)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(reads, [])

    def test_different_provider_id_cannot_prove_completion(self) -> None:
        self.route([ProviderObservation("op1", "CALL", "foreign", "completed")])
        self.assertEqual(self.enforcer.execute("op1", "casey", "CALL").result, "UNCONFIRMED")

    def test_different_operation_cannot_prove_completion(self) -> None:
        self.route([ProviderObservation("other", "CALL", "call-102", "completed")])
        self.assertEqual(self.enforcer.execute("op1", "casey", "CALL").result, "UNCONFIRMED")

    def test_precondition_blocks_provider_use(self) -> None:
        sent, reads = self.route(["completed"])
        self.enforcer.register_precondition("CALL", lambda ctx: ctx == "ready")
        with self.assertRaises(ValueError):
            self.enforcer.execute("op1", "casey", "CALL", "not-ready")
        self.assertEqual((sent, reads), ([], []))

    def test_operation_identity_conflict_cannot_dispatch(self) -> None:
        sent, _ = self.route(["completed"])
        self.enforcer.execute("op1", "casey", "CALL")
        with self.assertRaises(ValueError):
            self.enforcer.execute("op1", "another", "CALL")
        self.assertEqual(len(sent), 1)

    def test_hash_binds_receipt_fields_and_prior_link(self) -> None:
        original = OperationReceipt("op", "casey", "CALL", "SUBMITTED", 1000.0, "call-1")
        self.assertEqual(original.sha256, replace(original).sha256)
        self.assertNotEqual(original.sha256, replace(original, result="COMPLETED").sha256)
        self.assertNotEqual(original.sha256, replace(original, operator="another").sha256)
        self.assertNotEqual(original.sha256, replace(original, provider_id="call-2").sha256)
        self.route(["completed"])
        self.enforcer.execute("op1", "casey", "CALL")
        self.assertTrue(self.enforcer.verify_chain_integrity())
        first, second = self.enforcer.receipt_chain
        self.assertEqual(second.previous_sha256, first.sha256)

    def test_action_mismatch_is_not_completion(self) -> None:
        self.route([ProviderObservation("op1", "TRANSFER", "call-102", "completed")])
        self.assertEqual(self.enforcer.execute("op1", "casey", "CALL").result, "UNCONFIRMED")
