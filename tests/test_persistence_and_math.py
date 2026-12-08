from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from apex_telecommunications import (
    ContractEnforcer,
    ProviderObservation,
    ReceiptStore,
    analyze_sms_payload,
    erlang_b,
    erlang_c,
    free_space_path_loss_db,
    mean_queue_wait_seconds,
    normalize_e164,
    required_channels_for_gos,
    shannon_capacity_bps,
)


class PersistenceAndMathTests(unittest.TestCase):
    def test_cross_restart_idempotency_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "receipts.db"
            store_a = ReceiptStore(db_path)
            enforcer_a = ContractEnforcer(store=store_a)
            sent_count = 0

            def submit(op_id: str, operator: str, action: str, ctx: Any) -> ProviderObservation:
                nonlocal sent_count
                sent_count += 1
                return ProviderObservation(op_id, action, "prov-77", "queued")

            def read_back(provider_id: str) -> ProviderObservation:
                return ProviderObservation("op-persist-1", "CALL", provider_id, "completed")

            enforcer_a.register_route("CALL", submit, read_back)
            first = enforcer_a.execute("op-persist-1", "casey", "CALL")
            self.assertEqual(first.result, "COMPLETED")
            self.assertEqual(sent_count, 1)
            self.assertTrue(store_a.verify_stored_digests())
            store_a.close()

            store_b = ReceiptStore(db_path)
            enforcer_b = ContractEnforcer(store=store_b)
            enforcer_b.register_route("CALL", submit, read_back)
            replayed = enforcer_b.execute("op-persist-1", "casey", "CALL")
            self.assertEqual(replayed.sha256, first.sha256)
            self.assertEqual(sent_count, 1)
            self.assertTrue(enforcer_b.verify_chain_integrity())
            self.assertTrue(store_b.verify_stored_digests())
            store_b.close()

            conn = sqlite3.connect(db_path)
            with conn:
                conn.execute("UPDATE operation_receipts SET result = 'FAILED' WHERE seq = 2;")
            conn.close()

            store_c = ReceiptStore(db_path)
            self.assertFalse(store_c.verify_stored_digests())
            store_c.close()

    def test_e164_normalization_and_validation(self) -> None:
        self.assertEqual(normalize_e164("(808) 555-0199"), "+18085550199")
        self.assertEqual(normalize_e164("1-808-555-0199"), "+18085550199")
        self.assertEqual(normalize_e164("+44 20 7946 0958"), "+442079460958")
        with self.assertRaises(ValueError):
            normalize_e164("000")
        with self.assertRaises(ValueError):
            normalize_e164("")

    def test_sms_segmentation_gsm7_extended_and_ucs2(self) -> None:
        seg_160 = analyze_sms_payload("A" * 160)
        self.assertEqual(seg_160.encoding, "GSM-7")
        self.assertEqual(seg_160.units, 160)
        self.assertEqual(seg_160.segments, 1)

        seg_161 = analyze_sms_payload("A" * 161)
        self.assertEqual(seg_161.segments, 2)
        self.assertEqual(seg_161.max_per_segment, 153)

        seg_euro = analyze_sms_payload("€" * 80)
        self.assertEqual(seg_euro.encoding, "GSM-7")
        self.assertEqual(seg_euro.units, 160)
        self.assertEqual(seg_euro.segments, 1)

        seg_ucs2 = analyze_sms_payload("Hello 🚀")
        self.assertEqual(seg_ucs2.encoding, "UCS-2")
        self.assertEqual(seg_ucs2.units, 8)
        self.assertEqual(seg_ucs2.segments, 1)

    def test_erlang_b_c_and_rf_physics(self) -> None:
        self.assertAlmostEqual(erlang_b(2.0, 1), 2.0 / 3.0, places=9)
        self.assertAlmostEqual(erlang_b(2.0, 2), 0.4, places=9)
        self.assertEqual(required_channels_for_gos(10.0, 0.01), 18)
        self.assertGreater(erlang_c(10.0, 12), erlang_b(10.0, 12))
        wait = mean_queue_wait_seconds(10.0, 12, 180.0)
        self.assertGreater(wait, 0.0)
        cap = shannon_capacity_bps(1_000_000.0, 10.0)
        self.assertAlmostEqual(cap, 1_000_000.0 * 3.4594316186, places=2)
        fspl = free_space_path_loss_db(1.0, 1000.0)
        self.assertAlmostEqual(fspl, 92.44, places=2)

    def test_cli_subcommands_execute_real_binary(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "apex_telecommunications.cli", "erlang", "--erlangs", "10", "--channels", "18"],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["required_channels"], 18)
        self.assertLessEqual(payload["erlang_b_blocking"], 0.01)
