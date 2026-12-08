from __future__ import annotations

import unittest

from apex_telecommunications import (
    CarrierRoute,
    CarrierRouter,
    CompliancePolicy,
    PipecatBridgeEvent,
    classify_utterance,
)


class RoutingAndCognitionTests(unittest.TestCase):
    def test_longest_prefix_and_weighted_failover_routing(self) -> None:
        router = CarrierRouter()
        router.add_route(CarrierRoute("global-cheap", "+1", 0.010, 80.0, 100, 10, 0.99))
        router.add_route(CarrierRoute("hawaii-congested", "+1808", 0.005, 30.0, 10, 10, 0.99))
        router.add_route(CarrierRoute("hawaii-primary", "+1808", 0.008, 35.0, 50, 5, 0.995))
        router.add_route(CarrierRoute("hawaii-backup", "+1808", 0.012, 45.0, 50, 2, 0.99))

        selected = router.select_routes("(808) 555-0142")
        self.assertEqual([r.provider_name for r in selected], ["hawaii-primary", "hawaii-backup"])

    def test_compliance_policy_enforces_dnc_quiet_hours_and_segments(self) -> None:
        policy = CompliancePolicy(
            quiet_start_hour=21,
            quiet_end_hour=8,
            blocked_numbers=frozenset({"+18085550100"}),
            max_sms_segments=2,
        )
        self.assertFalse(policy.check_outbound("8085550100", "voice", 14))
        self.assertFalse(policy.check_outbound("8085550101", "voice", 22))
        self.assertFalse(policy.check_outbound("8085550101", "voice", 7))
        self.assertTrue(policy.check_outbound("8085550101", "voice", 14))
        self.assertFalse(policy.check_outbound("8085550101", "sms", 14, "A" * 400))
        self.assertTrue(policy.check_outbound("8085550101", "sms", 14, "Hello from GlacierEQ"))

    def test_utterance_classification_and_pipecat_event(self) -> None:
        stop_res = classify_utterance("STOP")
        self.assertEqual(stop_res.intent, "OPT_OUT_STOP")
        self.assertTrue(stop_res.opt_out_triggered)

        emerg_res = classify_utterance("Call 911 there is an emergency")
        self.assertEqual(emerg_res.intent, "EMERGENCY")
        self.assertTrue(emerg_res.requires_human_escalation)

        xfer_res = classify_utterance("Please transfer me to a human representative")
        self.assertEqual(xfer_res.intent, "TRANSFER_HUMAN")
        self.assertTrue(xfer_res.requires_human_escalation)

        event = PipecatBridgeEvent(
            session_id="sess-1",
            channel="voice",
            destination="+18085550199",
            utterance="yes",
            local_hour=12,
            operation_id="op-99",
        )
        self.assertEqual(classify_utterance(event.utterance).intent, "CONFIRM")
