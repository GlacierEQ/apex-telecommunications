from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from .telecom_math import analyze_sms_payload, normalize_e164

TurnIntent = Literal["OPT_OUT_STOP", "EMERGENCY", "TRANSFER_HUMAN", "CONFIRM", "REPEAT", "QUERY"]

STOP_KEYWORDS = frozenset({"STOP", "STOPALL", "UNSUBSCRIBE", "CANCEL", "END", "QUIT"})
OPT_OUT_PHRASE_PATTERN = re.compile(
    r"\b(please\s+stop|unsubscribe\s+me|opt\s+me\s+out|do\s+not\s+call)\b", re.IGNORECASE
)
EMERGENCY_PATTERN = re.compile(r"\b(911|emergency|medical|fire|police|ambulance)\b", re.IGNORECASE)
TRANSFER_PATTERN = re.compile(
    r"\b(human|agent|representative|operator|supervisor|speak to someone)\b", re.IGNORECASE
)
CONFIRM_PATTERN = re.compile(r"^\s*(yes|yeah|yep|confirm|approved|ok|okay|1)\s*[.!]*\s*$", re.IGNORECASE)
REPEAT_PATTERN = re.compile(r"\b(repeat|say again|pardon|what did you say)\b", re.IGNORECASE)


@dataclass(frozen=True)
class TurnAssessment:
    intent: TurnIntent
    requires_human_escalation: bool
    opt_out_triggered: bool
    normalized_text: str


@dataclass(frozen=True)
class PipecatBridgeEvent:
    session_id: str
    channel: Literal["voice", "sms"]
    destination: str
    utterance: str
    local_hour: int
    operation_id: str


@dataclass(frozen=True)
class CompliancePolicy:
    quiet_start_hour: int = 21
    quiet_end_hour: int = 8
    blocked_numbers: frozenset[str] = field(default_factory=frozenset)
    max_sms_segments: int = 4

    def is_quiet_hour(self, local_hour: int) -> bool:
        if not (0 <= local_hour <= 23):
            raise ValueError("Hour must be in 0..23")
        if self.quiet_start_hour > self.quiet_end_hour:
            return local_hour >= self.quiet_start_hour or local_hour < self.quiet_end_hour
        return self.quiet_start_hour <= local_hour < self.quiet_end_hour

    def check_outbound(
        self,
        destination: str,
        channel: Literal["voice", "sms"],
        local_hour: int,
        message_body: str = "",
    ) -> bool:
        e164 = normalize_e164(destination)
        if e164 in self.blocked_numbers:
            return False
        if self.is_quiet_hour(local_hour):
            return False
        if channel == "sms":
            seg = analyze_sms_payload(message_body)
            if seg.segments == 0 or seg.segments > self.max_sms_segments:
                return False
        return True


def classify_utterance(text: str) -> TurnAssessment:
    stripped = text.strip()
    upper_token = re.sub(r"[^A-Z]", "", stripped.upper())
    if (upper_token in STOP_KEYWORDS and len(stripped.split()) <= 2) or bool(
        OPT_OUT_PHRASE_PATTERN.search(stripped)
    ):
        return TurnAssessment(
            intent="OPT_OUT_STOP",
            requires_human_escalation=False,
            opt_out_triggered=True,
            normalized_text=stripped,
        )
    if EMERGENCY_PATTERN.search(stripped):
        return TurnAssessment(
            intent="EMERGENCY",
            requires_human_escalation=True,
            opt_out_triggered=False,
            normalized_text=stripped,
        )
    if TRANSFER_PATTERN.search(stripped):
        return TurnAssessment(
            intent="TRANSFER_HUMAN",
            requires_human_escalation=True,
            opt_out_triggered=False,
            normalized_text=stripped,
        )
    if CONFIRM_PATTERN.match(stripped):
        return TurnAssessment(
            intent="CONFIRM",
            requires_human_escalation=False,
            opt_out_triggered=False,
            normalized_text=stripped,
        )
    if REPEAT_PATTERN.search(stripped):
        return TurnAssessment(
            intent="REPEAT",
            requires_human_escalation=False,
            opt_out_triggered=False,
            normalized_text=stripped,
        )
    return TurnAssessment(
        intent="QUERY",
        requires_human_escalation=False,
        opt_out_triggered=False,
        normalized_text=stripped,
    )
