from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

E164_PATTERN = re.compile(r"^\+[1-9]\d{1,14}$")

GSM7_BASIC = frozenset(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞ\x1bÆæßÉ !\"#¤%&'()*+,-./"
    "0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿"
    "abcdefghijklmnopqrstuvwxyzäöñüà"
)
GSM7_EXTENDED = frozenset("^{}\\[~]|€")


@dataclass(frozen=True)
class SmsSegmentation:
    encoding: Literal["GSM-7", "UCS-2"]
    units: int
    segments: int
    max_per_segment: int


def normalize_e164(raw_number: str, default_country_code: str = "1") -> str:
    cleaned = raw_number.strip()
    if not cleaned:
        raise ValueError("Phone number must not be empty")
    if cleaned.startswith("+"):
        digits = "+" + re.sub(r"[^\d]", "", cleaned[1:])
    else:
        only_digits = re.sub(r"[^\d]", "", cleaned)
        if len(only_digits) == 10 and default_country_code:
            digits = f"+{default_country_code}{only_digits}"
        elif len(only_digits) == 11 and only_digits.startswith(default_country_code):
            digits = f"+{only_digits}"
        else:
            digits = f"+{only_digits}"
    if not E164_PATTERN.match(digits):
        raise ValueError(f"Invalid E.164 phone number: {raw_number!r}")
    return digits


def analyze_sms_payload(text: str) -> SmsSegmentation:
    if not text:
        return SmsSegmentation(encoding="GSM-7", units=0, segments=0, max_per_segment=160)
    septets = 0
    is_gsm7 = True
    for ch in text:
        if ch in GSM7_BASIC:
            septets += 1
        elif ch in GSM7_EXTENDED:
            septets += 2
        else:
            is_gsm7 = False
            break
    if is_gsm7:
        if septets <= 160:
            return SmsSegmentation(encoding="GSM-7", units=septets, segments=1, max_per_segment=160)
        segments = math.ceil(septets / 153)
        return SmsSegmentation(encoding="GSM-7", units=septets, segments=segments, max_per_segment=153)
    code_units = sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)
    if code_units <= 70:
        return SmsSegmentation(encoding="UCS-2", units=code_units, segments=1, max_per_segment=70)
    segments = math.ceil(code_units / 67)
    return SmsSegmentation(encoding="UCS-2", units=code_units, segments=segments, max_per_segment=67)


def erlang_b(traffic_erlangs: float, channels: int) -> float:
    if traffic_erlangs < 0.0:
        raise ValueError("Traffic intensity in Erlangs must be non-negative")
    if channels < 0:
        raise ValueError("Channel count must be non-negative")
    if traffic_erlangs == 0.0:
        return 0.0
    if channels == 0:
        return 1.0
    blocking = 1.0
    for n in range(1, channels + 1):
        numerator = traffic_erlangs * blocking
        blocking = numerator / (float(n) + numerator)
    return blocking


def erlang_c(traffic_erlangs: float, agents: int) -> float:
    if traffic_erlangs < 0.0:
        raise ValueError("Traffic intensity in Erlangs must be non-negative")
    if agents <= 0:
        raise ValueError("Agent count must be positive")
    if traffic_erlangs == 0.0:
        return 0.0
    if traffic_erlangs >= float(agents):
        return 1.0
    b_val = erlang_b(traffic_erlangs, agents)
    denominator = float(agents) - traffic_erlangs * (1.0 - b_val)
    return (float(agents) * b_val) / denominator


def required_channels_for_gos(
    traffic_erlangs: float, target_blocking: float = 0.01, max_channels: int = 10000
) -> int:
    if not (0.0 < target_blocking < 1.0):
        raise ValueError("Target blocking probability must lie strictly between 0 and 1")
    if traffic_erlangs < 0.0:
        raise ValueError("Traffic intensity in Erlangs must be non-negative")
    if traffic_erlangs == 0.0:
        return 0
    for n in range(1, max_channels + 1):
        if erlang_b(traffic_erlangs, n) <= target_blocking:
            return n
    raise ValueError("Target grade of service exceeds max_channels bound")


def mean_queue_wait_seconds(
    traffic_erlangs: float, agents: int, mean_handle_seconds: float
) -> float:
    if mean_handle_seconds < 0.0:
        raise ValueError("Mean handle time must be non-negative")
    if traffic_erlangs >= float(agents):
        return math.inf
    c_val = erlang_c(traffic_erlangs, agents)
    return c_val * mean_handle_seconds / (float(agents) - traffic_erlangs)


def shannon_capacity_bps(bandwidth_hz: float, snr_db: float) -> float:
    if bandwidth_hz <= 0.0:
        raise ValueError("Bandwidth in Hz must be positive")
    snr_linear = 10.0 ** (snr_db / 10.0)
    return bandwidth_hz * math.log2(1.0 + snr_linear)


def free_space_path_loss_db(distance_km: float, frequency_mhz: float) -> float:
    if distance_km <= 0.0 or frequency_mhz <= 0.0:
        raise ValueError("Distance and frequency must be positive")
    return 20.0 * math.log10(distance_km) + 20.0 * math.log10(frequency_mhz) + 32.44
