from __future__ import annotations

import io
import math
import struct
import wave
from dataclasses import dataclass

DTMF_FREQUENCIES: dict[str, tuple[float, float]] = {
    "1": (697.0, 1209.0),
    "2": (697.0, 1336.0),
    "3": (697.0, 1477.0),
    "A": (697.0, 1633.0),
    "4": (770.0, 1209.0),
    "5": (770.0, 1336.0),
    "6": (770.0, 1477.0),
    "B": (770.0, 1633.0),
    "7": (852.0, 1209.0),
    "8": (852.0, 1336.0),
    "9": (852.0, 1477.0),
    "C": (852.0, 1633.0),
    "*": (941.0, 1209.0),
    "0": (941.0, 1336.0),
    "#": (941.0, 1477.0),
    "D": (941.0, 1633.0),
}
DTMF_LOW_BAND = (697.0, 770.0, 852.0, 941.0)
DTMF_HIGH_BAND = (1209.0, 1336.0, 1477.0, 1633.0)
DTMF_GRID = (
    ("1", "2", "3", "A"),
    ("4", "5", "6", "B"),
    ("7", "8", "9", "C"),
    ("*", "0", "#", "D"),
)

ULAW_BIAS = 0x84
ULAW_CLIP = 32635


@dataclass(frozen=True)
class VadFrameResult:
    frame_index: int
    rms_energy: float
    zero_crossing_rate: float
    is_speech: bool


def pcm16_to_bytes(samples: list[int]) -> bytes:
    clamped = [max(-32768, min(32767, s)) for s in samples]
    return struct.pack(f"<{len(clamped)}h", *clamped)


def bytes_to_pcm16(raw: bytes) -> list[int]:
    if len(raw) % 2 != 0:
        raise ValueError("PCM16 byte stream length must be even")
    count = len(raw) // 2
    return list(struct.unpack(f"<{count}h", raw))


def encode_wav_pcm16(samples: list[int], sample_rate: int = 8000) -> bytes:
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_to_bytes(samples))
    return buf.getvalue()


def decode_wav_pcm16(wav_bytes: bytes) -> tuple[list[int], int]:
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError("Only mono 16-bit PCM WAV is supported")
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    return bytes_to_pcm16(frames), sample_rate


def _linear_to_ulaw_sample(sample: int) -> int:
    sign = (sample >> 8) & 0x80
    if sign != 0:
        sample = -sample
    sample = min(sample, ULAW_CLIP)
    sample += ULAW_BIAS
    exponent = 7
    mask = 0x4000
    while exponent > 0 and (sample & mask) == 0:
        exponent -= 1
        mask >>= 1
    mantissa = (sample >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa)) & 0xFF


def _ulaw_to_linear_sample(ulaw_byte: int) -> int:
    val = (~ulaw_byte) & 0xFF
    sign = val & 0x80
    exponent = (val >> 4) & 0x07
    mantissa = val & 0x0F
    magnitude = ((mantissa << 3) + ULAW_BIAS) << exponent
    magnitude -= ULAW_BIAS
    return -magnitude if sign != 0 else magnitude


def pcm16_to_ulaw(samples: list[int]) -> bytes:
    return bytes(_linear_to_ulaw_sample(max(-32768, min(32767, s))) for s in samples)


def ulaw_to_pcm16(ulaw_bytes: bytes) -> list[int]:
    return [_ulaw_to_linear_sample(b) for b in ulaw_bytes]


def chunk_rtp_frames(samples: list[int], sample_rate: int = 8000, frame_ms: int = 20) -> list[list[int]]:
    if sample_rate <= 0 or frame_ms <= 0:
        raise ValueError("Sample rate and frame duration must be positive")
    frame_size = (sample_rate * frame_ms) // 1000
    if frame_size <= 0:
        raise ValueError("Frame size must be at least 1 sample")
    frames: list[list[int]] = []
    for idx in range(0, len(samples), frame_size):
        chunk = samples[idx : idx + frame_size]
        if len(chunk) < frame_size:
            chunk = chunk + [0] * (frame_size - len(chunk))
        frames.append(chunk)
    return frames


def analyze_vad_frames(
    samples: list[int],
    sample_rate: int = 8000,
    frame_ms: int = 20,
    energy_threshold: float = 400.0,
    hangover_frames: int = 2,
) -> list[VadFrameResult]:
    frames = chunk_rtp_frames(samples, sample_rate=sample_rate, frame_ms=frame_ms)
    results: list[VadFrameResult] = []
    hangover = 0
    for idx, frame in enumerate(frames):
        rms = math.sqrt(sum(s * s for s in frame) / float(len(frame)))
        crossings = sum(
            1 for i in range(1, len(frame)) if (frame[i - 1] >= 0 > frame[i]) or (frame[i - 1] < 0 <= frame[i])
        )
        zcr = crossings / float(max(1, len(frame) - 1))
        active = rms >= energy_threshold
        if active:
            hangover = hangover_frames
            is_speech = True
        elif hangover > 0:
            hangover -= 1
            is_speech = True
        else:
            is_speech = False
        results.append(VadFrameResult(idx, rms, zcr, is_speech))
    return results


def synthesize_dtmf(
    digits: str,
    sample_rate: int = 8000,
    tone_ms: int = 80,
    gap_ms: int = 40,
    amplitude: int = 12000,
) -> list[int]:
    if sample_rate <= 0 or tone_ms <= 0 or gap_ms < 0:
        raise ValueError("Invalid timing or sample rate for DTMF synthesis")
    tone_samples = (sample_rate * tone_ms) // 1000
    gap_samples = (sample_rate * gap_ms) // 1000
    output: list[int] = []
    for char in digits.upper():
        if char not in DTMF_FREQUENCIES:
            raise ValueError(f"Unsupported DTMF digit: {char!r}")
        f_low, f_high = DTMF_FREQUENCIES[char]
        for n in range(tone_samples):
            t = n / float(sample_rate)
            val = 0.5 * (math.sin(2.0 * math.pi * f_low * t) + math.sin(2.0 * math.pi * f_high * t))
            output.append(round(amplitude * val))
        if gap_samples > 0:
            output.extend([0] * gap_samples)
    return output


def _goertzel_power(samples: list[int], target_freq: float, sample_rate: int) -> float:
    n_len = len(samples)
    if n_len == 0:
        return 0.0
    k = round((n_len * target_freq) / float(sample_rate))
    omega = (2.0 * math.pi * k) / float(n_len)
    coeff = 2.0 * math.cos(omega)
    q1 = 0.0
    q2 = 0.0
    for s in samples:
        q0 = coeff * q1 - q2 + float(s)
        q2 = q1
        q1 = q0
    return q1 * q1 + q2 * q2 - q1 * q2 * coeff


def detect_dtmf_frame(samples: list[int], sample_rate: int = 8000, min_snr_ratio: float = 3.0) -> str | None:
    if len(samples) < 64:
        return None
    total_energy = sum(float(s) * float(s) for s in samples)
    if total_energy <= 1e4:
        return None
    low_powers = [_goertzel_power(samples, f, sample_rate) for f in DTMF_LOW_BAND]
    high_powers = [_goertzel_power(samples, f, sample_rate) for f in DTMF_HIGH_BAND]
    low_sorted = sorted(low_powers, reverse=True)
    high_sorted = sorted(high_powers, reverse=True)
    if low_sorted[0] < low_sorted[1] * min_snr_ratio or high_sorted[0] < high_sorted[1] * min_snr_ratio:
        return None
    min_band_energy = 0.05 * total_energy * float(len(samples))
    if (low_sorted[0] + high_sorted[0]) < min_band_energy:
        return None
    row_idx = low_powers.index(low_sorted[0])
    col_idx = high_powers.index(high_sorted[0])
    return DTMF_GRID[row_idx][col_idx]


def detect_dtmf_sequence(samples: list[int], sample_rate: int = 8000, window_ms: int = 40) -> str:
    win = (sample_rate * window_ms) // 1000
    if win <= 0:
        raise ValueError("Window size must be positive")
    digits: list[str] = []
    last_digit: str | None = None
    for idx in range(0, len(samples) - win + 1, win):
        detected = detect_dtmf_frame(samples[idx : idx + win], sample_rate=sample_rate)
        if detected is not None and detected != last_digit:
            digits.append(detected)
        last_digit = detected
    return "".join(digits)
