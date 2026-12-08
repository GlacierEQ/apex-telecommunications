from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .persistence import ReceiptStore
from .telecom_math import (
    analyze_sms_payload,
    erlang_b,
    erlang_c,
    normalize_e164,
    required_channels_for_gos,
)
from .voice import (
    analyze_vad_frames,
    decode_wav_pcm16,
    detect_dtmf_sequence,
    encode_wav_pcm16,
    pcm16_to_ulaw,
    synthesize_dtmf,
)


def _cmd_erlang(args: argparse.Namespace) -> dict[str, Any]:
    b_prob = erlang_b(args.erlangs, args.channels)
    c_prob = erlang_c(args.erlangs, args.channels) if args.channels > 0 else 1.0
    needed = required_channels_for_gos(args.erlangs, args.target_gos)
    return {
        "traffic_erlangs": args.erlangs,
        "channels": args.channels,
        "erlang_b_blocking": round(b_prob, 6),
        "erlang_c_delay": round(c_prob, 6),
        "target_gos": args.target_gos,
        "required_channels": needed,
    }


def _cmd_sms(args: argparse.Namespace) -> dict[str, Any]:
    seg = analyze_sms_payload(args.text)
    return {
        "encoding": seg.encoding,
        "units": seg.units,
        "segments": seg.segments,
        "max_per_segment": seg.max_per_segment,
    }


def _cmd_e164(args: argparse.Namespace) -> dict[str, Any]:
    return {"e164": normalize_e164(args.number, args.country_code)}


def _cmd_verify_chain(args: argparse.Namespace) -> dict[str, Any]:
    store = ReceiptStore(Path(args.db))
    try:
        receipts = store.load_all()
        valid = store.verify_stored_digests()
        return {
            "db": args.db,
            "receipt_count": len(receipts),
            "chain_valid": valid,
        }
    finally:
        store.close()


def _cmd_voice_dtmf(args: argparse.Namespace) -> dict[str, Any]:
    samples = synthesize_dtmf(args.digits, sample_rate=8000)
    wav_bytes = encode_wav_pcm16(samples, sample_rate=8000)
    out_path = Path(args.out)
    out_path.write_bytes(wav_bytes)
    ulaw_bytes = pcm16_to_ulaw(samples)
    detected = detect_dtmf_sequence(samples, sample_rate=8000)
    return {
        "digits": args.digits,
        "detected": detected,
        "wav_bytes": len(wav_bytes),
        "ulaw_bytes": len(ulaw_bytes),
        "out": str(out_path),
    }


def _cmd_voice_vad(args: argparse.Namespace) -> dict[str, Any]:
    wav_bytes = Path(args.wav).read_bytes()
    samples, sample_rate = decode_wav_pcm16(wav_bytes)
    vad_frames = analyze_vad_frames(samples, sample_rate=sample_rate)
    speech_frames = sum(1 for frame in vad_frames if frame.is_speech)
    return {
        "wav": args.wav,
        "sample_rate": sample_rate,
        "total_frames": len(vad_frames),
        "speech_frames": speech_frames,
        "detected_dtmf": detect_dtmf_sequence(samples, sample_rate=sample_rate),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="apex-telecom")
    sub = parser.add_subparsers(dest="command", required=True)

    p_erlang = sub.add_parser("erlang")
    p_erlang.add_argument("--erlangs", type=float, required=True)
    p_erlang.add_argument("--channels", type=int, required=True)
    p_erlang.add_argument("--target-gos", type=float, default=0.01)

    p_sms = sub.add_parser("sms")
    p_sms.add_argument("text")

    p_e164 = sub.add_parser("e164")
    p_e164.add_argument("number")
    p_e164.add_argument("--country-code", default="1")

    p_verify = sub.add_parser("verify-chain")
    p_verify.add_argument("--db", required=True)

    p_dtmf = sub.add_parser("voice-dtmf")
    p_dtmf.add_argument("digits")
    p_dtmf.add_argument("--out", required=True)

    p_vad = sub.add_parser("voice-vad")
    p_vad.add_argument("--wav", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "erlang": _cmd_erlang,
        "sms": _cmd_sms,
        "e164": _cmd_e164,
        "verify-chain": _cmd_verify_chain,
        "voice-dtmf": _cmd_voice_dtmf,
        "voice-vad": _cmd_voice_vad,
    }
    payload = dispatch[args.command](args)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
