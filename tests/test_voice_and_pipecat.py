from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from apex_telecommunications import (
    CompliancePolicy,
    ContractEnforcer,
    DtmfSignalAdapter,
    PipecatBridgeEvent,
    PipecatVoicePipeline,
    PiperTtsAdapter,
    ReceiptStore,
    VoiceProviderUnavailableError,
    analyze_vad_frames,
    chunk_rtp_frames,
    decode_wav_pcm16,
    detect_dtmf_sequence,
    encode_wav_pcm16,
    make_inprocess_voice_route,
    pcm16_to_ulaw,
    synthesize_dtmf,
    ulaw_to_pcm16,
)


class VoiceAndPipecatTests(unittest.TestCase):
    def test_g711_ulaw_roundtrip_and_wav_codec(self) -> None:
        samples = [-20000, -4000, -500, 0, 500, 4000, 20000]
        ulaw = pcm16_to_ulaw(samples)
        self.assertEqual(len(ulaw), len(samples))
        decoded = ulaw_to_pcm16(ulaw)
        for orig, rec in zip(samples, decoded, strict=True):
            tol = max(32, int(abs(orig) * 0.05))
            self.assertLessEqual(abs(orig - rec), tol)

        wav_bytes = encode_wav_pcm16(samples, sample_rate=8000)
        unpacked, rate = decode_wav_pcm16(wav_bytes)
        self.assertEqual(rate, 8000)
        self.assertEqual(unpacked, samples)

    def test_dtmf_synthesis_and_goertzel_detection_all_16_keys(self) -> None:
        sequence = "123A456B789C*0#D"
        samples = synthesize_dtmf(sequence, sample_rate=8000, tone_ms=80, gap_ms=40)
        detected = detect_dtmf_sequence(samples, sample_rate=8000, window_ms=40)
        self.assertEqual(detected, sequence)

        quiet_samples = synthesize_dtmf("808", sample_rate=8000, amplitude=2000)
        self.assertEqual(detect_dtmf_sequence(quiet_samples, sample_rate=8000), "808")

        broadband_noise = [((i * 1103515245 + 12345) % 20000) - 10000 for i in range(640)]
        self.assertEqual(detect_dtmf_sequence(broadband_noise, sample_rate=8000), "")

    def test_rtp_chunking_and_vad_speech_detection(self) -> None:
        silence = [0] * 1600
        burst = synthesize_dtmf("5", sample_rate=8000, tone_ms=120, gap_ms=0)
        combined = silence + burst + silence
        frames = chunk_rtp_frames(combined, sample_rate=8000, frame_ms=20)
        self.assertTrue(all(len(f) == 160 for f in frames))

        vad = analyze_vad_frames(combined, sample_rate=8000, frame_ms=20, energy_threshold=400.0)
        speech_indices = [r.frame_index for r in vad if r.is_speech]
        self.assertGreater(len(speech_indices), 0)
        self.assertFalse(vad[0].is_speech)
        self.assertTrue(vad[11].is_speech)

    def test_piper_adapter_fails_closed_when_binary_missing(self) -> None:
        adapter = PiperTtsAdapter("/nonexistent/model.onnx", binary="piper-nonexistent-bin")
        with self.assertRaises(VoiceProviderUnavailableError):
            adapter.synthesize("Hello from GlacierEQ")

    def test_pipecat_pipeline_end_to_end_with_persistence_and_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ReceiptStore(Path(tmp) / "voice.db")
            enforcer = ContractEnforcer(store=store)
            submit, read_back = make_inprocess_voice_route()
            enforcer.register_route("VOICE_TURN", submit, read_back)
            enforcer.register_route("TRANSFER_HUMAN", submit, read_back)

            pipeline = PipecatVoicePipeline(
                enforcer=enforcer,
                policy=CompliancePolicy(quiet_start_hour=21, quiet_end_hour=8),
                tts=DtmfSignalAdapter(),
            )

            normal = pipeline.handle_turn(
                PipecatBridgeEvent("s1", "voice", "+18085550199", "yes", 14, "op-v1")
            )
            self.assertEqual(normal.assessment.intent, "CONFIRM")
            assert normal.receipt is not None
            self.assertEqual(normal.receipt.result, "COMPLETED")
            assert normal.synthesis is not None
            wav_samples, rate = decode_wav_pcm16(normal.synthesis.audio_bytes)
            self.assertEqual(rate, 8000)
            self.assertEqual(detect_dtmf_sequence(wav_samples, sample_rate=8000), "1")

            quiet = pipeline.handle_turn(
                PipecatBridgeEvent("s1", "voice", "+18085550199", "yes", 23, "op-v2")
            )
            assert quiet.receipt is not None
            self.assertEqual(quiet.receipt.result, "BLOCKED")
            self.assertEqual(quiet.receipt.reason, "COMPLIANCE_POLICY_DENIED")
            self.assertIsNone(quiet.synthesis)
            self.assertIn("op-v2", [r.operation_id for r in store.load_all()])

            stop_turn = pipeline.handle_turn(
                PipecatBridgeEvent("s1", "sms", "+18085550199", "STOP", 14, "op-v3")
            )
            self.assertTrue(stop_turn.assessment.opt_out_triggered)
            self.assertIsNone(stop_turn.receipt)
            self.assertTrue(store.verify_stored_digests())
            store.close()

    def test_cli_voice_dtmf_and_vad_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "dtmf.wav"
            p1 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "apex_telecommunications.cli",
                    "voice-dtmf",
                    "808#",
                    "--out",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            res1 = json.loads(p1.stdout)
            self.assertEqual(res1["detected"], "808#")
            self.assertTrue(wav_path.is_file())

            p2 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "apex_telecommunications.cli",
                    "voice-vad",
                    "--wav",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            res2 = json.loads(p2.stdout)
            self.assertEqual(res2["detected_dtmf"], "808#")
            self.assertGreater(res2["speech_frames"], 0)
