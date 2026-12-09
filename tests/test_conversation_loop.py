from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

from apex_telecommunications import (
    CompliancePolicy,
    ContractEnforcer,
    DtmfDecoderSttAdapter,
    DtmfSignalAdapter,
    OpenAiChatResponder,
    OpenAiSttAdapter,
    PipecatBridgeEvent,
    PipecatVoicePipeline,
    PiperTtsAdapter,
    PolicyBoundedResponder,
    PreCallContext,
    ProviderObservation,
    ProviderState,
    ReceiptStore,
    VoiceProviderUnavailableError,
    WhisperCliSttAdapter,
    classify_utterance,
    decode_wav_pcm16,
    detect_dtmf_sequence,
    encode_wav_pcm16,
    make_inprocess_voice_route,
    synthesize_dtmf,
)


class ConversationLoopTests(unittest.TestCase):
    def test_full_audio_loop_listen_understand_speak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ReceiptStore(Path(tmp) / "conv.db")
            enforcer = ContractEnforcer(store=store)
            submit, read_back = make_inprocess_voice_route()
            enforcer.register_route("VOICE_TURN", submit, read_back)
            pipe = PipecatVoicePipeline(
                enforcer=enforcer,
                policy=CompliancePolicy(quiet_start_hour=21, quiet_end_hour=8),
                tts=DtmfSignalAdapter(),
                stt=DtmfDecoderSttAdapter(),
                responder=PolicyBoundedResponder(),
            )
            inbound_wav = encode_wav_pcm16(synthesize_dtmf("1", sample_rate=8000), sample_rate=8000)
            outcome = pipe.handle_audio_turn(
                session_id="sess-audio",
                destination="+18085550199",
                audio_bytes=inbound_wav,
                local_hour=14,
                operation_id="op-audio-1",
                pre_call=PreCallContext(objective="verify status", facts_allowed=("808",)),
            )
            assert outcome.transcript is not None
            self.assertEqual(outcome.transcript.text, "1")
            self.assertEqual(outcome.assessment.intent, "CONFIRM")
            assert outcome.receipt is not None
            self.assertEqual(outcome.receipt.result, "COMPLETED")
            self.assertEqual(outcome.reply_text, "808")
            assert outcome.synthesis is not None
            out_samples, rate = decode_wav_pcm16(outcome.synthesis.audio_bytes)
            self.assertEqual(detect_dtmf_sequence(out_samples, sample_rate=rate), "808")
            self.assertTrue(store.verify_stored_digests())
            store.close()

    def test_silence_wav_blocks_stt_without_fake_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ReceiptStore(Path(tmp) / "silence.db")
            enforcer = ContractEnforcer(store=store)
            pipe = PipecatVoicePipeline(
                enforcer=enforcer,
                policy=CompliancePolicy(),
                tts=DtmfSignalAdapter(),
                stt=DtmfDecoderSttAdapter(),
            )
            silence_wav = encode_wav_pcm16([0] * 1600, sample_rate=8000)
            outcome = pipe.handle_audio_turn(
                "sess-s", "+18085550199", silence_wav, 14, "op-silence"
            )
            self.assertIsNone(outcome.transcript)
            assert outcome.receipt is not None
            self.assertEqual(outcome.receipt.result, "BLOCKED")
            self.assertEqual(outcome.receipt.reason, "STT_PROVIDER_UNAVAILABLE")
            self.assertTrue(store.verify_stored_digests())
            store.close()

    def test_prohibited_concession_and_phrase_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ReceiptStore(Path(tmp) / "concession.db")
            enforcer = ContractEnforcer(store=store)
            submit, read_back = make_inprocess_voice_route()
            enforcer.register_route("VOICE_TURN", submit, read_back)
            pipe = PipecatVoicePipeline(enforcer, CompliancePolicy(), DtmfSignalAdapter())

            blocked_out = pipe.handle_turn(
                PipecatBridgeEvent("s1", "voice", "+18085550199", "yes", 14, "op-concession"),
                pre_call=PreCallContext(
                    objective="status check",
                    facts_allowed=("we waive all claims today",),
                    prohibited_concessions=("waive all claims",),
                ),
            )
            assert blocked_out.receipt is not None
            self.assertEqual(blocked_out.receipt.result, "BLOCKED")
            self.assertEqual(blocked_out.receipt.reason, "PROHIBITED_CONCESSION_BLOCKED")
            self.assertIsNone(blocked_out.synthesis)

            opt_out = classify_utterance("Please stop calling this number")
            self.assertEqual(opt_out.intent, "OPT_OUT_STOP")
            self.assertTrue(opt_out.opt_out_triggered)
            store.close()

    def test_fail_closed_adapters_and_turn_recovery(self) -> None:
        with self.assertRaises(VoiceProviderUnavailableError):
            WhisperCliSttAdapter(binary="whisper-missing").transcribe(b"RIFFdata")

        saved = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with self.assertRaises(VoiceProviderUnavailableError):
                OpenAiSttAdapter().transcribe(b"RIFFdata")
            with self.assertRaises(VoiceProviderUnavailableError):
                OpenAiChatResponder().generate_reply(classify_utterance("hello"))
        finally:
            if saved is not None:
                os.environ["OPENAI_API_KEY"] = saved

        enforcer = ContractEnforcer()
        sent: list[str] = []
        states = iter(["ringing", "completed"])

        def submit(op_id: str, _op: str, action: str, _ctx: Any) -> ProviderObservation:
            sent.append(op_id)
            return ProviderObservation(op_id, action, "prov-9", "queued")

        def read_back(provider_id: str) -> ProviderObservation:
            st: ProviderState = "ringing" if next(states) == "ringing" else "completed"
            return ProviderObservation("op-rec-1", "VOICE_TURN", provider_id, st)

        enforcer.register_route("VOICE_TURN", submit, read_back)
        pipe = PipecatVoicePipeline(
            enforcer=enforcer,
            policy=CompliancePolicy(),
            tts=PiperTtsAdapter("/missing.onnx", binary="piper-missing"),
        )
        first = pipe.handle_turn(PipecatBridgeEvent("s1", "voice", "+18085550199", "yes", 14, "op-rec-1"))
        assert first.receipt is not None
        self.assertEqual(first.receipt.result, "BLOCKED")
        self.assertEqual(first.receipt.reason, "TTS_PROVIDER_UNAVAILABLE")

        recovered = pipe.recover_turn("op-rec-1")
        self.assertEqual(recovered.result, "COMPLETED")
        self.assertEqual(len(sent), 1)
