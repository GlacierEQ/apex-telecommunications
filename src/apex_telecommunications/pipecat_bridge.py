from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from .cognition import CompliancePolicy, PipecatBridgeEvent, TurnAssessment, classify_utterance
from .conversation import (
    PolicyBoundedResponder,
    PreCallContext,
    ResponseGenerator,
    SttEngine,
    TranscriptResult,
    VoiceProviderUnavailableError,
)
from .core import ContractEnforcer, OperationReceipt, ProviderObservation, ReadBack, Submit
from .voice import bytes_to_pcm16, encode_wav_pcm16, synthesize_dtmf


@dataclass(frozen=True)
class VoiceSynthesisResult:
    provider: str
    audio_bytes: bytes
    sample_rate: int
    format: Literal["wav", "ulaw"]


class TtsEngine(Protocol):
    @property
    def name(self) -> str: ...

    def synthesize(self, text: str) -> VoiceSynthesisResult: ...


class PiperTtsAdapter:
    def __init__(self, model_path: Path | str, binary: str = "piper") -> None:
        self.model_path = Path(model_path)
        self.binary = binary

    @property
    def name(self) -> str:
        return "piper-local"

    def synthesize(self, text: str) -> VoiceSynthesisResult:
        if not text.strip():
            raise ValueError("Synthesis text must not be empty")
        exe = shutil.which(self.binary)
        if exe is None:
            raise VoiceProviderUnavailableError(f"Piper binary not found in PATH: {self.binary}")
        if not self.model_path.is_file():
            raise VoiceProviderUnavailableError(f"Piper ONNX model not found: {self.model_path}")
        proc = subprocess.run(
            [exe, "--model", str(self.model_path), "--output-raw"],
            input=text.encode("utf-8"),
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise VoiceProviderUnavailableError(proc.stderr.decode("utf-8", "replace"))
        pcm_samples = bytes_to_pcm16(proc.stdout)
        return VoiceSynthesisResult(
            provider=self.name,
            audio_bytes=encode_wav_pcm16(pcm_samples, sample_rate=22050),
            sample_rate=22050,
            format="wav",
        )


class OpenAiTtsAdapter:
    def __init__(self, model: str = "gpt-4o-mini-tts", voice: str = "alloy") -> None:
        self.model = model
        self.voice = voice

    @property
    def name(self) -> str:
        return "openai-tts"

    def synthesize(self, text: str) -> VoiceSynthesisResult:
        if not text.strip():
            raise ValueError("Synthesis text must not be empty")
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise VoiceProviderUnavailableError("OPENAI_API_KEY is not configured")
        import json
        import urllib.error
        import urllib.request

        payload = json.dumps(
            {
                "model": self.model,
                "voice": self.voice,
                "input": text,
                "response_format": "wav",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/audio/speech",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                if resp.status != 200:
                    raise VoiceProviderUnavailableError(f"OpenAI TTS HTTP {resp.status}")
                audio_bytes = resp.read()
        except urllib.error.URLError as exc:
            raise VoiceProviderUnavailableError(f"OpenAI TTS request failed: {exc}") from exc
        return VoiceSynthesisResult(
            provider=self.name,
            audio_bytes=audio_bytes,
            sample_rate=24000,
            format="wav",
        )


class DtmfSignalAdapter:
    @property
    def name(self) -> str:
        return "dtmf-dsp"

    def synthesize(self, text: str) -> VoiceSynthesisResult:
        digits = "".join(ch for ch in text.upper() if ch in "0123456789*#ABCD")
        if not digits:
            raise ValueError("No valid DTMF symbols found in text")
        samples = synthesize_dtmf(digits, sample_rate=8000)
        return VoiceSynthesisResult(
            provider=self.name,
            audio_bytes=encode_wav_pcm16(samples, sample_rate=8000),
            sample_rate=8000,
            format="wav",
        )


@dataclass(frozen=True)
class VoiceTurnOutcome:
    assessment: TurnAssessment
    receipt: OperationReceipt | None
    synthesis: VoiceSynthesisResult | None
    transcript: TranscriptResult | None = None
    reply_text: str | None = None


class PipecatVoicePipeline:
    def __init__(
        self,
        enforcer: ContractEnforcer,
        policy: CompliancePolicy,
        tts: TtsEngine,
        stt: SttEngine | None = None,
        responder: ResponseGenerator | None = None,
    ) -> None:
        self.enforcer = enforcer
        self.policy = policy
        self.tts = tts
        self.stt = stt
        self.responder: ResponseGenerator = responder or PolicyBoundedResponder()

    def handle_turn(
        self,
        event: PipecatBridgeEvent,
        operator: str = "pipecat-cognition",
        pre_call: PreCallContext | None = None,
        transcript: TranscriptResult | None = None,
    ) -> VoiceTurnOutcome:
        assessment = classify_utterance(event.utterance)
        if assessment.opt_out_triggered:
            return VoiceTurnOutcome(
                assessment=assessment, receipt=None, synthesis=None, transcript=transcript
            )
        if not self.policy.check_outbound(
            event.destination, event.channel, event.local_hour, event.utterance
        ):
            blocked = self.enforcer.record_blocked(
                event.operation_id, operator, "VOICE_TURN", "COMPLIANCE_POLICY_DENIED"
            )
            return VoiceTurnOutcome(
                assessment=assessment, receipt=blocked, synthesis=None, transcript=transcript
            )
        return self._execute_and_speak(event, assessment, operator, pre_call, transcript)

    def _execute_and_speak(
        self,
        event: PipecatBridgeEvent,
        assessment: TurnAssessment,
        operator: str,
        pre_call: PreCallContext | None,
        transcript: TranscriptResult | None,
    ) -> VoiceTurnOutcome:
        try:
            draft = self.responder.generate_reply(assessment, pre_call)
        except VoiceProviderUnavailableError:
            blocked = self.enforcer.record_blocked(
                event.operation_id, operator, "VOICE_TURN", "RESPONDER_UNAVAILABLE"
            )
            return VoiceTurnOutcome(
                assessment=assessment, receipt=blocked, synthesis=None, transcript=transcript
            )
        if draft.blocked_concession is not None:
            blocked = self.enforcer.record_blocked(
                event.operation_id, operator, "VOICE_TURN", "PROHIBITED_CONCESSION_BLOCKED"
            )
            return VoiceTurnOutcome(
                assessment=assessment, receipt=blocked, synthesis=None, transcript=transcript
            )
        action = draft.action_override or (
            "TRANSFER_HUMAN" if assessment.requires_human_escalation else "VOICE_TURN"
        )
        receipt = self.enforcer.execute(
            event.operation_id,
            operator,
            action,
            context={"session_id": event.session_id, "destination": event.destination},
        )
        return self._synthesize_safe(
            event, assessment, operator, action, receipt, draft.text, transcript
        )

    def _synthesize_safe(
        self,
        event: PipecatBridgeEvent,
        assessment: TurnAssessment,
        operator: str,
        action: str,
        receipt: OperationReceipt,
        reply_text: str,
        transcript: TranscriptResult | None,
    ) -> VoiceTurnOutcome:
        if receipt.result not in {"SUBMITTED", "COMPLETED"} or not reply_text:
            return VoiceTurnOutcome(
                assessment=assessment,
                receipt=receipt,
                synthesis=None,
                transcript=transcript,
                reply_text=reply_text,
            )
        try:
            synthesis = self.tts.synthesize(reply_text)
        except (VoiceProviderUnavailableError, ValueError):
            blocked = self.enforcer.record_blocked(
                f"{event.operation_id}:tts", operator, action, "TTS_PROVIDER_UNAVAILABLE"
            )
            return VoiceTurnOutcome(
                assessment=assessment,
                receipt=blocked,
                synthesis=None,
                transcript=transcript,
                reply_text=reply_text,
            )
        return VoiceTurnOutcome(
            assessment=assessment,
            receipt=receipt,
            synthesis=synthesis,
            transcript=transcript,
            reply_text=reply_text,
        )

    def handle_audio_turn(
        self,
        session_id: str,
        destination: str,
        audio_bytes: bytes,
        local_hour: int,
        operation_id: str,
        pre_call: PreCallContext | None = None,
        operator: str = "pipecat-cognition",
    ) -> VoiceTurnOutcome:
        if self.stt is None:
            blocked = self.enforcer.record_blocked(
                operation_id, operator, "VOICE_TURN", "STT_NOT_CONFIGURED"
            )
            return VoiceTurnOutcome(
                assessment=classify_utterance(""), receipt=blocked, synthesis=None
            )
        try:
            tx = self.stt.transcribe(audio_bytes)
        except VoiceProviderUnavailableError:
            blocked = self.enforcer.record_blocked(
                operation_id, operator, "VOICE_TURN", "STT_PROVIDER_UNAVAILABLE"
            )
            return VoiceTurnOutcome(
                assessment=classify_utterance(""), receipt=blocked, synthesis=None
            )
        event = PipecatBridgeEvent(
            session_id=session_id,
            channel="voice",
            destination=destination,
            utterance=tx.text,
            local_hour=local_hour,
            operation_id=operation_id,
        )
        return self.handle_turn(event, operator=operator, pre_call=pre_call, transcript=tx)

    def recover_turn(self, operation_id: str) -> OperationReceipt:
        return self.enforcer.reconcile(operation_id)


def make_inprocess_voice_route(provider_prefix: str = "pipecat") -> tuple[Submit, ReadBack]:
    seen: dict[str, tuple[str, str]] = {}

    def submit(op_id: str, _operator: str, action: str, _ctx: object) -> ProviderObservation:
        pid = f"{provider_prefix}-{op_id}"
        seen[pid] = (op_id, action)
        return ProviderObservation(op_id, action, pid, "queued")

    def read_back(provider_id: str) -> ProviderObservation:
        op_id, action = seen[provider_id]
        return ProviderObservation(op_id, action, provider_id, "completed")

    return submit, read_back
