from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from .cognition import CompliancePolicy, PipecatBridgeEvent, TurnAssessment, classify_utterance
from .core import ContractEnforcer, OperationReceipt, ProviderObservation, ReadBack, Submit
from .voice import bytes_to_pcm16, encode_wav_pcm16, synthesize_dtmf


class VoiceProviderUnavailableError(RuntimeError):
    """Raised when an external voice engine binary, model, or credential is missing."""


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


class PipecatVoicePipeline:
    def __init__(
        self,
        enforcer: ContractEnforcer,
        policy: CompliancePolicy,
        tts: TtsEngine,
    ) -> None:
        self.enforcer = enforcer
        self.policy = policy
        self.tts = tts

    def handle_turn(self, event: PipecatBridgeEvent, operator: str = "pipecat-cognition") -> VoiceTurnOutcome:
        assessment = classify_utterance(event.utterance)
        if assessment.opt_out_triggered:
            return VoiceTurnOutcome(assessment=assessment, receipt=None, synthesis=None)
        if not self.policy.check_outbound(event.destination, event.channel, event.local_hour, event.utterance):
            blocked = self.enforcer.record_blocked(
                event.operation_id,
                operator,
                "VOICE_TURN",
                "COMPLIANCE_POLICY_DENIED",
            )
            return VoiceTurnOutcome(assessment=assessment, receipt=blocked, synthesis=None)
        action = "TRANSFER_HUMAN" if assessment.requires_human_escalation else "VOICE_TURN"
        receipt = self.enforcer.execute(
            event.operation_id,
            operator,
            action,
            context={"session_id": event.session_id, "destination": event.destination},
        )
        synthesis: VoiceSynthesisResult | None = None
        if receipt.result in {"SUBMITTED", "COMPLETED"}:
            reply_text = "911" if assessment.intent == "EMERGENCY" else "0" if assessment.requires_human_escalation else "1"
            synthesis = self.tts.synthesize(reply_text)
        return VoiceTurnOutcome(assessment=assessment, receipt=receipt, synthesis=synthesis)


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
