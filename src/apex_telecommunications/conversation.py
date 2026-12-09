from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .cognition import TurnAssessment
from .voice import analyze_vad_frames, decode_wav_pcm16, detect_dtmf_sequence


class VoiceProviderUnavailableError(RuntimeError):
    """Raised when an external voice engine binary, model, or credential is missing."""


@dataclass(frozen=True)
class TranscriptResult:
    provider: str
    text: str
    confidence: float
    speech_frames: int


class SttEngine(Protocol):
    @property
    def name(self) -> str: ...

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 8000) -> TranscriptResult: ...


@dataclass(frozen=True)
class PreCallContext:
    objective: str
    facts_allowed: tuple[str, ...] = ()
    prohibited_concessions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReplyDraft:
    text: str
    action_override: str | None = None
    blocked_concession: str | None = None


class ResponseGenerator(Protocol):
    def generate_reply(
        self, assessment: TurnAssessment, pre_call: PreCallContext | None = None
    ) -> ReplyDraft: ...


class DtmfDecoderSttAdapter:
    @property
    def name(self) -> str:
        return "dtmf-goertzel"

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 8000) -> TranscriptResult:
        if not audio_bytes:
            raise VoiceProviderUnavailableError("Empty audio buffer")
        try:
            samples, wav_rate = decode_wav_pcm16(audio_bytes)
        except (OSError, ValueError) as exc:
            raise VoiceProviderUnavailableError(f"Invalid WAV payload: {exc}") from exc
        effective_rate = wav_rate or sample_rate
        vad = analyze_vad_frames(samples, sample_rate=effective_rate)
        speech_frames = sum(1 for frame in vad if frame.is_speech)
        if speech_frames == 0:
            raise VoiceProviderUnavailableError("No active speech frames detected")
        digits = detect_dtmf_sequence(samples, sample_rate=effective_rate)
        if not digits:
            raise VoiceProviderUnavailableError("No DTMF tones decoded")
        return TranscriptResult(
            provider=self.name,
            text=digits,
            confidence=1.0,
            speech_frames=speech_frames,
        )


class WhisperCliSttAdapter:
    def __init__(self, model_name: str = "base", binary: str = "whisper") -> None:
        self.model_name = model_name
        self.binary = binary

    @property
    def name(self) -> str:
        return "whisper-cli"

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 8000) -> TranscriptResult:
        if not audio_bytes:
            raise VoiceProviderUnavailableError("Empty audio buffer")
        exe = shutil.which(self.binary)
        if exe is None:
            raise VoiceProviderUnavailableError(f"Whisper binary not found in PATH: {self.binary}")
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            wav_path = tmp_path / "input.wav"
            wav_path.write_bytes(audio_bytes)
            proc = subprocess.run(
                [
                    exe,
                    str(wav_path),
                    "--model",
                    self.model_name,
                    "--output_format",
                    "txt",
                    "--output_dir",
                    tmp_dir,
                ],
                capture_output=True,
                check=False,
            )
            txt_path = tmp_path / "input.txt"
            if proc.returncode != 0 or not txt_path.is_file():
                err = proc.stderr.decode("utf-8", "replace").strip()
                raise VoiceProviderUnavailableError(f"Whisper CLI failed: {err or proc.returncode}")
            text = txt_path.read_text(encoding="utf-8").strip()
            if not text:
                raise VoiceProviderUnavailableError("Whisper CLI produced empty transcript")
            return TranscriptResult(
                provider=self.name,
                text=text,
                confidence=0.9,
                speech_frames=max(1, len(audio_bytes) // max(1, sample_rate // 25)),
            )


def _build_multipart_wav_body(
    boundary: str, model: str, audio_bytes: bytes
) -> bytes:
    parts = [
        f"--{boundary}\r\n".encode("ascii"),
        b'Content-Disposition: form-data; name="model"\r\n\r\n',
        model.encode("utf-8"),
        b"\r\n",
        f"--{boundary}\r\n".encode("ascii"),
        b'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n',
        b"Content-Type: audio/wav\r\n\r\n",
        audio_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode("ascii"),
    ]
    return b"".join(parts)


class OpenAiSttAdapter:
    def __init__(self, model: str = "gpt-4o-mini-transcribe") -> None:
        self.model = model

    @property
    def name(self) -> str:
        return "openai-stt"

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 8000) -> TranscriptResult:
        if not audio_bytes:
            raise VoiceProviderUnavailableError("Empty audio buffer")
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise VoiceProviderUnavailableError("OPENAI_API_KEY is not configured")
        boundary = f"----ApexStt{uuid.uuid4().hex}"
        body = _build_multipart_wav_body(boundary, self.model, audio_bytes)
        req = urllib.request.Request(
            "https://api.openai.com/v1/audio/transcriptions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                if resp.status != 200:
                    raise VoiceProviderUnavailableError(f"OpenAI STT HTTP {resp.status}")
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            raise VoiceProviderUnavailableError(f"OpenAI STT request failed: {exc}") from exc
        text = str(payload.get("text", "")).strip()
        if not text:
            raise VoiceProviderUnavailableError("OpenAI STT returned empty text")
        return TranscriptResult(
            provider=self.name,
            text=text,
            confidence=0.95,
            speech_frames=max(1, len(audio_bytes) // max(1, sample_rate // 25)),
        )


def guard_prohibited_concessions(
    reply_text: str, pre_call: PreCallContext | None
) -> str | None:
    if pre_call is None or not pre_call.prohibited_concessions:
        return None
    lowered = reply_text.lower()
    for phrase in pre_call.prohibited_concessions:
        token = phrase.strip()
        if token and token.lower() in lowered:
            return token
    return None


class PolicyBoundedResponder:
    def generate_reply(
        self, assessment: TurnAssessment, pre_call: PreCallContext | None = None
    ) -> ReplyDraft:
        action_override: str | None = None
        if assessment.intent == "OPT_OUT_STOP":
            candidate = ""
        elif assessment.intent == "EMERGENCY":
            candidate = "911"
            action_override = "TRANSFER_HUMAN"
        elif assessment.intent == "TRANSFER_HUMAN":
            candidate = "0"
            action_override = "TRANSFER_HUMAN"
        elif assessment.intent == "REPEAT":
            candidate = pre_call.objective if (pre_call and pre_call.objective) else "2"
        elif pre_call and pre_call.facts_allowed:
            candidate = pre_call.facts_allowed[0]
        else:
            candidate = "1"
        blocked = guard_prohibited_concessions(candidate, pre_call)
        if blocked is not None:
            return ReplyDraft(text="", action_override=action_override, blocked_concession=blocked)
        return ReplyDraft(text=candidate, action_override=action_override)


class OpenAiChatResponder:
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model

    def generate_reply(
        self, assessment: TurnAssessment, pre_call: PreCallContext | None = None
    ) -> ReplyDraft:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise VoiceProviderUnavailableError("OPENAI_API_KEY is not configured")
        sys_prompt = self._build_system_prompt(pre_call)
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": assessment.normalized_text},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        content = self._post_chat(req)
        blocked = guard_prohibited_concessions(content, pre_call)
        if blocked is not None:
            return ReplyDraft(text="", blocked_concession=blocked)
        return ReplyDraft(text=content)

    @staticmethod
    def _build_system_prompt(pre_call: PreCallContext | None) -> str:
        if pre_call is None:
            return "Respond concisely and accurately."
        facts = "; ".join(pre_call.facts_allowed) or "none"
        prohibited = "; ".join(pre_call.prohibited_concessions) or "none"
        return (
            f"Objective: {pre_call.objective}. "
            f"Allowed facts: {facts}. "
            f"Prohibited concessions: {prohibited}."
        )

    @staticmethod
    def _post_chat(req: urllib.request.Request) -> str:
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                if resp.status != 200:
                    raise VoiceProviderUnavailableError(f"OpenAI Chat HTTP {resp.status}")
                body = json.loads(resp.read().decode("utf-8"))
            choices = body["choices"]
            text = str(choices[0]["message"]["content"]).strip()
        except (urllib.error.URLError, json.JSONDecodeError, KeyError, IndexError) as exc:
            raise VoiceProviderUnavailableError(f"OpenAI Chat request failed: {exc}") from exc
        if not text:
            raise VoiceProviderUnavailableError("OpenAI Chat returned empty message")
        return text
