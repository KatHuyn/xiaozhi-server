import os
import re
import time
import unicodedata

import requests

from config.logger import setup_logging
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType
from typing import List, Optional, Tuple

TAG = __name__
logger = setup_logging()

AMBIGUOUS_SHORT_ENGLISH = {
    "see",
    "see them",
    "sin",
    "sintel",
}

VIETNAMESE_HINT_PATTERN = re.compile(
    r"\b("
    r"xin|chao|cam|on|khong|duoc|minh|ban|giup|nhe|toi|vui\s*long"
    r")\b",
    re.IGNORECASE,
)

VIETNAMESE_RETRY_BLOCKLIST = re.compile(
    r"\b("
    r"subscribe|kenh|theo\s*doi|hen\s*gap\s*lai|video|like|share"
    r")\b",
    re.IGNORECASE,
)


def _safe_float(value) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _ascii_fold(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[0-9A-Za-z\u00C0-\u024F]+", text or "")


def _ascii_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _ascii_fold(text).lower()).strip()


class ASRProvider(ASRProviderBase):
    def __init__(self, config: dict, delete_audio_file: bool):
        self.interface_type = InterfaceType.NON_STREAM
        self.api_key = config.get("api_key")
        self.api_url = config.get("base_url")
        self.model = config.get("model_name")
        self.output_dir = config.get("output_dir")
        self.delete_audio_file = delete_audio_file
        self.temperature = config.get("temperature", 0)
        self.language = (config.get("language") or "").strip() or None
        self.prompt = (config.get("prompt") or "").strip() or None
        self.min_avg_logprob = _safe_float(config.get("min_avg_logprob")) or -1.1
        self.max_no_speech_prob = _safe_float(config.get("max_no_speech_prob")) or 0.85
        self.max_compression_ratio = _safe_float(
            config.get("max_compression_ratio")
        ) or 2.4

        os.makedirs(self.output_dir, exist_ok=True)

    def requires_file(self) -> bool:
        return True

    def _build_request_data(
        self, override_language: str | None = None, override_prompt: str | None = None
    ) -> dict:
        data = {
            "model": self.model,
            "response_format": "verbose_json",
        }

        if self.temperature is not None:
            data["temperature"] = self.temperature

        language = override_language if override_language is not None else self.language
        if language:
            data["language"] = language

        prompt = override_prompt if override_prompt is not None else self.prompt
        if prompt:
            data["prompt"] = prompt

        return data

    def _is_latin_like(self, text: str) -> bool:
        if not text:
            return False
        folded = _ascii_fold(text)
        return bool(re.search(r"[A-Za-z]", folded)) and not re.search(
            r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", text
        )

    def _extract_metrics(self, payload: dict, text: str) -> dict:
        segments = payload.get("segments") or []

        avg_values = [
            value
            for value in (_safe_float(segment.get("avg_logprob")) for segment in segments)
            if value is not None
        ]
        no_speech_values = [
            value
            for value in (
                _safe_float(segment.get("no_speech_prob")) for segment in segments
            )
            if value is not None
        ]
        compression_values = [
            value
            for value in (
                _safe_float(segment.get("compression_ratio")) for segment in segments
            )
            if value is not None
        ]

        avg_logprob = (
            sum(avg_values) / len(avg_values)
            if avg_values
            else _safe_float(payload.get("avg_logprob"))
        )
        max_no_speech_prob = (
            max(no_speech_values)
            if no_speech_values
            else _safe_float(payload.get("no_speech_prob"))
        )
        max_compression_ratio = (
            max(compression_values)
            if compression_values
            else _safe_float(payload.get("compression_ratio"))
        )

        low_confidence = False
        latin_like = self._is_latin_like(text)
        if avg_logprob is not None:
            if latin_like and avg_logprob <= self.min_avg_logprob:
                low_confidence = True
            elif not latin_like and avg_logprob <= self.min_avg_logprob - 0.8:
                low_confidence = True

        if (
            max_no_speech_prob is not None
            and max_no_speech_prob >= self.max_no_speech_prob
        ):
            low_confidence = True

        if (
            max_compression_ratio is not None
            and max_compression_ratio >= self.max_compression_ratio
        ):
            low_confidence = True

        return {
            "avg_logprob": avg_logprob,
            "no_speech_prob": max_no_speech_prob,
            "compression_ratio": max_compression_ratio,
            "low_confidence": low_confidence,
        }

    def _log_result(self, prefix: str, elapsed: float, result: dict):
        logger.bind(tag=TAG).info(
            f'{prefix} ({elapsed:.2f}s): "{result.get("content", "")}"'
        )

        metric_parts = []
        avg_logprob = _safe_float(result.get("avg_logprob"))
        no_speech_prob = _safe_float(result.get("no_speech_prob"))
        compression_ratio = _safe_float(result.get("compression_ratio"))
        language = result.get("language")

        if avg_logprob is not None:
            metric_parts.append(f"avg_logprob={avg_logprob:.3f}")
        if no_speech_prob is not None:
            metric_parts.append(f"max_no_speech_prob={no_speech_prob:.3f}")
        if compression_ratio is not None:
            metric_parts.append(f"max_compression_ratio={compression_ratio:.3f}")
        if language:
            metric_parts.append(f"detected_language={language}")

        if metric_parts:
            logger.bind(tag=TAG).info(f"{prefix} metrics: {', '.join(metric_parts)}")

    def _transcribe_file(
        self,
        file_path: str,
        override_language: str | None = None,
        override_prompt: str | None = None,
        log_prefix: str = "ASR",
    ) -> dict:
        logger.bind(tag=TAG).info(f"file path: {file_path}")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = self._build_request_data(override_language, override_prompt)

        with open(file_path, "rb") as audio_file:
            files = {"file": audio_file}
            start_time = time.time()
            response = requests.post(
                self.api_url,
                files=files,
                data=data,
                headers=headers,
                timeout=120,
            )
            elapsed = time.time() - start_time

        if response.status_code != 200:
            raise Exception(f"API request failed: {response.status_code} - {response.text}")

        payload = response.json()
        text = _normalize_space(payload.get("text", ""))
        result = {
            "content": text,
            "language": payload.get("language"),
        }
        result.update(self._extract_metrics(payload, text))
        self._log_result(log_prefix, elapsed, result)
        return result

    def _looks_like_ambiguous_english_short(self, result: dict) -> bool:
        text = _normalize_space(result.get("content", ""))
        if not text or not self._is_latin_like(text):
            return False

        language = (result.get("language") or "").casefold()
        if language and language not in {"en", "english"}:
            return False

        normalized = _ascii_key(text)
        tokens = re.findall(r"[a-z']+", normalized)
        if not tokens or len(tokens) > 3:
            return False

        avg_logprob = _safe_float(result.get("avg_logprob"))
        no_speech_prob = _safe_float(result.get("no_speech_prob"))

        if normalized in AMBIGUOUS_SHORT_ENGLISH:
            return True

        if not result.get("low_confidence"):
            return False

        if (
            len(tokens) <= 2
            and sum(len(token) for token in tokens) <= 10
            and avg_logprob is not None
            and avg_logprob <= -1.15
        ):
            return True

        if (
            len(tokens) == 1
            and len(tokens[0]) <= 4
            and no_speech_prob is not None
            and no_speech_prob >= 0.88
        ):
            return True

        return False

    def _has_vietnamese_markers(self, text: str) -> bool:
        if not text:
            return False

        lowered = text.lower()
        if re.search(r"[\u0103\u00e2\u00ea\u00f4\u01a1\u01b0\u0111]", lowered):
            return True

        folded = _ascii_fold(lowered)
        return bool(VIETNAMESE_HINT_PATTERN.search(folded))

    def _candidate_score(self, result: dict) -> float:
        score = _safe_float(result.get("avg_logprob"))
        if score is None:
            score = -2.5

        no_speech_prob = _safe_float(result.get("no_speech_prob"))
        if no_speech_prob is not None:
            score -= 0.60 * no_speech_prob

        compression_ratio = _safe_float(result.get("compression_ratio"))
        if compression_ratio is not None and compression_ratio > 1.0:
            score -= 0.25 * (compression_ratio - 1.0)

        text = _normalize_space(result.get("content", ""))
        if not text:
            score -= 2.0
        elif self._has_vietnamese_markers(text):
            score += 0.35

        language = (result.get("language") or "").casefold()
        if language in {"vi", "vietnamese"}:
            score += 0.15

        return score

    def _retry_output_looks_implausible(self, primary: dict, retry_vi: dict) -> bool:
        primary_text = _normalize_space(primary.get("content", ""))
        retry_text = _normalize_space(retry_vi.get("content", ""))
        if not retry_text:
            return True

        primary_tokens = _tokenize_words(primary_text)
        retry_tokens = _tokenize_words(retry_text)
        retry_ascii = _ascii_key(retry_text)

        if VIETNAMESE_RETRY_BLOCKLIST.search(retry_ascii):
            return True

        if len(primary_tokens) <= 2 and len(retry_tokens) >= 7:
            return True

        if len(retry_tokens) > max(6, len(primary_tokens) * 3 + 3):
            return True

        if len(retry_text) > max(24, len(primary_text) * 4 + 8):
            return True

        return False

    def _should_prefer_vietnamese_retry(self, primary: dict, retry_vi: dict) -> bool:
        retry_text = _normalize_space(retry_vi.get("content", ""))
        if not retry_text:
            return False

        if self._retry_output_looks_implausible(primary, retry_vi):
            return False

        retry_language = (retry_vi.get("language") or "").casefold()
        retry_has_vi_signal = self._has_vietnamese_markers(retry_text) or retry_language in {
            "vi",
            "vietnamese",
        }
        if not retry_has_vi_signal:
            return False

        primary_score = self._candidate_score(primary)
        retry_score = self._candidate_score(retry_vi)
        required_margin = 0.20

        if primary.get("low_confidence"):
            required_margin = 0.05

        if self._has_vietnamese_markers(retry_text):
            required_margin -= 0.10

        return retry_score >= primary_score + required_margin

    async def speech_to_text(
        self,
        opus_data: List[bytes],
        session_id: str,
        audio_format="opus",
        artifacts=None,
    ) -> Tuple[Optional[str], Optional[str]]:
        file_path = None
        try:
            if artifacts is None:
                return "", None

            file_path = artifacts.file_path
            if not file_path:
                return "", None

            primary_result = self._transcribe_file(file_path)
            final_result = primary_result

            if self._looks_like_ambiguous_english_short(primary_result):
                retry_result = self._transcribe_file(
                    file_path,
                    override_language="vi",
                    override_prompt=(
                        "Transcribe Vietnamese speech exactly as spoken. "
                        "Do not translate. Keep short utterances faithful."
                    ),
                    log_prefix="ASR retry[vi]",
                )
                if self._should_prefer_vietnamese_retry(primary_result, retry_result):
                    final_result = retry_result
                    logger.bind(tag=TAG).info(
                        f'Using ASR retry[vi] result: "{final_result.get("content", "")}"'
                    )

            return final_result, file_path
        except Exception as e:
            logger.bind(tag=TAG).error(f"Speech recognition failed: {e}")
            return "", file_path
