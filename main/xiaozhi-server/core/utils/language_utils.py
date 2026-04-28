from typing import Any


DEFAULT_LANGUAGE_CODE = "zh_CN"
DEFAULT_FALLBACK_LANGUAGE = "vi_VN"

LANGUAGE_ALIASES = {
    "zh": "zh_CN",
    "zh_cn": "zh_CN",
    "zh_hans": "zh_CN",
    "zh-hans": "zh_CN",
    "zh_hk": "zh_HK",
    "zh-hk": "zh_HK",
    "zh_tw": "zh_TW",
    "zh-tw": "zh_TW",
    "chinese": "zh_CN",
    "mandarin": "zh_CN",
    "cantonese": "zh_HK",
    "en": "en_US",
    "en_us": "en_US",
    "english": "en_US",
    "vi": "vi_VN",
    "vi_vn": "vi_VN",
    "vietnamese": "vi_VN",
    "ja": "ja_JP",
    "ja_jp": "ja_JP",
    "japanese": "ja_JP",
    "ko": "ko_KR",
    "ko_kr": "ko_KR",
    "korean": "ko_KR",
    "es": "es_ES",
    "es_es": "es_ES",
    "spanish": "es_ES",
    "id": "id_ID",
    "id_id": "id_ID",
    "indonesian": "id_ID",
    "pt": "pt_PT",
    "pt_pt": "pt_PT",
    "portuguese": "pt_PT",
}

LANGUAGE_NAMES = {
    "zh_CN": "Chinese",
    "zh_HK": "Chinese",
    "zh_TW": "Chinese",
    "en_US": "English",
    "vi_VN": "Vietnamese",
    "ja_JP": "Japanese",
    "ko_KR": "Korean",
    "es_ES": "Spanish",
    "id_ID": "Indonesian",
    "pt_PT": "Portuguese",
}

ASR_CLARIFY_RESPONSES = {
    "vi": "Bạn nói lại giúp mình nhé.",
    "en": "Please say that again for me.",
    "es": "Dilo de nuevo, por favor.",
    "id": "Tolong ucapkan lagi ya.",
    "pt": "Pode repetir, por favor?",
    "zh": "麻烦再说一遍。",
    "ja": "もう一度お願いします。",
    "ko": "한 번만 다시 말씀해 주세요.",
}

SYSTEM_ERROR_RESPONSES = {
    "vi": "Hệ thống đang bận, bạn thử lại sau nhé.",
    "en": "The system is busy right now. Please try again in a moment.",
    "es": "El sistema esta ocupado ahora mismo. Intentalo de nuevo en un momento.",
    "id": "Sistem sedang sibuk sekarang. Coba lagi sebentar ya.",
    "pt": "O sistema esta ocupado agora. Tente novamente daqui a pouco.",
    "zh": "主人，小智现在有点忙，我们稍后再试吧。",
    "ja": "今は少し混み合っています。少ししてからもう一度お試しください。",
    "ko": "지금 시스템이 조금 바쁩니다. 잠시 후 다시 시도해 주세요.",
}

TOOL_TIMEOUT_RESPONSES = {
    "vi": "Công cụ đang bận hoặc phản hồi chậm. Bạn thử lại sau nhé.",
    "en": "The tool is busy or timed out. Please try again in a moment.",
    "es": "La herramienta esta ocupada o demoro demasiado. Intentalo de nuevo en un momento.",
    "id": "Tool sedang sibuk atau timeout. Coba lagi sebentar ya.",
    "pt": "A ferramenta esta ocupada ou demorou demais. Tente novamente daqui a pouco.",
    "zh": "工具调用超时，请一会再试下哈。",
    "ja": "ツールの応答が遅いようです。少ししてからもう一度お試しください。",
    "ko": "도구 응답이 늦어졌습니다. 잠시 후 다시 시도해 주세요.",
}


def normalize_language_code(
    language: str | None, default: str | None = DEFAULT_LANGUAGE_CODE
) -> str | None:
    if language is None:
        return default

    raw = str(language).strip()
    if not raw:
        return default

    normalized = raw.replace("-", "_").casefold()
    aliased = LANGUAGE_ALIASES.get(normalized)
    if aliased:
        return aliased

    parts = normalized.split("_", 1)
    if len(parts) == 2 and len(parts[0]) == 2 and len(parts[1]) == 2:
        return f"{parts[0].lower()}_{parts[1].upper()}"

    if len(normalized) == 2:
        aliased = LANGUAGE_ALIASES.get(normalized)
        if aliased:
            return aliased

    return default


def get_language_family(language: str | None, default: str = "zh") -> str:
    normalized = normalize_language_code(language, default=None)
    if not normalized:
        return default
    return normalized.split("_", 1)[0].lower()


def get_default_reply_language(config: dict | None) -> str:
    config = config or {}
    selected_tts = config.get("selected_module", {}).get("TTS", "")
    raw_language = (
        config.get("TTS", {})
        .get(selected_tts, {})
        .get("language")
        or ""
    )
    normalized = str(raw_language).strip().casefold()
    if not normalized or normalized == "same as the user":
        return DEFAULT_FALLBACK_LANGUAGE
    return (
        normalize_language_code(raw_language, default=DEFAULT_FALLBACK_LANGUAGE)
        or DEFAULT_FALLBACK_LANGUAGE
    )


def get_connection_language(conn: Any, default: str | None = None) -> str:
    turn_language = normalize_language_code(
        getattr(conn, "current_turn_language", None), default=None
    )
    if turn_language:
        return turn_language

    asr_language = normalize_language_code(
        getattr(conn, "current_asr_language", None), default=None
    )
    if asr_language:
        return asr_language

    if default is not None:
        return (
            normalize_language_code(default, default=DEFAULT_FALLBACK_LANGUAGE)
            or DEFAULT_FALLBACK_LANGUAGE
        )

    return get_default_reply_language(getattr(conn, "config", None))


def get_prompt_language_name(
    language: str | None, fallback: str | None = DEFAULT_FALLBACK_LANGUAGE
) -> str:
    normalized = normalize_language_code(language, default=None) or normalize_language_code(
        fallback, default=DEFAULT_FALLBACK_LANGUAGE
    )
    return LANGUAGE_NAMES.get(normalized, "Chinese")


def get_asr_clarify_response(language: str | None) -> str:
    family = get_language_family(language, default="vi")
    return ASR_CLARIFY_RESPONSES.get(family, ASR_CLARIFY_RESPONSES["vi"])


def get_tool_timeout_response(language: str | None) -> str:
    family = get_language_family(language, default="vi")
    return TOOL_TIMEOUT_RESPONSES.get(family, TOOL_TIMEOUT_RESPONSES["vi"])


def get_system_error_response_text(
    config: dict | None, language: str | None = None
) -> str:
    config = config or {}
    family = get_language_family(language, default="")
    configured_response = config.get("system_error_response")

    if family in {"", "zh"}:
        return configured_response or SYSTEM_ERROR_RESPONSES["zh"]

    return SYSTEM_ERROR_RESPONSES.get(family, SYSTEM_ERROR_RESPONSES["en"])
