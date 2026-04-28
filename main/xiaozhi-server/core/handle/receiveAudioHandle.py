import asyncio
import json
import re
import time
import unicodedata
import uuid
from typing import TYPE_CHECKING

from core.handle.abortHandle import handleAbortMessage
from core.handle.intentHandler import handle_user_intent
from core.handle.sendAudioHandle import SentenceType, send_stt_message
from core.providers.tts.dto.dto import ContentType, TTSMessageDTO
from core.utils.dialogue import Message
from core.utils.language_utils import (
    get_asr_clarify_response,
    normalize_language_code,
)
from core.utils.output_counter import check_device_output_limit
from core.utils.util import audio_to_data

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__
ASR_FILLER_WORDS = {"um", "uh", "hmm", "erm", "ah", "eh"}
ASR_LANGUAGE_HINT_WORDS = {
    "english",
    "chinese",
    "vietnamese",
    "japanese",
    "korean",
    "mandarin",
    "cantonese",
}

SIMPLE_GREETING_REPLIES = {
    "vi": "Xin chào, mình đây. Bạn cần mình giúp gì nào?",
    "en": "Hello, I'm here. How can I help?",
    "es": "Hola, estoy aquí. En qué puedo ayudarte?",
    "id": "Halo, saya di sini. Ada yang bisa saya bantu?",
    "pt": "Olá, estou aqui. Como posso ajudar?",
    "zh": "你好，我在呢。想聊什么？",
    "ja": "こんにちは。どうしましたか？",
    "ko": "안녕하세요. 무엇을 도와드릴까요?",
}

SIMPLE_THANKS_REPLIES = {
    "vi": "Không có gì, mình luôn ở đây nếu bạn cần nhé.",
    "en": "You're welcome. I'm here if you need anything.",
    "es": "De nada. Estoy aquí si necesitas algo.",
    "id": "Sama-sama. Saya di sini kalau kamu butuh bantuan.",
    "pt": "De nada. Estou aqui se precisar de algo.",
    "zh": "不客气，我在呢。",
    "ja": "どういたしまして。必要ならまた呼んでください。",
    "ko": "천만에요. 필요하시면 또 불러주세요.",
}

SIMPLE_LATIN_SMALLTALK_KEYS = {
    "vi": {
        "greeting": {"xin chao", "chao", "chao ban", "alo"},
        "thanks": {"cam on", "cam on ban"},
    },
    "en": {
        "greeting": {"hello", "hi", "hey"},
        "thanks": {"thanks", "thank you", "thankyou"},
    },
    "es": {
        "greeting": {"hola"},
        "thanks": {"gracias"},
    },
    "id": {
        "greeting": {"halo"},
        "thanks": {"terima kasih", "makasih"},
    },
    "pt": {
        "greeting": {"ola", "oi"},
        "thanks": {"obrigado", "obrigada"},
    },
}

SIMPLE_CJK_SMALLTALK_KEYS = {
    "zh": {
        "greeting": {"你好", "您好", "你好啊", "嗨"},
        "thanks": {"谢谢", "谢谢你", "多谢"},
    },
    "ja": {
        "greeting": {"こんにちは", "やあ"},
        "thanks": {"ありがとう", "ありがとうございます"},
    },
    "ko": {
        "greeting": {"안녕", "안녕하세요"},
        "thanks": {"감사합니다", "고마워", "고맙습니다"},
    },
}

LANGUAGE_GROUPS = {
    "vi": {"vi", "vietnamese"},
    "en": {"en", "english"},
    "es": {"es", "spanish"},
    "id": {"id", "indonesian"},
    "pt": {"pt", "portuguese"},
    "zh": {"zh", "chinese", "zh-cn", "zh_tw", "mandarin", "cantonese"},
    "ja": {"ja", "japanese"},
    "ko": {"ko", "korean"},
}


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _ascii_fold(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _normalize_latin_key(text: str) -> str:
    lowered = _ascii_fold(text).casefold()
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return _normalize_whitespace(cleaned)


def _normalize_cjk_key(text: str) -> str:
    return _normalize_whitespace(re.sub(r"[.!?,，。！？…]+", " ", text or ""))


def _resolve_smalltalk_language(text: str, language_tag: str | None = None) -> str | None:
    normalized_language = (language_tag or "").casefold()
    for language_code, aliases in LANGUAGE_GROUPS.items():
        if normalized_language in aliases:
            return language_code

    latin_key = _normalize_latin_key(text)
    cjk_key = _normalize_cjk_key(text)

    for language_code, intents in SIMPLE_LATIN_SMALLTALK_KEYS.items():
        if latin_key in intents["greeting"] or latin_key in intents["thanks"]:
            return language_code

    for language_code, intents in SIMPLE_CJK_SMALLTALK_KEYS.items():
        if cjk_key in intents["greeting"] or cjk_key in intents["thanks"]:
            return language_code

    return None


def _get_simple_smalltalk_reply(text: str, language_tag: str | None = None) -> str | None:
    return None


def _count_script_groups(text: str) -> int:
    has_latin = bool(re.search(r"[A-Za-z]", text))
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", text))
    has_kana = bool(re.search(r"[\u3040-\u30ff]", text))
    has_hangul = bool(re.search(r"[\uac00-\ud7af]", text))
    return sum([has_latin, has_cjk, has_kana, has_hangul])


def _is_latin_like_text(text: str) -> bool:
    if not text:
        return False
    return bool(re.search(r"[A-Za-z\u00C0-\u024F]", text)) and not re.search(
        r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", text
    )


def _safe_float(value) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_llm_input_text(content: str, speaker_name: str | None = None) -> str:
    normalized_content = _normalize_whitespace(content)
    if not speaker_name:
        return normalized_content
    return json.dumps(
        {"speaker": speaker_name, "content": normalized_content}, ensure_ascii=False
    )


def _get_asr_gibberish_reason(
    text: str, language_tag: str = None, asr_meta: dict | None = None
) -> str | None:
    normalized_text = _normalize_whitespace(text)
    if not normalized_text:
        return "empty transcript"

    lowered = normalized_text.casefold()
    ascii_lowered = lowered.encode("ascii", "ignore").decode("ascii")
    compact_ascii = re.sub(r"[^a-z0-9]+", " ", ascii_lowered).strip()
    compact_key = compact_ascii.replace(" ", "")
    avg_logprob = _safe_float((asr_meta or {}).get("avg_logprob"))
    no_speech_prob = _safe_float((asr_meta or {}).get("no_speech_prob"))
    compression_ratio = _safe_float((asr_meta or {}).get("compression_ratio"))
    low_confidence = bool((asr_meta or {}).get("low_confidence"))
    is_latin_like = _is_latin_like_text(normalized_text)

    if _count_script_groups(normalized_text) >= 2:
        return "mixed writing systems"

    if re.search(r"(.)\1{5,}", lowered):
        return "repeated character sequence"

    if re.fullmatch(r"(?:[A-Za-z]+-){2,}[A-Za-z]+[.!?]?", normalized_text):
        return "repeated hyphenated token sequence"

    tokens = re.findall(
        r"[0-9A-Za-z\u00C0-\u024F\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+",
        normalized_text,
    )
    if not tokens:
        return "punctuation-only transcript"

    short_tokens = [token.casefold() for token in tokens if len(token) <= 3]
    if short_tokens:
        for token in set(short_tokens):
            if short_tokens.count(token) >= 4:
                return "repeated short token sequence"

    language_hint_tokens = [
        token
        for token in re.findall(r"[a-z]+", ascii_lowered)
        if token in ASR_LANGUAGE_HINT_WORDS
    ]
    if len(language_hint_tokens) >= 4 and len(set(language_hint_tokens)) <= 2:
        return "language hint leakage"

    if re.search(r"\b[s]{6,}call\b", ascii_lowered):
        return "repeated consonant hallucination"

    if compact_key in ASR_FILLER_WORDS:
        return "filler utterance"

    if low_confidence and len(tokens) <= 4 and is_latin_like:
        return "low-confidence short latin transcript"

    if no_speech_prob is not None and no_speech_prob >= 0.85 and len(tokens) <= 6:
        return f"high no_speech_prob={no_speech_prob:.2f}"

    if (
        avg_logprob is not None
        and avg_logprob <= -1.2
        and len(tokens) <= 4
        and is_latin_like
    ):
        return f"low avg_logprob={avg_logprob:.2f}"

    if compression_ratio is not None and compression_ratio >= 2.4:
        return f"high compression_ratio={compression_ratio:.2f}"

    if (
        language_tag
        and language_tag.casefold() in {"en", "english"}
        and compact_key in {"the", "yeah"}
        and low_confidence
    ):
        return "low-information english transcript"

    return None


async def _speak_direct_text(conn: "ConnectionHandler", text: str):
    conn.client_abort = False
    conn.sentence_id = str(uuid.uuid4().hex)
    conn.tts.store_tts_text(conn.sentence_id, text)
    conn.tts.tts_text_queue.put(
        TTSMessageDTO(
            sentence_id=conn.sentence_id,
            sentence_type=SentenceType.FIRST,
            content_type=ContentType.ACTION,
        )
    )
    conn.tts.tts_one_sentence(conn, ContentType.TEXT, content_detail=text)
    conn.tts.tts_text_queue.put(
        TTSMessageDTO(
            sentence_id=conn.sentence_id,
            sentence_type=SentenceType.LAST,
            content_type=ContentType.ACTION,
        )
    )
    conn.dialogue.put(Message(role="assistant", content=text))


async def handleAudioMessage(conn: "ConnectionHandler", audio):
    if conn.is_exiting:
        return

    have_voice = conn.vad.is_vad(conn, audio)

    if hasattr(conn, "just_woken_up") and conn.just_woken_up:
        have_voice = False
        if not hasattr(conn, "vad_resume_task") or conn.vad_resume_task.done():
            conn.vad_resume_task = asyncio.create_task(resume_vad_detection(conn))
        return

    await no_voice_close_connect(conn, have_voice)
    await conn.asr.receive_audio(conn, audio, have_voice)


async def resume_vad_detection(conn: "ConnectionHandler"):
    await asyncio.sleep(2)
    conn.just_woken_up = False


async def startToChat(conn: "ConnectionHandler", text, from_asr=True):
    speaker_name = None
    language_tag = None
    normalized_language = None
    screening_text = text
    downstream_text = text
    asr_meta = {}

    try:
        if text.strip().startswith("{") and text.strip().endswith("}"):
            data = json.loads(text)
            if isinstance(data, dict) and "content" in data:
                speaker_name = data.get("speaker")
                language_tag = data.get("language")
                normalized_language = normalize_language_code(
                    language_tag, default=None
                )
                screening_text = data["content"]
                downstream_text = _build_llm_input_text(screening_text, speaker_name)
                asr_meta = {
                    "avg_logprob": data.get("avg_logprob"),
                    "no_speech_prob": data.get("no_speech_prob"),
                    "compression_ratio": data.get("compression_ratio"),
                    "low_confidence": data.get("low_confidence"),
                }
                if speaker_name:
                    conn.logger.bind(tag=TAG).info(
                        f"解析到说话人信息: {speaker_name}"
                    )
    except (json.JSONDecodeError, TypeError, KeyError):
        pass

    conn.current_speaker = speaker_name if speaker_name else None
    if from_asr:
        conn.current_asr_language = language_tag if language_tag else None
        conn.current_turn_language = normalized_language

    if conn.need_bind:
        await check_bind_device(conn)
        return

    if conn.max_output_size > 0:
        if check_device_output_limit(
            conn.headers.get("device-id"), conn.max_output_size
        ):
            await max_out_size(conn)
            return

    if conn.client_is_speaking and conn.client_listen_mode != "manual":
        await handleAbortMessage(conn)

    if from_asr:
        gibberish_reason = _get_asr_gibberish_reason(
            screening_text, language_tag, asr_meta
        )
        if gibberish_reason:
            conn.logger.bind(tag=TAG).warning(
                f"Skipping suspicious ASR transcript before LLM: {gibberish_reason} | text={screening_text}"
            )
            await _speak_direct_text(
                conn, get_asr_clarify_response(normalized_language or language_tag)
            )
            return

    intent_handled = await handle_user_intent(conn, downstream_text)
    if intent_handled:
        return

    await send_stt_message(conn, downstream_text)
    conn.client_abort = False
    conn.executor.submit(conn.chat, downstream_text)


async def no_voice_close_connect(conn: "ConnectionHandler", have_voice):
    if have_voice:
        conn.last_activity_time = time.time() * 1000
        return

    if conn.last_activity_time > 0.0:
        no_voice_time = time.time() * 1000 - conn.last_activity_time
        close_connection_no_voice_time = int(
            conn.config.get("close_connection_no_voice_time", 120)
        )
        if (
            not conn.close_after_chat
            and no_voice_time > 1000 * close_connection_no_voice_time
        ):
            conn.close_after_chat = True
            conn.client_abort = False
            end_prompt = conn.config.get("end_prompt", {})
            if end_prompt and end_prompt.get("enable", True) is False:
                conn.logger.bind(tag=TAG).info("结束对话，无需发送结束提示语")
                await conn.close()
                return
            prompt = end_prompt.get("prompt")
            if not prompt:
                prompt = "请你以```时间过得真快```未来头，用富有感情、依依不舍的话来结束这场对话吧。！"
            await startToChat(conn, prompt, from_asr=False)


async def max_out_size(conn: "ConnectionHandler"):
    conn.client_abort = False
    text = "不好意思，我现在有点事情要忙，明天这个时候我们再聊，约好了哦！明天不见不散，拜拜！"
    await send_stt_message(conn, text)
    file_path = "config/assets/max_output_size.wav"
    opus_packets = await audio_to_data(file_path)
    conn.tts.tts_audio_queue.put((SentenceType.LAST, opus_packets, text))
    conn.close_after_chat = True


async def check_bind_device(conn: "ConnectionHandler"):
    if conn.bind_code:
        if len(conn.bind_code) != 6:
            conn.logger.bind(tag=TAG).error(f"无效的绑定码格式: {conn.bind_code}")
            text = "绑定码格式错误，请检查配置。"
            await send_stt_message(conn, text)
            return

        text = f"请登录控制面板，输入{conn.bind_code}，绑定设备。"
        await send_stt_message(conn, text)

        music_path = "config/assets/bind_code.wav"
        opus_packets = await audio_to_data(music_path)
        conn.tts.tts_audio_queue.put((SentenceType.FIRST, opus_packets, text))

        for i in range(6):
            try:
                digit = conn.bind_code[i]
                num_path = f"config/assets/bind_code/{digit}.wav"
                num_packets = await audio_to_data(num_path)
                conn.tts.tts_audio_queue.put((SentenceType.MIDDLE, num_packets, None))
            except Exception as e:
                conn.logger.bind(tag=TAG).error(f"播放数字音频失败: {e}")
                continue
        conn.tts.tts_audio_queue.put((SentenceType.LAST, [], None))
    else:
        conn.client_abort = False
        text = "没有找到该设备的版本信息，请正确配置 OTA地址，然后重新编译固件。"
        await send_stt_message(conn, text)
        music_path = "config/assets/bind_not_found.wav"
        opus_packets = await audio_to_data(music_path)
        conn.tts.tts_audio_queue.put((SentenceType.LAST, opus_packets, text))
