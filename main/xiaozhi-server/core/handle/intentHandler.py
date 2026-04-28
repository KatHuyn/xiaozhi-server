import asyncio
import json
import re
import unicodedata
import uuid
from typing import TYPE_CHECKING

from core.handle.helloHandle import checkWakeupWords
from core.handle.reportHandle import enqueue_tool_report
from core.handle.sendAudioHandle import send_stt_message
from core.providers.tts.dto.dto import ContentType, SentenceType, TTSMessageDTO
from core.utils.dialogue import Message
from core.utils.language_utils import (
    get_connection_language,
    get_tool_timeout_response,
    normalize_language_code,
)
from core.utils.util import remove_punctuation_and_length
from plugins_func.register import Action, ActionResponse

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__

LATIN_GENERIC_WEATHER_PHRASES = {
    "thoi tiet",
    "du bao thoi tiet",
    "weather",
    "forecast",
}
LATIN_GENERIC_WEATHER_STOPWORDS = {
    "thoi",
    "tiet",
    "la",
    "du",
    "bao",
    "hom",
    "nay",
    "nhu",
    "the",
    "nao",
    "ra",
    "sao",
    "cho",
    "toi",
    "minh",
    "xem",
    "giup",
    "voi",
    "nhe",
    "weather",
    "forecast",
    "today",
    "current",
    "now",
    "right",
    "what",
    "whats",
    "s",
    "is",
    "the",
    "like",
    "how",
    "tell",
    "me",
    "please",
    "in",
    "for",
    "at",
}
LATIN_LOCATION_PREFIXES = ("o ", "tai ", "in ", "for ", "at ")
LATIN_LOCATION_SUFFIXES = (
    "la nhu the nao",
    "nay la nhu the nao",
    "nhu the nao",
    "the nao",
    "ra sao",
    "hom nay",
    "bay gio",
    "ngay mai",
    "mai",
    "giup minh",
    "giup toi",
    "voi",
    "nhe",
    "today",
    "right now",
    "now",
    "please",
)
LATIN_WEATHER_LOCATION_PATTERNS = [
    re.compile(
        r"^(?:thoi tiet|du bao thoi tiet)(?:\s+(?:o|tai))?\s+(?P<location>.+?)$"
    ),
    re.compile(
        r"^(?:xem|kiem tra|cho toi xem|cho minh xem)\s+(?:thoi tiet|du bao thoi tiet)(?:\s+(?:o|tai))?\s+(?P<location>.+?)$"
    ),
    re.compile(
        r"^(?:what(?:s| is)?\s+the\s+weather(?:\s+like)?|weather|forecast)(?:\s+(?:in|for|at))\s+(?P<location>.+?)$"
    ),
    re.compile(r"^(?:weather|forecast)\s+(?P<location>.+?)$"),
    re.compile(r"^(?P<location>.+?)\s+(?:thoi tiet|du bao thoi tiet)$"),
    re.compile(r"^(?P<location>.+?)\s+(?:weather|forecast)$"),
]
CJK_GENERIC_WEATHER_QUERIES = {
    "天气怎么样",
    "今天天气怎么样",
    "天气如何",
    "今天天气如何",
    "今天天氣怎麼樣",
    "天氣如何",
    "天気どう",
    "今日の天気",
    "날씨어때",
    "오늘날씨어때",
}
CJK_TIME_WORDS = {"今天", "今日", "現在", "现在", "오늘"}
CJK_WEATHER_LOCATION_PATTERNS = [
    re.compile(r"^(?P<location>.+?)天气怎么样$"),
    re.compile(r"^(?P<location>.+?)天气如何$"),
    re.compile(r"^(?P<location>.+?)天氣怎麼樣$"),
    re.compile(r"^(?P<location>.+?)天氣如何$"),
    re.compile(r"^(?P<location>.+?)天気どう$"),
    re.compile(r"^(?P<location>.+?)の天気$"),
    re.compile(r"^(?P<location>.+?)날씨어때$"),
    re.compile(r"^(?P<location>.+?)天气$"),
    re.compile(r"^(?P<location>.+?)天氣$"),
]


def _ascii_fold(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _normalize_latin_query(text: str) -> str:
    lowered = _ascii_fold(text).casefold()
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_cjk_query(text: str) -> str:
    cleaned = re.sub(r"[\s.!?,，。！？…]+", "", text or "")
    return cleaned.strip()


def _clean_latin_location(candidate: str) -> str | None:
    cleaned = _normalize_latin_query(candidate)
    if not cleaned:
        return None

    changed = True
    while changed and cleaned:
        changed = False
        for prefix in LATIN_LOCATION_PREFIXES:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()
                changed = True
        for suffix in LATIN_LOCATION_SUFFIXES:
            if cleaned.endswith(f" {suffix}"):
                cleaned = cleaned[: -len(suffix) - 1].strip()
                changed = True
            elif cleaned == suffix:
                cleaned = ""
                changed = True

    if not cleaned:
        return None

    tokens = [token for token in cleaned.split() if token]
    if not tokens or all(token in LATIN_GENERIC_WEATHER_STOPWORDS for token in tokens):
        return None

    return cleaned.title()


def _clean_cjk_location(candidate: str) -> str | None:
    cleaned = _normalize_cjk_query(candidate)
    cleaned = re.sub(r"^(?:在|於|于)", "", cleaned)
    cleaned = re.sub(r"(?:的|の)$", "", cleaned)
    cleaned = cleaned.strip()
    if not cleaned or cleaned in CJK_TIME_WORDS:
        return None
    return cleaned


def _extract_latin_weather_location(text: str) -> str | None:
    normalized = _normalize_latin_query(text)
    if not normalized:
        return None

    for pattern in LATIN_WEATHER_LOCATION_PATTERNS:
        match = pattern.match(normalized)
        if not match:
            continue
        location = _clean_latin_location(match.group("location"))
        if location:
            return location
    return None


def _extract_cjk_weather_location(text: str) -> str | None:
    normalized = _normalize_cjk_query(text)
    if not normalized or normalized in CJK_GENERIC_WEATHER_QUERIES:
        return None

    for pattern in CJK_WEATHER_LOCATION_PATTERNS:
        match = pattern.match(normalized)
        if not match:
            continue
        location = _clean_cjk_location(match.group("location"))
        if location:
            return location
    return None


def _is_generic_weather_query(text: str) -> bool:
    latin_query = _normalize_latin_query(text)
    if latin_query and any(
        phrase in latin_query for phrase in LATIN_GENERIC_WEATHER_PHRASES
    ):
        remaining_tokens = [
            token
            for token in latin_query.split()
            if token not in LATIN_GENERIC_WEATHER_STOPWORDS
        ]
        if not remaining_tokens:
            return True

    return _normalize_cjk_query(text) in CJK_GENERIC_WEATHER_QUERIES


def _extract_weather_query(text: str) -> dict | None:
    if _is_generic_weather_query(text):
        return {}

    location = _extract_latin_weather_location(text)
    if location:
        return {"location": location}

    location = _extract_cjk_weather_location(text)
    if location:
        return {"location": location}

    return None


async def _route_direct_function_call(
    conn: "ConnectionHandler", original_text: str, function_name: str, arguments=None
) -> bool:
    conn.sentence_id = str(uuid.uuid4().hex)
    intent_data = json.dumps(
        {
            "function_call": {
                "name": function_name,
                "arguments": arguments or {},
            }
        },
        ensure_ascii=False,
    )
    conn.logger.bind(tag=TAG).info(
        f"Direct intent routing to tool: {function_name} | text={original_text} | arguments={arguments or {}}"
    )
    return await process_intent_result(conn, intent_data, original_text)


async def handle_user_intent(conn: "ConnectionHandler", text):
    try:
        if text.strip().startswith("{") and text.strip().endswith("}"):
            parsed_data = json.loads(text)
            if isinstance(parsed_data, dict) and "content" in parsed_data:
                text = parsed_data["content"]
                conn.current_speaker = parsed_data.get("speaker")
                conn.current_asr_language = parsed_data.get("language")
                conn.current_turn_language = normalize_language_code(
                    parsed_data.get("language"), default=None
                )
    except (json.JSONDecodeError, TypeError):
        pass

    _, filtered_text = remove_punctuation_and_length(text)
    if await check_direct_exit(conn, filtered_text):
        return True

    if conn.is_exiting:
        return True

    if await checkWakeupWords(conn, filtered_text):
        return True

    if conn.func_handler and conn.func_handler.has_tool("get_weather"):
        weather_query = _extract_weather_query(text)
        if weather_query is not None:
            return await _route_direct_function_call(
                conn, text, "get_weather", weather_query
            )

    if conn.intent_type == "function_call":
        return False

    intent_result = await analyze_intent_with_llm(conn, text)
    if not intent_result:
        return False

    conn.sentence_id = str(uuid.uuid4().hex)
    return await process_intent_result(conn, intent_result, text)


async def check_direct_exit(conn: "ConnectionHandler", text):
    _, text = remove_punctuation_and_length(text)
    cmd_exit = conn.cmd_exit
    for cmd in cmd_exit:
        if text == cmd:
            conn.logger.bind(tag=TAG).info(f"识别到明确的退出命令: {text}")
            await send_stt_message(conn, text)
            conn.is_exiting = True
            await conn.close()
            return True
    return False


async def analyze_intent_with_llm(conn: "ConnectionHandler", text):
    if not hasattr(conn, "intent") or not conn.intent:
        conn.logger.bind(tag=TAG).warning("意图识别服务未初始化")
        return None

    dialogue = conn.dialogue
    try:
        intent_result = await conn.intent.detect_intent(conn, dialogue.dialogue, text)
        return intent_result
    except Exception as e:
        conn.logger.bind(tag=TAG).error(f"意图识别失败: {str(e)}")

    return None


async def process_intent_result(
    conn: "ConnectionHandler", intent_result, original_text
):
    try:
        intent_data = json.loads(intent_result)

        if "function_call" in intent_data:
            conn.logger.bind(tag=TAG).debug(
                f"检测到function_call格式的意图结果: {intent_data['function_call']['name']}"
            )
            function_name = intent_data["function_call"]["name"]
            if function_name == "continue_chat":
                return False

            if function_name == "result_for_context":
                await send_stt_message(conn, original_text)
                conn.client_abort = False

                def process_context_result():
                    conn.dialogue.put(Message(role="user", content=original_text))

                    from core.utils.current_time import get_current_time_info

                    current_time, today_date, today_weekday, lunar_date = (
                        get_current_time_info()
                    )

                    context_prompt = f"""当前时间：{current_time}
                                        今天日期：{today_date} ({today_weekday})
                                        今天农历：{lunar_date}

                                        请根据以上信息回答用户的问题：{original_text}"""

                    response = conn.intent.replyResult(
                        context_prompt,
                        original_text,
                        get_connection_language(conn, default=None),
                    )
                    speak_txt(conn, response)

                conn.executor.submit(process_context_result)
                return True

            function_args = {}
            if "arguments" in intent_data["function_call"]:
                function_args = intent_data["function_call"]["arguments"]
                if function_args is None:
                    function_args = {}

            if isinstance(function_args, dict):
                function_args = json.dumps(function_args)

            function_call_data = {
                "name": function_name,
                "id": str(uuid.uuid4().hex),
                "arguments": function_args,
            }

            await send_stt_message(conn, original_text)
            conn.client_abort = False

            tool_input = {}
            if function_args:
                if isinstance(function_args, str):
                    tool_input = json.loads(function_args) if function_args else {}
                elif isinstance(function_args, dict):
                    tool_input = function_args

            enqueue_tool_report(conn, function_name, tool_input)

            def process_function_call():
                conn.dialogue.put(Message(role="user", content=original_text))

                tool_call_timeout = int(conn.config.get("tool_call_timeout", 30))
                try:
                    result = asyncio.run_coroutine_threadsafe(
                        conn.func_handler.handle_llm_function_call(
                            conn, function_call_data
                        ),
                        conn.loop,
                    ).result(timeout=tool_call_timeout)
                except Exception as e:
                    conn.logger.bind(tag=TAG).error(f"工具调用失败: {e}")
                    timeout_message = get_tool_timeout_response(
                        get_connection_language(conn, default=None)
                    )
                    result = ActionResponse(
                        action=Action.ERROR,
                        result=timeout_message,
                        response=timeout_message,
                    )

                if result:
                    enqueue_tool_report(
                        conn,
                        function_name,
                        tool_input,
                        str(result.result) if result.result else None,
                        report_tool_call=False,
                    )

                    if result.action == Action.RESPONSE:
                        text = result.response
                        if text is not None:
                            speak_txt(conn, text)
                    elif result.action == Action.REQLLM:
                        text = result.result
                        conn.dialogue.put(Message(role="tool", content=text))
                        llm_result = conn.intent.replyResult(
                            text,
                            original_text,
                            get_connection_language(conn, default=None),
                        )
                        if llm_result is None:
                            llm_result = text
                        speak_txt(conn, llm_result)
                    elif result.action in {Action.NOTFOUND, Action.ERROR}:
                        text = result.response if result.response else result.result
                        if text is not None:
                            speak_txt(conn, text)
                    elif function_name != "play_music":
                        text = result.response
                        if text is None:
                            text = result.result
                        if text is not None:
                            speak_txt(conn, text)

            conn.executor.submit(process_function_call)
            return True
        return False
    except json.JSONDecodeError as e:
        conn.logger.bind(tag=TAG).error(f"处理意图结果时出错: {e}")
        return False


def speak_txt(conn: "ConnectionHandler", text):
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
