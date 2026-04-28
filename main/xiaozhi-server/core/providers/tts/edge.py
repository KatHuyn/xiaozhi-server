import os
import re
import unicodedata
import uuid

import edge_tts

from datetime import datetime
from config.logger import setup_logging
from core.providers.tts.base import TTSProviderBase

logger = setup_logging()
TAG = __name__

VIETNAMESE_HINT_PATTERN = re.compile(
    r"\b("
    r"xin|chao|loi|minh|nhe|giup|cam\s*on|khong|duoc|toi|ban|vui\s*long"
    r")\b",
    re.IGNORECASE,
)


def _ascii_fold(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


class TTSProvider(TTSProviderBase):
    def __init__(self, config, delete_audio_file):
        super().__init__(config, delete_audio_file)
        if config.get("private_voice"):
            self.default_voice = config.get("private_voice")
        else:
            self.default_voice = config.get("voice")
        self.audio_file_type = config.get("format", "mp3")

    def _contains_vietnamese(self, text: str) -> bool:
        lowered = (text or "").lower()
        if re.search(r"[\u0103\u00e2\u00ea\u00f4\u01a1\u01b0\u0111]", lowered):
            return True
        return bool(VIETNAMESE_HINT_PATTERN.search(_ascii_fold(lowered)))

    def _detect_language_voice(self, text: str) -> str:
        if re.search(r"[\u4e00-\u9fff]", text):
            return "zh-CN-XiaoxiaoNeural"
        if re.search(r"[\u3040-\u30ff\uff66-\uff9f]", text):
            return "ja-JP-NanamiNeural"
        if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", text):
            return "ko-KR-SunHiNeural"
        if self._contains_vietnamese(text):
            return "vi-VN-HoaiMyNeural"
        return self.default_voice

    def _voice_candidates(self, selected_voice: str) -> list[str]:
        voices_to_try = [selected_voice]

        if selected_voice == "vi-VN-HoaiMyNeural":
            voices_to_try.append("vi-VN-NamMinhNeural")

        if self.default_voice not in voices_to_try:
            voices_to_try.append(self.default_voice)
        if "zh-CN-XiaoxiaoNeural" not in voices_to_try:
            voices_to_try.append("zh-CN-XiaoxiaoNeural")

        return voices_to_try

    def generate_filename(self, extension=".mp3"):
        return os.path.join(
            self.output_file,
            f"tts-{datetime.now().date()}@{uuid.uuid4().hex}{extension}",
        )

    async def text_to_speak(self, text, output_file):
        clean_text = text.strip().replace("\n", " ")
        if not clean_text:
            return b"" if not output_file else None

        selected_voice = self._detect_language_voice(clean_text)
        voices_to_try = self._voice_candidates(selected_voice)

        last_error = None
        for voice in voices_to_try:
            try:
                logger.bind(tag=TAG).info(
                    f"TTS Voice: {voice} | Text: {clean_text[:50]}..."
                )
                communicate = edge_tts.Communicate(clean_text, voice=voice)

                if output_file:
                    os.makedirs(os.path.dirname(output_file), exist_ok=True)
                    await communicate.save(output_file)
                else:
                    audio_bytes = b""
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            audio_bytes += chunk["data"]
                    return audio_bytes
                return
            except Exception as e:
                last_error = e
                logger.bind(tag=TAG).warning(
                    f"TTS voice {voice} failed: {e}, trying next..."
                )
                continue

        error_msg = f"Edge TTS request failed (all voices): {last_error}"
        logger.bind(tag=TAG).error(error_msg)
        raise Exception(error_msg)
