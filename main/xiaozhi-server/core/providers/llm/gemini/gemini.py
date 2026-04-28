import json
import os
import uuid
from types import SimpleNamespace
from typing import Any, Dict, List

import requests
from google import generativeai as genai
from google.generativeai import GenerationConfig, types
from google.generativeai.types import GenerateContentResponse
from requests import RequestException

from config.logger import setup_logging
from core.providers.llm.base import LLMProviderBase
from core.utils.util import check_model_key

log = setup_logging()
TAG = __name__
DEFAULT_MODEL_NAME = "gemini-2.5-flash"
DEFAULT_FALLBACK_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.8
DEFAULT_TOP_K = 20
DEFAULT_MAX_OUTPUT_TOKENS = 1024


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def test_proxy(proxy_url: str, test_url: str) -> bool:
    try:
        resp = requests.get(test_url, proxies={"http": proxy_url, "https": proxy_url})
        return 200 <= resp.status_code < 400
    except RequestException:
        return False


def setup_proxy_env(http_proxy: str | None, https_proxy: str | None):
    """
    Test HTTP and HTTPS proxies independently and export the working ones.
    """
    test_http_url = "http://www.google.com"
    test_https_url = "https://www.google.com"

    ok_http = ok_https = False

    if http_proxy:
        ok_http = test_proxy(http_proxy, test_http_url)
        if ok_http:
            os.environ["HTTP_PROXY"] = http_proxy
            log.bind(tag=TAG).info(f"配置提供的Gemini HTTP代理连通成功: {http_proxy}")
        else:
            log.bind(tag=TAG).warning(f"配置提供的Gemini HTTP代理不可用: {http_proxy}")

    if https_proxy:
        ok_https = test_proxy(https_proxy, test_https_url)
        if ok_https:
            os.environ["HTTPS_PROXY"] = https_proxy
            log.bind(tag=TAG).info(f"配置提供的Gemini HTTPS代理连通成功: {https_proxy}")
        else:
            log.bind(tag=TAG).warning(f"配置提供的Gemini HTTPS代理不可用: {https_proxy}")

    if ok_http and not ok_https and test_proxy(http_proxy, test_https_url):
        os.environ["HTTPS_PROXY"] = http_proxy
        ok_https = True
        log.bind(tag=TAG).info(f"复用HTTP代理作为HTTPS代理: {http_proxy}")

    if not ok_http and not ok_https:
        log.bind(tag=TAG).error(
            "Gemini 代理设置失败: HTTP 和 HTTPS 代理都不可用，请检查配置"
        )
        raise RuntimeError("HTTP 和 HTTPS 代理都不可用，请检查配置")


class LLMProvider(LLMProviderBase):
    def __init__(self, cfg: Dict[str, Any]):
        self.model_names = self._normalize_model_names(
            cfg.get("model_name", DEFAULT_MODEL_NAME)
        )
        if not self.model_names:
            self.model_names = [DEFAULT_MODEL_NAME]
        self.model_name = self.model_names[0]
        self.api_key = cfg["api_key"]
        http_proxy = cfg.get("http_proxy")
        https_proxy = cfg.get("https_proxy")

        model_key_msg = check_model_key("LLM", self.api_key)
        if model_key_msg:
            log.bind(tag=TAG).error(model_key_msg)

        if http_proxy or https_proxy:
            log.bind(tag=TAG).info(
                "检测到Gemini代理配置，开始测试代理连通性和设置代理环境..."
            )
            setup_proxy_env(http_proxy, https_proxy)
            log.bind(tag=TAG).info(
                f"Gemini 代理设置成功 - HTTP: {http_proxy}, HTTPS: {https_proxy}"
            )

        genai.configure(api_key=self.api_key)

        self.timeout = cfg.get("timeout", 120)
        self.model = genai.GenerativeModel(self.model_name)
        self.gen_cfg = GenerationConfig(
            temperature=_safe_float(
                cfg.get("temperature"), DEFAULT_TEMPERATURE
            ),
            top_p=_safe_float(cfg.get("top_p"), DEFAULT_TOP_P),
            top_k=_safe_int(cfg.get("top_k"), DEFAULT_TOP_K),
            max_output_tokens=_safe_int(
                cfg.get("max_output_tokens"), DEFAULT_MAX_OUTPUT_TOKENS
            ),
        )

    @staticmethod
    def _normalize_model_names(model_config: Any) -> List[str]:
        if isinstance(model_config, (list, tuple)):
            return [str(model).strip() for model in model_config if str(model).strip()]
        if model_config is None:
            return []
        return [model.strip() for model in str(model_config).split(",") if model.strip()]

    def _get_active_models(self) -> List[str]:
        active_models: List[str] = []
        for model_name in self.model_names + DEFAULT_FALLBACK_MODELS:
            if model_name not in active_models:
                active_models.append(model_name)
        return active_models

    @staticmethod
    def _build_tools(funcs: List[Dict[str, Any]] | None):
        if not funcs:
            return None
        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=f["function"]["name"],
                        description=f["function"]["description"],
                        parameters=f["function"]["parameters"],
                    )
                    for f in funcs
                ]
            )
        ]

    def _generate(self, dialogue, tools):
        role_map = {"assistant": "model", "user": "user"}
        contents: list = []
        for message in dialogue:
            role = message["role"]

            if role == "assistant" and "tool_calls" in message:
                tool_call = message["tool_calls"][0]
                contents.append(
                    {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "name": tool_call["function"]["name"],
                                    "args": json.loads(tool_call["function"]["arguments"]),
                                }
                            }
                        ],
                    }
                )
                continue

            if role == "tool":
                contents.append(
                    {
                        "role": "model",
                        "parts": [{"text": str(message.get("content", ""))}],
                    }
                )
                continue

            contents.append(
                {
                    "role": role_map.get(role, "user"),
                    "parts": [{"text": str(message.get("content", ""))}],
                }
            )

        last_err = None
        for model_name in self._get_active_models():
            try:
                log.bind(tag=TAG).info(f"正在尝试使用模型: {model_name}")
                model = genai.GenerativeModel(model_name)
                stream = model.generate_content(
                    contents=contents,
                    generation_config=self.gen_cfg,
                    tools=tools,
                    stream=True,
                    request_options={"timeout": self.timeout},
                )

                iterator = iter(stream)
                try:
                    first_chunk = next(iterator)
                    yield from self._process_chunk(first_chunk, tools)
                except StopIteration:
                    return

                for chunk in iterator:
                    yield from self._process_chunk(chunk, tools)

                self.model_name = model_name
                self.model = model
                self.model_names = [model_name] + [
                    existing for existing in self.model_names if existing != model_name
                ]
                return
            except Exception as exc:
                last_err = exc
                if "429" in str(exc) or "404" in str(exc):
                    log.bind(tag=TAG).warning(
                        f"模型 {model_name} 暂时不可用: {str(exc)}"
                    )
                    continue
                raise

        if last_err:
            raise last_err

    def response(self, session_id, dialogue, **kwargs):
        yield from self._generate(dialogue, None)

    def response_with_functions(self, session_id, dialogue, functions=None):
        yield from self._generate(dialogue, self._build_tools(functions))

    def _process_chunk(self, chunk, tools):
        try:
            if not chunk or not chunk.candidates:
                return
            candidate = chunk.candidates[0]
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if getattr(part, "function_call", None):
                        function_call = part.function_call
                        yield None, [
                            SimpleNamespace(
                                id=uuid.uuid4().hex,
                                type="function",
                                function=SimpleNamespace(
                                    name=function_call.name,
                                    arguments=json.dumps(
                                        dict(function_call.args), ensure_ascii=False
                                    ),
                                ),
                            )
                        ]
                    if getattr(part, "text", None):
                        yield part.text if tools is None else (part.text, None)
        except Exception as exc:
            log.bind(tag=TAG).error(f"处理 Chunk 失败: {exc}")

    @staticmethod
    def _safe_finish_stream(stream: GenerateContentResponse):
        if hasattr(stream, "resolve"):
            stream.resolve()
        elif hasattr(stream, "close"):
            stream.close()
        else:
            for _ in stream:
                pass
