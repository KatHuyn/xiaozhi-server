from typing import TYPE_CHECKING

import requests
from bs4 import BeautifulSoup

from config.logger import setup_logging
from core.utils.language_utils import (
    DEFAULT_LANGUAGE_CODE,
    get_language_family,
    normalize_language_code,
)
from core.utils.util import get_ip_info
from plugins_func.register import Action, ActionResponse, ToolType, register_function

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__
logger = setup_logging()

GET_WEATHER_FUNCTION_DESC = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": (
            "获取天气信息。用户可以提供城市或省份；如果未提供位置，则默认使用用户当前位置。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "地点名称，例如杭州。可选参数。",
                },
                "lang": {
                    "type": "string",
                    "description": "返回语言代码，例如 zh_CN、en_US、vi_VN。",
                },
            },
            "required": ["lang"],
        },
    },
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/92.0.4515.107 Safari/537.36"
    )
}

# 天气代码: https://dev.qweather.com/docs/resource/icons/#weather-icons
WEATHER_CODE_MAP = {
    "100": "晴",
    "101": "多云",
    "102": "少云",
    "103": "晴间多云",
    "104": "阴",
    "150": "晴",
    "151": "多云",
    "152": "少云",
    "153": "晴间多云",
    "300": "阵雨",
    "301": "强阵雨",
    "302": "雷阵雨",
    "303": "强雷阵雨",
    "304": "雷阵雨伴有冰雹",
    "305": "小雨",
    "306": "中雨",
    "307": "大雨",
    "308": "极端降雨",
    "309": "毛毛雨/细雨",
    "310": "暴雨",
    "311": "大暴雨",
    "312": "特大暴雨",
    "313": "冻雨",
    "314": "小到中雨",
    "315": "中到大雨",
    "316": "大到暴雨",
    "317": "暴雨到大暴雨",
    "318": "大暴雨到特大暴雨",
    "350": "阵雨",
    "351": "强阵雨",
    "399": "雨",
    "400": "小雪",
    "401": "中雪",
    "402": "大雪",
    "403": "暴雪",
    "404": "雨夹雪",
    "405": "雨雪天气",
    "406": "阵雨夹雪",
    "407": "阵雪",
    "408": "小到中雪",
    "409": "中到大雪",
    "410": "大到暴雪",
    "456": "阵雨夹雪",
    "457": "阵雪",
    "499": "雪",
    "500": "薄雾",
    "501": "雾",
    "502": "霾",
    "503": "扬沙",
    "504": "浮尘",
    "507": "沙尘暴",
    "508": "强沙尘暴",
    "509": "浓雾",
    "510": "强浓雾",
    "511": "中度霾",
    "512": "重度霾",
    "513": "严重霾",
    "514": "大雾",
    "515": "特强浓雾",
    "900": "热",
    "901": "冷",
    "999": "未知",
}

WEATHER_TEXT_TRANSLATIONS = {
    "晴": {"vi": "trời nắng", "en": "sunny"},
    "多云": {"vi": "nhiều mây", "en": "cloudy"},
    "少云": {"vi": "ít mây", "en": "partly cloudy"},
    "晴间多云": {"vi": "nắng có mây", "en": "mostly sunny"},
    "阴": {"vi": "âm u", "en": "overcast"},
    "阵雨": {"vi": "mưa rào", "en": "showers"},
    "强阵雨": {"vi": "mưa rào mạnh", "en": "heavy showers"},
    "雷阵雨": {"vi": "mưa giông", "en": "thunderstorms"},
    "小雨": {"vi": "mưa nhỏ", "en": "light rain"},
    "中雨": {"vi": "mưa vừa", "en": "moderate rain"},
    "大雨": {"vi": "mưa to", "en": "heavy rain"},
    "暴雨": {"vi": "mưa rất to", "en": "rainstorm"},
    "小雪": {"vi": "tuyết nhẹ", "en": "light snow"},
    "中雪": {"vi": "tuyết vừa", "en": "moderate snow"},
    "大雪": {"vi": "tuyết dày", "en": "heavy snow"},
    "雨夹雪": {"vi": "mưa tuyết", "en": "sleet"},
    "雾": {"vi": "có sương mù", "en": "foggy"},
    "霾": {"vi": "có mù khói", "en": "hazy"},
    "扬沙": {"vi": "có cát bay", "en": "blowing sand"},
    "浮尘": {"vi": "bụi lơ lửng", "en": "dusty"},
    "热": {"vi": "trời nóng", "en": "hot"},
    "冷": {"vi": "trời lạnh", "en": "cold"},
}

CURRENT_METRIC_LABELS = {
    "温度": {"vi": "Nhiệt độ", "en": "Temperature", "zh": "温度"},
    "体感温度": {"vi": "Cảm giác như", "en": "Feels like", "zh": "体感温度"},
    "相对湿度": {"vi": "Độ ẩm", "en": "Humidity", "zh": "相对湿度"},
    "湿度": {"vi": "Độ ẩm", "en": "Humidity", "zh": "湿度"},
    "风向": {"vi": "Gió", "en": "Wind", "zh": "风向"},
    "风力等级": {"vi": "Cấp gió", "en": "Wind force", "zh": "风力等级"},
    "风力": {"vi": "Cấp gió", "en": "Wind force", "zh": "风力"},
}


def _lang_family(lang: str | None) -> str:
    return get_language_family(lang, default="zh")


def _resolve_weather_lang(requested_lang: str | None) -> str:
    return normalize_language_code(requested_lang, default=DEFAULT_LANGUAGE_CODE)


def _classify_weather_error(detail: str | None) -> str:
    lowered = (detail or "").casefold()
    if any(token in lowered for token in ("auth", "token", "key", "host")):
        return "auth"
    if any(token in lowered for token in ("timeout", "tempor", "connect", "network")):
        return "network"
    return "service"


def _build_weather_error_response(
    lang: str, reason: str, location: str | None = None
) -> str:
    family = _lang_family(lang)
    place_hint = location or "that location"

    if family == "vi":
        if reason == "auth":
            return "Mình chưa lấy được dữ liệu thời tiết vì cấu hình API thời tiết đang lỗi. Bạn kiểm tra lại api_key và api_host nhé."
        if reason == "network":
            return "Mình chưa kết nối được dịch vụ thời tiết lúc này. Bạn thử lại sau nhé."
        if reason == "not_found":
            return f"Mình chưa tìm thấy địa điểm thời tiết phù hợp cho {place_hint}. Bạn thử nói rõ tên thành phố hoặc tỉnh giúp mình nhé."
        return "Mình chưa lấy được thông tin thời tiết lúc này. Bạn thử lại sau nhé."

    if family == "en":
        if reason == "auth":
            return "I could not fetch the weather because the weather API is misconfigured. Please check the api_key and api_host."
        if reason == "network":
            return "I could not reach the weather service right now. Please try again later."
        if reason == "not_found":
            return f"I could not find a weather location for {place_hint}. Please try a clearer city or province name."
        return "I could not get the weather right now. Please try again later."

    if reason == "auth":
        return "暂时无法获取天气信息，天气服务的 api_key 或 api_host 配置有误，请检查后再试。"
    if reason == "network":
        return "暂时无法连接天气服务，请稍后再试。"
    if reason == "not_found":
        return f"没有找到与 {place_hint} 相关的天气地点，请尝试更明确的城市或省份名称。"
    return "暂时无法获取天气信息，请稍后再试。"


def _translate_weather_text(text: str, lang: str) -> str:
    family = _lang_family(lang)
    if family == "zh":
        return text

    translated = WEATHER_TEXT_TRANSLATIONS.get(text, {})
    return translated.get(family, text)


def _pick_current_metrics(current_basic: dict) -> list[tuple[str, str]]:
    ordered_keys = ["温度", "体感温度", "相对湿度", "湿度", "风向", "风力等级", "风力"]
    selected = []
    for key in ordered_keys:
        value = current_basic.get(key)
        if value and value != "0":
            selected.append((key, value))
        if len(selected) >= 3:
            break
    return selected


def _build_weather_success_response(
    lang: str,
    city_name: str,
    current_abstract: str,
    current_basic: dict,
    temps_list: list[tuple[str, str, str | None, str | None]],
) -> str:
    family = _lang_family(lang)
    weather_text = _translate_weather_text(current_abstract, lang)
    metrics = _pick_current_metrics(current_basic)
    today_forecast = temps_list[0] if temps_list else None

    if family == "vi":
        parts = [f"Thời tiết ở {city_name} hiện tại {weather_text}."]
        for key, value in metrics:
            label = CURRENT_METRIC_LABELS.get(key, {}).get("vi", key)
            parts.append(f"{label} {value}.")
        if today_forecast:
            date, weather, high, low = today_forecast
            forecast_weather = _translate_weather_text(weather, lang)
            if low and high:
                parts.append(
                    f"Dự báo {date}: {forecast_weather}, nhiệt độ từ {low} đến {high}."
                )
            else:
                parts.append(f"Dự báo {date}: {forecast_weather}.")
        return " ".join(parts)

    if family == "en":
        parts = [f"The weather in {city_name} is currently {weather_text}."]
        for key, value in metrics:
            label = CURRENT_METRIC_LABELS.get(key, {}).get("en", key)
            parts.append(f"{label}: {value}.")
        if today_forecast:
            date, weather, high, low = today_forecast
            forecast_weather = _translate_weather_text(weather, lang)
            if low and high:
                parts.append(
                    f"For {date}, expect {forecast_weather} with temperatures from {low} to {high}."
                )
            else:
                parts.append(f"For {date}, expect {forecast_weather}.")
        return " ".join(parts)

    parts = [f"{city_name}当前天气{current_abstract}。"]
    for key, value in metrics:
        label = CURRENT_METRIC_LABELS.get(key, {}).get("zh", key)
        parts.append(f"{label}{value}。")
    if today_forecast:
        date, weather, high, low = today_forecast
        if low and high:
            parts.append(f"{date}预报{weather}，气温{low}到{high}。")
        else:
            parts.append(f"{date}预报{weather}。")
    return "".join(parts)


def fetch_city_info(location, api_key, api_host):
    url = (
        f"https://{api_host}/geo/v2/city/lookup"
        f"?key={api_key}&location={location}&lang=zh"
    )
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        status_code = getattr(exc.response, "status_code", None)
        logger.bind(tag=TAG).error(f"获取天气失败，原因：{exc}")
        if status_code in {401, 403}:
            return None, "auth", str(exc)
        return None, "network", str(exc)
    except requests.RequestException as exc:
        logger.bind(tag=TAG).error(f"获取天气失败，原因：{exc}")
        return None, "network", str(exc)
    except ValueError as exc:
        logger.bind(tag=TAG).error(f"获取天气失败，原因：{exc}")
        return None, "service", str(exc)

    error = payload.get("error")
    detail = None
    if isinstance(error, dict):
        detail = error.get("detail") or error.get("message")
    elif error:
        detail = str(error)

    code = str(payload.get("code") or "")
    if detail or (code and code != "200"):
        detail = detail or payload.get("message") or code
        logger.bind(tag=TAG).error(f"获取天气失败，原因：{detail}")
        return None, _classify_weather_error(detail), detail

    locations = payload.get("location") or []
    if not locations:
        return None, "not_found", None

    return locations[0], None, None


def fetch_weather_page(url):
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
    except requests.RequestException as exc:
        logger.bind(tag=TAG).error(f"获取天气页面失败，原因：{exc}")
        return None
    return BeautifulSoup(response.text, "html.parser") if response.ok else None


def parse_weather_info(soup):
    city_name = soup.select_one("h1.c-submenu__location").get_text(strip=True)

    current_abstract = soup.select_one(".c-city-weather-current .current-abstract")
    current_abstract = current_abstract.get_text(strip=True) if current_abstract else "未知"

    current_basic = {}
    for item in soup.select(
        ".c-city-weather-current .current-basic .current-basic___item"
    ):
        parts = item.get_text(strip=True, separator=" ").split(" ")
        if len(parts) == 2:
            key, value = parts[1], parts[0]
            current_basic[key] = value

    temps_list = []
    for row in soup.select(".city-forecast-tabs__row")[:7]:
        date = row.select_one(".date-bg .date").get_text(strip=True)
        weather_code = (
            row.select_one(".date-bg .icon")["src"].split("/")[-1].split(".")[0]
        )
        weather = WEATHER_CODE_MAP.get(weather_code, "未知")
        temps = [span.get_text(strip=True) for span in row.select(".tmp-cont .temp")]
        high_temp, low_temp = (temps[0], temps[-1]) if len(temps) >= 2 else (None, None)
        temps_list.append((date, weather, high_temp, low_temp))

    return city_name, current_abstract, current_basic, temps_list


@register_function("get_weather", GET_WEATHER_FUNCTION_DESC, ToolType.SYSTEM_CTL)
def get_weather(conn: "ConnectionHandler", location: str = None, lang: str = "zh_CN"):
    from core.utils.cache.manager import CacheType, cache_manager

    effective_lang = _resolve_weather_lang(lang)
    weather_config = conn.config.get("plugins", {}).get("get_weather", {})
    api_host = weather_config.get("api_host", "mj7p3y7naa.re.qweatherapi.com")
    api_key = weather_config.get("api_key", "a861d0d5e7bf4ee1a83d9a9e4f96d4da")
    default_location = weather_config.get("default_location", "广州")
    client_ip = conn.client_ip

    if not location:
        if client_ip:
            cached_ip_info = cache_manager.get(CacheType.IP_INFO, client_ip)
            if cached_ip_info:
                location = cached_ip_info.get("city")
            else:
                ip_info = get_ip_info(client_ip, logger)
                if ip_info:
                    cache_manager.set(CacheType.IP_INFO, client_ip, ip_info)
                    location = ip_info.get("city")

            if not location:
                location = default_location
        else:
            location = default_location

    weather_cache_key = f"full_weather_{location}_{effective_lang}"
    cached_weather_report = cache_manager.get(CacheType.WEATHER, weather_cache_key)
    if cached_weather_report:
        return ActionResponse(
            Action.RESPONSE,
            result=cached_weather_report,
            response=cached_weather_report,
        )

    city_info, error_reason, _ = fetch_city_info(location, api_key, api_host)
    if not city_info:
        message = _build_weather_error_response(
            effective_lang, error_reason or "not_found", location
        )
        return ActionResponse(Action.RESPONSE, result=message, response=message)

    soup = fetch_weather_page(city_info["fxLink"])
    if not soup:
        message = _build_weather_error_response(effective_lang, "service", location)
        return ActionResponse(Action.RESPONSE, result=message, response=message)

    try:
        city_name, current_abstract, current_basic, temps_list = parse_weather_info(soup)
    except Exception as exc:
        logger.bind(tag=TAG).error(f"解析天气页面失败，原因：{exc}")
        message = _build_weather_error_response(effective_lang, "service", location)
        return ActionResponse(Action.RESPONSE, result=message, response=message)

    weather_report = _build_weather_success_response(
        effective_lang,
        city_name,
        current_abstract,
        current_basic,
        temps_list,
    )

    cache_manager.set(CacheType.WEATHER, weather_cache_key, weather_report)

    return ActionResponse(
        Action.RESPONSE,
        result=weather_report,
        response=weather_report,
    )
