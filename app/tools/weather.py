"""Weather forecast and seasonal travel advisory tool (Open-Meteo live API + offline fallback)."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_CITY_COORDS: Dict[str, Tuple[float, float]] = {
    "Delhi": (28.6139, 77.2090),
    "Manali": (32.2432, 77.1892),
    "Kullu-Bhuntar": (31.9579, 77.1095),
    "Jaipur": (26.9124, 75.7873),
    "Rishikesh": (30.0869, 78.2676),
    "Goa": (15.4909, 73.8278),
    "Leh-Ladakh": (34.1526, 77.5771),
    "Munnar": (10.0889, 77.0595),
    "Udaipur": (24.5854, 73.7125),
}

_CITY_ALIASES: Dict[str, str] = {
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "manali": "Manali",
    "old manali": "Manali",
    "kullu": "Kullu-Bhuntar",
    "bhuntar": "Kullu-Bhuntar",
    "kullu-bhuntar": "Kullu-Bhuntar",
    "kullu bhuntar": "Kullu-Bhuntar",
    "jaipur": "Jaipur",
    "rishikesh": "Rishikesh",
    "goa": "Goa",
    "leh": "Leh-Ladakh",
    "ladakh": "Leh-Ladakh",
    "leh-ladakh": "Leh-Ladakh",
    "leh ladakh": "Leh-Ladakh",
    "munnar": "Munnar",
    "udaipur": "Udaipur",
}

_MONTH_NAMES: Dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def _normalize_destination(dest: str) -> Optional[str]:
    if not isinstance(dest, str):
        return None
    cleaned = dest.strip().lower()
    if not cleaned:
        return None
    if cleaned in _CITY_ALIASES:
        return _CITY_ALIASES[cleaned]
    primary = cleaned.split(",")[0].strip()
    return _CITY_ALIASES.get(primary)


def _infer_season_and_start_date(travel_date: Optional[str]) -> tuple:
    """Return (season_key, start_date) from optional travel_date string."""
    start_dt = date.today()
    month = start_dt.month

    if isinstance(travel_date, str) and travel_date.strip():
        raw = travel_date.strip()
        iso_match = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", raw)
        if iso_match:
            try:
                parsed = datetime(
                    int(iso_match.group(1)),
                    int(iso_match.group(2)),
                    int(iso_match.group(3)),
                ).date()
                start_dt = parsed
                month = parsed.month
            except ValueError:
                pass
        else:
            lowered = raw.lower()
            for name, m_num in _MONTH_NAMES.items():
                if re.search(rf"\b{name}\b", lowered):
                    month = m_num
                    break

    if month in (12, 1, 2):
        season = "winter"
    elif month in (3, 4, 5, 6):
        season = "summer"
    elif month in (7, 8, 9):
        season = "monsoon"
    else:
        season = "autumn"
    return season, start_dt


_WEATHER_PROFILES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Manali": {
        "winter": {
            "temp_min_c": -2,
            "temp_max_c": 10,
            "condition": "Crisp mountain sunshine with snow flurries in Solang & Atal Tunnel",
            "precipitation_risk": "moderate",
            "advisory": "Sub-zero nights and icy roads around Solang/Rohtang; Atal Tunnel may see snow closures.",
            "packing_tips": ["Insulated down jacket", "Thermal base layers", "Waterproof trekking boots", "Gloves & beanie"],
        },
        "summer": {
            "temp_min_c": 11,
            "temp_max_c": 24,
            "condition": "Pleasant cool mornings and sunny afternoons",
            "precipitation_risk": "low",
            "advisory": "Ideal trekking and sightseeing weather; carry light woollens for breezy evenings.",
            "packing_tips": ["Light fleece jacket", "Breathable trekking layers", "Sunscreen & sunglasses", "Trail shoes"],
        },
        "monsoon": {
            "temp_min_c": 13,
            "temp_max_c": 22,
            "condition": "Misty valleys with intermittent mountain showers",
            "precipitation_risk": "high",
            "advisory": "Check highway landslide alerts on Mandi–Kullu–Manali NH-3 and keep buffer time.",
            "packing_tips": ["Waterproof rain shell", "Quick-dry trekking pants", "Anti-slip shoes", "Dry bag for electronics"],
        },
        "autumn": {
            "temp_min_c": 5,
            "temp_max_c": 18,
            "condition": "Clear blue Himalayan skies and crisp autumn air",
            "precipitation_risk": "low",
            "advisory": "Clear visibility for Jogini Falls and Solang trails; chilly after sunset.",
            "packing_tips": ["Warm windproof jacket", "Layering sweaters", "Moisturizer & lip balm", "Sturdy walking shoes"],
        },
    },
    "Kullu-Bhuntar": {
        "winter": {
            "temp_min_c": 2,
            "temp_max_c": 14,
            "condition": "Chilly mornings with clear sunny valley afternoons",
            "precipitation_risk": "moderate",
            "advisory": "Morning valley fog can delay ATR-72 flights into Bhuntar (KUU); keep buffer hours.",
            "packing_tips": ["Warm jacket", "Thermals", "Sunglasses", "Comfortable walking shoes"],
        },
        "summer": {
            "temp_min_c": 14,
            "temp_max_c": 28,
            "condition": "Mild sunny days and cool riverside evenings",
            "precipitation_risk": "low",
            "advisory": "Great conditions for Tirthan Valley walks and rafting on the Beas.",
            "packing_tips": ["Cotton shirts", "Light cardigan", "Sun hat", "Grip sandals or trail shoes"],
        },
        "monsoon": {
            "temp_min_c": 16,
            "temp_max_c": 25,
            "condition": "Lush green hills with frequent rain spells",
            "precipitation_risk": "high",
            "advisory": "Avoid riverside camping during heavy rain warnings; occasional flight disruptions at KUU.",
            "packing_tips": ["Raincoat", "Waterproof footwear", "Umbrella", "Mosquito repellent"],
        },
        "autumn": {
            "temp_min_c": 8,
            "temp_max_c": 21,
            "condition": "Sunny and crisp post-monsoon weather",
            "precipitation_risk": "low",
            "advisory": "Peak clarity across Kullu & Tirthan valleys with low rain risk.",
            "packing_tips": ["Medium fleece", "Daypack", "Sunscreen", "Hiking shoes"],
        },
    },
    "Delhi": {
        "winter": {
            "temp_min_c": 7,
            "temp_max_c": 20,
            "condition": "Cool misty mornings and pleasant sunny afternoons",
            "precipitation_risk": "low",
            "advisory": "Early morning fog may affect flights/trains; carry a warm layer for evenings.",
            "packing_tips": ["Medium sweater or jacket", "Scarf", "Comfortable walking sneakers", "Reusable water bottle"],
        },
        "summer": {
            "temp_min_c": 26,
            "temp_max_c": 41,
            "condition": "Hot and dry with bright sunshine",
            "precipitation_risk": "low",
            "advisory": "Plan outdoor monuments early morning or post-17:00 and stay hydrated.",
            "packing_tips": ["Loose cotton clothing", "Sunglasses & cap", "High-SPF sunscreen", "Electrolyte packets"],
        },
        "monsoon": {
            "temp_min_c": 26,
            "temp_max_c": 34,
            "condition": "Warm and humid with scattered showers",
            "precipitation_risk": "moderate",
            "advisory": "Traffic slows during heavy downpours; prefer Delhi Metro for Old/Central Delhi sightseeing.",
            "packing_tips": ["Compact umbrella", "Breathable fabrics", "Water-resistant sandals"],
        },
        "autumn": {
            "temp_min_c": 16,
            "temp_max_c": 30,
            "condition": "Warm days and comfortable breezy evenings",
            "precipitation_risk": "low",
            "advisory": "Pleasant heritage walking weather across Humayun's Tomb and Lodhi Garden.",
            "packing_tips": ["Light cottons", "Evening cardigan", "Walking shoes"],
        },
    },
    "Jaipur": {
        "winter": {
            "temp_min_c": 9,
            "temp_max_c": 23,
            "condition": "Bright sunny days and cool desert evenings",
            "precipitation_risk": "low",
            "advisory": "Prime sightseeing season for Amer Fort, Nahargarh, and Old City bazaars.",
            "packing_tips": ["Light jacket for evenings", "Sunglasses", "Comfortable walking shoes"],
        },
        "summer": {
            "temp_min_c": 27,
            "temp_max_c": 42,
            "condition": "Hot arid afternoons",
            "precipitation_risk": "low",
            "advisory": "Visit Amer Fort right at 08:00 opening and schedule indoor palaces midday.",
            "packing_tips": ["Sun hat", "Linen/cotton clothes", "Sunscreen", "Hydration bottle"],
        },
        "monsoon": {
            "temp_min_c": 25,
            "temp_max_c": 34,
            "condition": "Partly cloudy with occasional refreshing showers",
            "precipitation_risk": "moderate",
            "advisory": "Scenic views from Nahargarh hills; carry light rain protection.",
            "packing_tips": ["Umbrella", "Light breathable clothing", "Non-slip shoes"],
        },
        "autumn": {
            "temp_min_c": 17,
            "temp_max_c": 32,
            "condition": "Clear skies and warm sunny afternoons",
            "precipitation_risk": "low",
            "advisory": "Great visibility for sunset forts and rooftop dining.",
            "packing_tips": ["Sunglasses", "Light layers", "Walking shoes"],
        },
    },
    "Rishikesh": {
        "winter": {
            "temp_min_c": 8,
            "temp_max_c": 21,
            "condition": "Cool Himalayan breeze along the Ganga",
            "precipitation_risk": "low",
            "advisory": "Chilly mornings during Ganga Aarti and riverside yoga; crisp daytime sun.",
            "packing_tips": ["Fleece jacket", "Yoga mat/shawl", "Walking shoes", "Warm socks"],
        },
        "summer": {
            "temp_min_c": 20,
            "temp_max_c": 36,
            "condition": "Warm sunny days and pleasant river evenings",
            "precipitation_risk": "low",
            "advisory": "Ideal for morning rafting and waterfall treks; start Kunjapuri trek before dawn.",
            "packing_tips": ["Quick-dry activewear", "Sunscreen", "Sandals with heel strap"],
        },
        "monsoon": {
            "temp_min_c": 22,
            "temp_max_c": 31,
            "condition": "Humid with heavy Ganga valley showers",
            "precipitation_risk": "high",
            "advisory": "White-water rafting is typically suspended during peak monsoon (July–August).",
            "packing_tips": ["Rain poncho", "Grip footwear", "Light cottons"],
        },
        "autumn": {
            "temp_min_c": 14,
            "temp_max_c": 28,
            "condition": "Clear skies, calm river breeze, mild warmth",
            "precipitation_risk": "low",
            "advisory": "Peak season for peaceful ashram stays, treks, and Ganga rafting.",
            "packing_tips": ["Light jacket for evening Aarti", "Trail shoes", "Sunscreen"],
        },
    },
    "Goa": {
        "winter": {
            "temp_min_c": 20,
            "temp_max_c": 31,
            "condition": "Sunny coastal breeze and low humidity",
            "precipitation_risk": "low",
            "advisory": "Peak beach & heritage walk weather across North and South Goa.",
            "packing_tips": ["Linen clothing", "Sunscreen", "Sunglasses", "Flip-flops & sneakers"],
        },
        "summer": {
            "temp_min_c": 25,
            "temp_max_c": 34,
            "condition": "Warm tropical sunshine with sea breeze",
            "precipitation_risk": "low",
            "advisory": "Stay shaded midday and enjoy quieter South Goa beaches at sunset.",
            "packing_tips": ["Breathable cottons", "UV sunglasses", "Hydration", "Swimwear"],
        },
        "monsoon": {
            "temp_min_c": 24,
            "temp_max_c": 29,
            "condition": "Lush green Konkan rains and breezy coastlines",
            "precipitation_risk": "high",
            "advisory": "Swimming in the sea is restricted due to strong currents; ideal for Fontainhas & spice farms.",
            "packing_tips": ["Waterproof jacket", "Quick-dry shorts", "Waterproof sandals"],
        },
        "autumn": {
            "temp_min_c": 22,
            "temp_max_c": 32,
            "condition": "Warm sunny days with occasional light showers",
            "precipitation_risk": "moderate",
            "advisory": "Post-monsoon greenery with fewer crowds before December peak.",
            "packing_tips": ["Light summer wear", "Compact umbrella", "Sunscreen"],
        },
    },
    "Leh-Ladakh": {
        "winter": {
            "temp_min_c": -14,
            "temp_max_c": 1,
            "condition": "Freezing high-altitude sunshine and snow-covered passes",
            "precipitation_risk": "low",
            "advisory": "Extreme cold; Manali–Leh and Srinagar–Leh highways are closed; fly in and acclimatize 48h.",
            "packing_tips": ["Heavy down parka (-15C rated)", "Thermal layers", "UV snow goggles", "Lip balm & moisturizer"],
        },
        "summer": {
            "temp_min_c": 7,
            "temp_max_c": 22,
            "condition": "Crisp high-altitude sunshine with chilly nights",
            "precipitation_risk": "low",
            "advisory": "Rest first 24–48 hours in Leh (3,500m) to acclimatize before Nubra/Pangong.",
            "packing_tips": ["Windproof fleece", "High-SPF sunscreen", "Polarized sunglasses", "Reusable water bottle"],
        },
        "monsoon": {
            "temp_min_c": 10,
            "temp_max_c": 24,
            "condition": "Rain-shadow dry days with occasional cloudy spells",
            "precipitation_risk": "low",
            "advisory": "Ladakh lies in a rain-shadow and remains mostly dry while approach highways may face landslides.",
            "packing_tips": ["Layered jacket", "Sunblock", "Trail boots", "Hydration salts"],
        },
        "autumn": {
            "temp_min_c": -2,
            "temp_max_c": 14,
            "condition": "Golden poplar trees and crystal-clear cold skies",
            "precipitation_risk": "low",
            "advisory": "Sharp evening temperature drop; ensure heated guesthouse bookings.",
            "packing_tips": ["Warm down jacket", "Thermals", "Woollen cap & gloves"],
        },
    },
    "Munnar": {
        "winter": {
            "temp_min_c": 10,
            "temp_max_c": 22,
            "condition": "Misty tea gardens and cool crisp mornings",
            "precipitation_risk": "low",
            "advisory": "Ideal weather for Kolukkumalai sunrise and Lakshmi Hills ridge treks.",
            "packing_tips": ["Light fleece jacket", "Trekking shoes", "Sunglasses", "Daypack"],
        },
        "summer": {
            "temp_min_c": 15,
            "temp_max_c": 26,
            "condition": "Pleasant hill-station warmth with afternoon clouds",
            "precipitation_risk": "moderate",
            "advisory": "Cool escape from plains heat; light afternoon showers possible.",
            "packing_tips": ["Light layers", "Rain poncho", "Walking shoes"],
        },
        "monsoon": {
            "temp_min_c": 14,
            "temp_max_c": 21,
            "condition": "Dense mist and lush Western Ghats rainfall",
            "precipitation_risk": "high",
            "advisory": "Expect mist-wrapped viewpoints and leeches on forest trails; drive carefully in fog.",
            "packing_tips": ["Waterproof shell", "Leech socks for trails", "Quick-dry clothing"],
        },
        "autumn": {
            "temp_min_c": 12,
            "temp_max_c": 23,
            "condition": "Emerald post-monsoon tea hills with clear mornings",
            "precipitation_risk": "moderate",
            "advisory": "Start outdoor treks before 08:00 for clearest valley panoramas.",
            "packing_tips": ["Windbreaker", "Hiking boots", "Umbrella"],
        },
    },
    "Udaipur": {
        "winter": {
            "temp_min_c": 10,
            "temp_max_c": 25,
            "condition": "Crisp sunny lakeside days and cool evenings",
            "precipitation_risk": "low",
            "advisory": "Peak season for City Palace, Lake Pichola boating, and Sajjangarh sunsets.",
            "packing_tips": ["Light jacket for evenings", "Sunglasses", "Comfortable walking shoes"],
        },
        "summer": {
            "temp_min_c": 26,
            "temp_max_c": 41,
            "condition": "Warm dry Aravalli afternoons",
            "precipitation_risk": "low",
            "advisory": "Visit palaces before 10:30 and schedule lakeside boat rides around sunset.",
            "packing_tips": ["Breathable cottons", "Sun hat", "Sunscreen", "Hydration bottle"],
        },
        "monsoon": {
            "temp_min_c": 23,
            "temp_max_c": 31,
            "condition": "Lush green hills and brimming lakes with refreshing showers",
            "precipitation_risk": "moderate",
            "advisory": "Monsoon Palace overlooks emerald Aravalli valleys; carry compact rain gear.",
            "packing_tips": ["Umbrella", "Quick-dry clothing", "Anti-slip walking shoes"],
        },
        "autumn": {
            "temp_min_c": 16,
            "temp_max_c": 31,
            "condition": "Clear post-monsoon skies and pleasant lakeside breeze",
            "precipitation_risk": "low",
            "advisory": "Full lakes and comfortable walking weather across Old City ghats.",
            "packing_tips": ["Light evening layer", "Walking shoes", "Sunglasses"],
        },
    },
}


def _is_valid_key(key: str) -> bool:
    return bool(key and not key.startswith("your-") and len(key.strip()) > 6)


def _wmo_condition_and_risk(code: int, precip_prob: Optional[float]) -> Tuple[str, str]:
    """Translate WMO weather code and precipitation probability into condition & risk."""
    if code == 0:
        cond = "Clear sky"
        base_risk = "low"
    elif code in (1, 2, 3):
        cond = "Partly cloudy" if code in (1, 2) else "Overcast"
        base_risk = "low"
    elif code in (45, 48):
        cond = "Foggy / misty conditions"
        base_risk = "low"
    elif code in (51, 53, 55, 56, 57):
        cond = "Light drizzle"
        base_risk = "moderate"
    elif code in (61, 63, 65, 66, 67, 80, 81, 82):
        cond = "Rain showers" if code in (61, 80) else "Moderate to heavy rain"
        base_risk = "high" if code in (65, 82) else "moderate"
    elif code in (71, 73, 75, 77, 85, 86):
        cond = "Snowfall / snow showers"
        base_risk = "moderate"
    elif code in (95, 96, 99):
        cond = "Thunderstorms"
        base_risk = "high"
    else:
        cond = "Variable weather"
        base_risk = "low"

    if precip_prob is not None:
        if precip_prob >= 60:
            base_risk = "high"
        elif precip_prob >= 30 and base_risk == "low":
            base_risk = "moderate"
    return cond, base_risk


def _build_live_advisory_and_tips(
    temp_min: float,
    temp_max: float,
    risk: str,
    condition: str,
) -> Tuple[str, List[str]]:
    tips: List[str] = []
    advisories: List[str] = []

    if temp_min <= 5:
        advisories.append("Chilly mornings and nights; pack thermal insulation.")
        tips.extend(["Insulated jacket", "Thermal base layers"])
    elif temp_max >= 33:
        advisories.append("Warm afternoons; plan outdoor sights early morning or evening and stay hydrated.")
        tips.extend(["Breathable cottons", "Sunscreen & sunglasses", "Reusable water bottle"])
    else:
        advisories.append("Comfortable daytime temperatures for sightseeing and outdoor trails.")
        tips.extend(["Light layering jacket", "Comfortable walking shoes"])

    if risk == "high" or "rain" in condition.lower() or "thunder" in condition.lower():
        advisories.append("High rain likelihood; carry waterproof gear and keep travel buffer time.")
        tips.extend(["Waterproof rain shell", "Anti-slip footwear"])
    elif "snow" in condition.lower():
        advisories.append("Possible snow conditions; check local road advisories.")
        tips.append("Waterproof boots")
    elif risk == "moderate":
        tips.append("Compact umbrella")

    # Deduplicate while preserving order
    dedup_tips = list(dict.fromkeys(tips))
    return " ".join(advisories), dedup_tips[:4]


def _resolve_coords_open_meteo(
    destination: str,
    norm_dest: Optional[str],
    timeout: float,
) -> Optional[Tuple[float, float, str]]:
    if norm_dest and norm_dest in _CITY_COORDS:
        lat, lon = _CITY_COORDS[norm_dest]
        return lat, lon, norm_dest

    clean_query = destination.split(",")[0].strip()
    if not clean_query:
        return None
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": clean_query, "count": 1, "language": "en", "format": "json"},
        )
        resp.raise_for_status()
        payload = resp.json()
    results = payload.get("results") or []
    if not results:
        return None
    top = results[0]
    return float(top["latitude"]), float(top["longitude"]), str(top.get("name") or clean_query)


def _fetch_open_meteo_forecast(
    destination: str,
    norm_dest: Optional[str],
    travel_date: Optional[str],
    days: int,
    season: str,
    start_dt: date,
) -> Optional[Dict[str, Any]]:
    settings = get_settings()
    today = date.today()
    offset_days = (start_dt - today).days

    # If user explicitly named a distant future month (e.g. "May" when today is December)
    # or an ISO date beyond Open-Meteo's 16-day forecast window, let seasonal fallback handle it.
    if travel_date and not re.search(r"\d{4}-\d{1,2}-\d{1,2}", travel_date):
        lowered = travel_date.lower()
        for name, m_num in _MONTH_NAMES.items():
            if re.search(rf"\b{name}\b", lowered) and m_num != today.month:
                return None

    if offset_days < 0 or offset_days > 14:
        return None

    timeout = float(settings.OPENMETEO_TIMEOUT_SECONDS)
    coords = _resolve_coords_open_meteo(destination, norm_dest, timeout)
    if coords is None:
        return None
    lat, lon, resolved_name = coords

    forecast_days = min(16, offset_days + days)
    base_url = "https://api.open-meteo.com/v1/forecast"
    params: Dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "auto",
        "forecast_days": forecast_days,
    }
    if _is_valid_key(settings.OPENMETEO_API_KEY):
        base_url = "https://customer-api.open-meteo.com/v1/forecast"
        params["apikey"] = settings.OPENMETEO_API_KEY.strip()

    with httpx.Client(timeout=timeout) as client:
        resp = client.get(base_url, params=params)
        resp.raise_for_status()
        data = resp.json()

    daily = data.get("daily") or {}
    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    t_max_list = daily.get("temperature_2m_max") or []
    t_min_list = daily.get("temperature_2m_min") or []
    precip_list = daily.get("precipitation_probability_max") or []

    if not dates or not t_max_list or not t_min_list:
        return None

    sliced_indices = [i for i in range(offset_days, min(len(dates), offset_days + days))]
    if not sliced_indices:
        return None

    daily_forecast: List[Dict[str, Any]] = []
    for day_idx in range(days):
        src_idx = sliced_indices[day_idx] if day_idx < len(sliced_indices) else sliced_indices[-1]
        day_dt = start_dt + timedelta(days=day_idx)
        wmo = int(codes[src_idx]) if src_idx < len(codes) and codes[src_idx] is not None else 0
        p_prob = float(precip_list[src_idx]) if src_idx < len(precip_list) and precip_list[src_idx] is not None else None
        t_min = round(float(t_min_list[src_idx]), 1)
        t_max = round(float(t_max_list[src_idx]), 1)
        cond, risk = _wmo_condition_and_risk(wmo, p_prob)
        daily_forecast.append(
            {
                "day": day_idx + 1,
                "date": dates[src_idx] if day_idx < len(sliced_indices) else day_dt.isoformat(),
                "condition": cond,
                "temp_min_c": t_min,
                "temp_max_c": t_max,
                "precipitation_risk": risk,
            }
        )

    overall_min = round(min(d["temp_min_c"] for d in daily_forecast), 1)
    overall_max = round(max(d["temp_max_c"] for d in daily_forecast), 1)
    risks = [d["precipitation_risk"] for d in daily_forecast]
    overall_risk = "high" if "high" in risks else ("moderate" if "moderate" in risks else "low")
    overall_cond = daily_forecast[0]["condition"]
    advisory, packing_tips = _build_live_advisory_and_tips(
        overall_min, overall_max, overall_risk, overall_cond
    )

    return {
        "tool_name": "weather",
        "mocked": False,
        "provider": "open-meteo",
        "status": "ok",
        "destination": resolved_name,
        "season": season,
        "temp_min_c": overall_min,
        "temp_max_c": overall_max,
        "condition": overall_cond,
        "precipitation_risk": overall_risk,
        "advisory": advisory,
        "packing_tips": packing_tips,
        "daily_forecast": daily_forecast,
    }


def get_weather_forecast(
    destination: str,
    travel_date: Optional[str] = None,
    days: int = 5,
) -> Dict[str, Any]:
    """Return Open-Meteo live weather forecast with graceful seasonal fallback."""
    if days <= 0 or days > 30:
        return {
            "tool_name": "weather",
            "mocked": True,
            "status": "error",
            "destination": destination,
            "error": "days must be between 1 and 30.",
        }

    norm_dest = _normalize_destination(destination)
    season, start_dt = _infer_season_and_start_date(travel_date)
    settings = get_settings()

    if settings.USE_LIVE_APIS and destination and destination.strip():
        try:
            live_result = _fetch_open_meteo_forecast(
                destination=destination,
                norm_dest=norm_dest,
                travel_date=travel_date,
                days=days,
                season=season,
                start_dt=start_dt,
            )
            if live_result is not None:
                return live_result
        except Exception as exc:
            logger.warning("Open-Meteo weather lookup failed for '%s', falling back to seasonal profile: %s", destination, exc)

    if not norm_dest or norm_dest not in _WEATHER_PROFILES:
        return {
            "tool_name": "weather",
            "mocked": True,
            "provider": "mock_seasonal_profile",
            "status": "not_found",
            "destination": destination,
            "season": "unknown",
            "temp_min_c": 0,
            "temp_max_c": 0,
            "condition": "Unavailable",
            "precipitation_risk": "low",
            "advisory": f"No weather profile found for '{destination}'.",
            "packing_tips": [],
            "daily_forecast": [],
        }

    profile = _WEATHER_PROFILES[norm_dest][season]

    daily_forecast: List[Dict[str, Any]] = []
    for idx in range(days):
        day_dt = start_dt + timedelta(days=idx)
        offset = (idx % 3) - 1
        daily_forecast.append(
            {
                "day": idx + 1,
                "date": day_dt.isoformat(),
                "condition": profile["condition"],
                "temp_min_c": profile["temp_min_c"] + offset,
                "temp_max_c": profile["temp_max_c"] + offset,
                "precipitation_risk": profile["precipitation_risk"],
            }
        )

    return {
        "tool_name": "weather",
        "mocked": True,
        "provider": "mock_seasonal_profile",
        "status": "ok",
        "destination": norm_dest,
        "season": season,
        "temp_min_c": profile["temp_min_c"],
        "temp_max_c": profile["temp_max_c"],
        "condition": profile["condition"],
        "precipitation_risk": profile["precipitation_risk"],
        "advisory": profile["advisory"],
        "packing_tips": list(profile["packing_tips"]),
        "daily_forecast": daily_forecast,
    }
