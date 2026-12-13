"""Attractions, sightseeing, and trekking places search tool (OpenTripMap live API + offline fallback)."""

from __future__ import annotations

import logging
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

_INTEREST_TO_OTM_KINDS: Dict[str, str] = {
    "nature": "natural",
    "scenic": "natural,view_points",
    "mountain": "natural,mountain_peaks",
    "trekking": "natural,sport",
    "adventure": "natural,sport,amusements",
    "heritage": "historic,architecture",
    "history": "historic,museums",
    "culture": "cultural,museums",
    "spiritual": "religion",
    "temple": "religion",
    "peaceful": "natural,religion",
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


def _place(
    place_id: str,
    name: str,
    destination: str,
    zone: str,
    category: str,
    tags: List[str],
    opening_hours: str,
    best_slot: str,
    duration_hours: float,
    entry_fee_inr: float,
    crowd_level: str,
    lat: float,
    lon: float,
    description: str,
) -> Dict[str, Any]:
    return {
        "id": place_id,
        "name": name,
        "destination": destination,
        "zone": zone,
        "category": category,
        "tags": tags,
        "opening_hours": opening_hours,
        "best_slot": best_slot,
        "duration_hours": float(duration_hours),
        "entry_fee_inr": float(entry_fee_inr),
        "crowd_level": crowd_level,
        "lat": float(lat),
        "lon": float(lon),
        "description": description,
    }


_PLACES: Dict[str, List[Dict[str, Any]]] = {
    "Manali": [
        _place("pl_man_1", "Hidimba Devi Temple", "Manali", "Old Manali", "heritage", ["temple", "culture", "cedar forest", "scenic", "spiritual"], "08:00-18:00", "morning", 1.5, 0.0, "medium", 32.2484, 77.1806, "16th-century pagoda-style wooden temple set in quiet Dungri deodar cedar forest."),
        _place("pl_man_2", "Jogini Falls Trail", "Manali", "Vashisht", "trekking", ["trekking", "waterfall", "adventure", "scenic", "peaceful", "mountain"], "06:00-17:30", "morning", 3.5, 0.0, "low", 32.2752, 77.1932, "Scenic pine-and-apple-orchard hike above Vashisht leading to a cascading mountain waterfall."),
        _place("pl_man_3", "Vashisht Hot Springs & Temple", "Manali", "Vashisht", "wellness", ["spiritual", "hot springs", "peaceful", "culture"], "07:00-21:00", "evening", 1.5, 0.0, "medium", 32.2654, 77.1877, "Natural geothermal sulfur springs and ancient stone shrine overlooking the Beas valley."),
        _place("pl_man_4", "Solang Valley", "Manali", "Solang Valley", "adventure", ["adventure", "paragliding", "scenic", "mountain", "snow"], "08:00-17:30", "morning", 4.0, 50.0, "high", 32.3168, 77.1574, "Alpine meadow famed for paragliding, zorbing, cable car views, and winter snow."),
        _place("pl_man_5", "Atal Tunnel & Sissu Valley Viewpoint", "Manali", "Solang Valley", "scenic", ["scenic", "mountain", "adventure", "road trip", "lake"], "07:00-18:00", "afternoon", 3.5, 0.0, "medium", 32.4050, 77.1390, "High-altitude engineering marvel opening into Lahaul's dramatic Sissu waterfall and peaks."),
        _place("pl_man_6", "Old Manali Riverside & Manu Temple Walk", "Manali", "Old Manali", "culture", ["cafes", "scenic", "peaceful", "culture", "walk"], "07:00-21:00", "evening", 2.0, 0.0, "low", 32.2572, 77.1759, "Laid-back lane of wooden cottages, Manalsu river bridges, and hillside Manu Temple."),
        _place("pl_man_7", "Lama Dugh Meadow Trek", "Manali", "Old Manali", "trekking", ["trekking", "mountain", "peaceful", "nature", "adventure"], "06:30-16:30", "morning", 5.0, 0.0, "low", 32.2441, 77.1635, "Low-crowd alpine meadow trek starting behind Hidimba Temple with panoramic Dhauladhar views."),
        _place("pl_man_8", "Naggar Castle & Roerich Art Gallery", "Manali", "Naggar", "heritage", ["heritage", "art", "scenic", "peaceful", "mountain"], "09:00-17:30", "afternoon", 3.0, 50.0, "low", 32.1146, 77.1645, "15th-century stone-and-timber castle and tranquil Himalayan estate of Nicholas Roerich."),
        _place("pl_man_9", "Sethan Valley Igloo & Snow Ridge", "Manali", "Sethan Valley", "nature", ["peaceful", "mountain", "trekking", "scenic", "offbeat"], "07:00-17:00", "afternoon", 3.5, 100.0, "low", 32.2219, 77.2248, "Quiet Buddhist hamlet above Prini offering uncrowded mountain trails and snow meadows."),
        _place("pl_man_10", "Mall Road & Van Vihar Cedar Park", "Manali", "Mall Road", "shopping", ["shopping", "evening", "food", "nature"], "09:00-21:30", "evening", 2.0, 20.0, "high", 32.2432, 77.1892, "Bustling central promenade beside shaded deodar park and Tibetan Handicraft Market."),
    ],
    "Kullu-Bhuntar": [
        _place("pl_kuu_1", "Great Himalayan National Park (Tirthan Gate)", "Kullu-Bhuntar", "Tirthan Valley", "trekking", ["trekking", "peaceful", "nature", "mountain", "wildlife"], "07:00-17:00", "morning", 5.0, 100.0, "low", 31.6400, 77.4500, "UNESCO World Heritage alpine forest trails with crystal streams and minimal crowds."),
        _place("pl_kuu_2", "Bijli Mahadev Temple Trek", "Kullu-Bhuntar", "Kullu Valley", "trekking", ["trekking", "spiritual", "scenic", "mountain", "peaceful"], "06:30-17:30", "morning", 4.0, 0.0, "low", 31.9367, 77.1670, "Ridge hike above Kullu offering 360-degree views of Parvati and Beas valleys."),
        _place("pl_kuu_3", "Kais Monastery & Apple Orchards", "Kullu-Bhuntar", "Kais", "culture", ["peaceful", "spiritual", "culture", "scenic"], "08:00-18:00", "afternoon", 2.0, 0.0, "low", 32.0281, 77.1394, "Serene Tibetan Buddhist monastery tucked amidst apple orchards halfway to Manali."),
        _place("pl_kuu_4", "Beas River Rafting Point (Babeli)", "Kullu-Bhuntar", "Babeli", "adventure", ["adventure", "rafting", "scenic"], "09:00-16:30", "afternoon", 2.0, 800.0, "medium", 31.9958, 77.1306, "Class II-III white-water rafting stretch along the upper Beas."),
        _place("pl_kuu_5", "Raghunath Temple & Dhalpur Maidan", "Kullu-Bhuntar", "Kullu Town", "heritage", ["heritage", "culture", "evening"], "06:00-20:00", "evening", 1.5, 0.0, "medium", 31.9579, 77.1095, "Historic 17th-century temple and local Kullu shawl weaving bazaar."),
    ],
    "Delhi": [
        _place("pl_del_1", "Humayun's Tomb", "Delhi", "South Delhi", "heritage", ["heritage", "architecture", "history", "scenic"], "06:00-18:00", "morning", 2.0, 40.0, "medium", 28.5933, 77.2507, "UNESCO Mughal garden-tomb and architectural precursor to the Taj Mahal."),
        _place("pl_del_2", "Lodhi Garden & Lodhi Art District", "Delhi", "South Delhi", "nature", ["peaceful", "nature", "walk", "art", "morning"], "06:00-20:00", "morning", 2.0, 0.0, "low", 28.5931, 77.2197, "Lush 15th-century heritage park paired with open-air street art murals."),
        _place("pl_del_3", "Qutub Minar Complex", "Delhi", "Mehrauli", "heritage", ["heritage", "history", "architecture"], "07:00-21:00", "afternoon", 2.0, 40.0, "high", 28.5245, 77.1855, "Iconic 73m Indo-Islamic victory tower and archaeological ruins."),
        _place("pl_del_4", "Chandni Chowk & Jama Masjid Walk", "Delhi", "Old Delhi", "culture", ["culture", "food", "heritage", "shopping"], "09:00-20:00", "afternoon", 3.0, 0.0, "high", 28.6507, 77.2334, "Historic Mughal-era lanes famed for spice markets and vegetarian street delicacies."),
        _place("pl_del_5", "India Gate & Kartavya Path", "Delhi", "Central Delhi", "scenic", ["scenic", "evening", "walk", "landmark"], "00:00-23:59", "evening", 1.5, 0.0, "medium", 28.6129, 77.2295, "Illuminated war memorial promenade ideal for evening strolls."),
        _place("pl_del_6", "Hauz Khas Complex & Deer Park", "Delhi", "South Delhi", "culture", ["cafes", "heritage", "evening", "lake"], "07:00-20:00", "evening", 2.5, 0.0, "medium", 28.5535, 77.1945, "Medieval reservoir ruins flanked by quiet deer park trails and boutique cafes."),
    ],
    "Jaipur": [
        _place("pl_jai_1", "Amer Fort & Maota Lake", "Jaipur", "Amer", "heritage", ["heritage", "fort", "architecture", "scenic"], "08:00-17:30", "morning", 3.0, 100.0, "high", 26.9855, 75.8513, "Grand Rajput hilltop citadel overlooking Maota Lake with Sheesh Mahal."),
        _place("pl_jai_2", "Nahargarh Fort Sunset Ridge", "Jaipur", "Nahargarh", "scenic", ["scenic", "sunset", "fort", "adventure"], "10:00-21:00", "evening", 2.5, 50.0, "medium", 26.9373, 75.8155, "Aravalli ridge fort commanding panoramic evening views over the Pink City."),
        _place("pl_jai_3", "City Palace & Jantar Mantar", "Jaipur", "Old City", "heritage", ["heritage", "museum", "culture"], "09:30-17:30", "afternoon", 2.5, 200.0, "medium", 26.9258, 75.8237, "Royal courtyards and UNESCO astronomical observatory in central Jaipur."),
        _place("pl_jai_4", "Hawa Mahal & Johari Bazaar", "Jaipur", "Old City", "culture", ["culture", "architecture", "shopping", "food"], "09:00-17:00", "morning", 2.0, 50.0, "high", 26.9239, 75.8267, "Five-storey sandstone facade and traditional textile/gemstone markets."),
        _place("pl_jai_5", "Galta Ji & Sisodia Rani Bagh", "Jaipur", "Ghat Ki Guni", "nature", ["peaceful", "temple", "nature", "scenic"], "07:00-18:00", "afternoon", 2.0, 50.0, "low", 26.9163, 75.8760, "Quiet terraced royal gardens and hillside spring temples east of the city."),
    ],
    "Rishikesh": [
        _place("pl_rsk_1", "Kunjapuri Devi Sunrise Trek", "Rishikesh", "Narendra Nagar", "trekking", ["trekking", "mountain", "peaceful", "sunrise", "scenic"], "05:00-18:00", "morning", 3.5, 0.0, "low", 30.1656, 78.3082, "Peaceful Himalayan ridge trek offering dawn views over Gangotri & Chaukhamba peaks."),
        _place("pl_rsk_2", "Neer Garh Waterfall Trail", "Rishikesh", "Tapovan", "nature", ["trekking", "waterfall", "nature", "peaceful", "adventure"], "07:00-17:30", "morning", 2.5, 50.0, "low", 30.1436, 78.3340, "Forest trail above Tapovan leading to tiered turquoise jungle pools."),
        _place("pl_rsk_3", "Beatles Ashram (Chaurasi Kutia)", "Rishikesh", "Swarg Ashram", "culture", ["culture", "peaceful", "history", "art"], "09:00-16:30", "afternoon", 2.0, 150.0, "low", 30.1118, 78.3145, "Tranquil Rajaji forest meditation domes covered in vibrant murals."),
        _place("pl_rsk_4", "Ganga White-Water Rafting (Shivpuri)", "Rishikesh", "Shivpuri", "adventure", ["adventure", "rafting", "river"], "08:00-15:30", "afternoon", 3.0, 650.0, "medium", 30.1355, 78.3894, "16-km rafting stretch through Grade II-III Himalayan rapids."),
        _place("pl_rsk_5", "Parmarth Niketan & Triveni Ganga Aarti", "Rishikesh", "Swarg Ashram", "spiritual", ["spiritual", "evening", "culture", "river"], "06:00-20:30", "evening", 1.5, 0.0, "high", 30.1195, 78.3095, "Atmospheric twilight river-lamp ceremony accompanied by Vedic chants."),
        _place("pl_rsk_6", "Vashishta Gufa Riverside Cave", "Rishikesh", "Gular Dogi", "spiritual", ["peaceful", "spiritual", "nature", "meditation"], "07:00-17:00", "morning", 2.5, 0.0, "low", 30.1445, 78.4191, "Quiet white-sand Ganga bend and ancient meditation cave 22 km upriver."),
    ],
    "Goa": [
        _place("pl_goa_1", "Chapora Fort & Vagator Cliff Walk", "Goa", "North Goa - Anjuna", "scenic", ["scenic", "fort", "sunset", "beach"], "06:00-19:30", "evening", 2.0, 0.0, "medium", 15.6064, 73.7365, "Laterite hilltop fort framing golden sunsets over the Arabian Sea."),
        _place("pl_goa_2", "Fontainhas Latin Quarter Walk", "Goa", "Panjim - Fontainhas", "heritage", ["heritage", "culture", "architecture", "walk"], "08:00-20:00", "morning", 2.0, 0.0, "low", 15.4968, 73.8315, "Pastel Portuguese-era alleys, art bakeries, and heritage chapels."),
        _place("pl_goa_3", "Palolem & Butterfly Beach Kayak Cove", "Goa", "South Goa - Palolem", "nature", ["beach", "peaceful", "adventure", "kayaking"], "06:30-18:30", "morning", 3.5, 300.0, "low", 15.0100, 74.0232, "Crescent palm bay with calm morning kayaking to hidden Butterfly Beach."),
        _place("pl_goa_4", "Old Goa Basilica & Se Cathedral", "Goa", "Old Goa", "heritage", ["heritage", "culture", "history"], "09:00-18:00", "afternoon", 2.0, 0.0, "medium", 15.5009, 73.9116, "UNESCO 16th-century baroque churches set in leafy grounds."),
        _place("pl_goa_5", "Agonda Beach Quiet Sunset Strip", "Goa", "South Goa - Agonda", "scenic", ["peaceful", "beach", "sunset", "relax"], "06:00-21:00", "evening", 2.5, 0.0, "low", 15.0446, 73.9888, "Uncrowded protected turtle-nesting shoreline ideal for quiet evenings."),
    ],
    "Leh-Ladakh": [
        _place("pl_leh_1", "Shanti Stupa Sunset Overlook", "Leh-Ladakh", "Changspa", "spiritual", ["spiritual", "scenic", "sunset", "peaceful", "mountain"], "06:00-20:00", "evening", 1.5, 0.0, "medium", 34.1738, 77.5748, "White-domed hilltop stupa overlooking Leh town and Stok Kangri range."),
        _place("pl_leh_2", "Thiksey Monastery & Morning Prayer", "Leh-Ladakh", "Indus Valley", "culture", ["spiritual", "culture", "heritage", "mountain", "peaceful"], "06:00-18:00", "morning", 2.5, 50.0, "low", 34.0561, 77.6669, "Twelve-storey hilltop Tibetan gompa above the green Indus floodplain."),
        _place("pl_leh_3", "Sham Valley Apricot Village Trek", "Leh-Ladakh", "Sham Valley", "trekking", ["trekking", "mountain", "peaceful", "offbeat", "scenic"], "07:00-17:00", "morning", 4.5, 0.0, "low", 34.2367, 77.1520, "Gentle low-altitude acclimatization hike connecting Likir, Yangthang, and Hemis Shukpachan."),
        _place("pl_leh_4", "Pangong Tso Lake Excursion", "Leh-Ladakh", "Pangong", "scenic", ["scenic", "lake", "mountain", "adventure"], "06:00-18:00", "afternoon", 6.0, 400.0, "medium", 33.7595, 78.6674, "High-altitude azure glacial lake bordered by barren Himalayan peaks."),
        _place("pl_leh_5", "Leh Palace & Old Town Heritage Lanes", "Leh-Ladakh", "Old Road Leh", "heritage", ["heritage", "history", "culture"], "08:00-17:00", "afternoon", 2.0, 25.0, "low", 34.1659, 77.5861, "17th-century nine-storey royal palace towering over Leh Bazaar."),
    ],
    "Munnar": [
        _place("pl_mun_1", "Kolukkumalai Sunrise & Tea Ridge", "Munnar", "Suryanelli", "scenic", ["scenic", "mountain", "sunrise", "peaceful", "trekking"], "04:30-16:00", "morning", 4.0, 150.0, "low", 10.0793, 77.2216, "World's highest organic tea plantation with dramatic cloud-sea dawn views."),
        _place("pl_mun_2", "Lakshmi Hills Ridge Trek", "Munnar", "Munnar Town", "trekking", ["trekking", "mountain", "peaceful", "nature", "scenic"], "06:30-16:30", "morning", 4.0, 0.0, "low", 10.0745, 77.0412, "Quiet 7-km grassland ridge hike weaving through spice groves and tea slopes."),
        _place("pl_mun_3", "Eravikulam National Park (Rajamalai)", "Munnar", "Rajamalai", "nature", ["nature", "wildlife", "mountain", "scenic"], "07:30-16:00", "morning", 3.0, 200.0, "medium", 10.1996, 77.0615, "Shola-grassland sanctuary home to the endangered Nilgiri Tahr."),
        _place("pl_mun_4", "Pothamedu Viewpoint & Tea Museum", "Munnar", "Pothamedu", "culture", ["scenic", "evening", "tea", "peaceful"], "09:00-18:00", "evening", 2.0, 120.0, "low", 10.0569, 77.0442, "Misty valley sunset point paired with Tata KDHP tea processing heritage."),
        _place("pl_mun_5", "Mattupetty Dam & Kundala Lake", "Munnar", "Mattupetty", "scenic", ["lake", "scenic", "nature"], "09:00-17:00", "afternoon", 2.5, 20.0, "medium", 10.1066, 77.1238, "Serene reservoir framed by eucalyptus groves and rolling tea hills."),
    ],
    "Udaipur": [
        _place("pl_udr_1", "City Palace & Crystal Gallery", "Udaipur", "Old City", "heritage", ["heritage", "palace", "architecture", "scenic"], "09:30-17:30", "morning", 3.0, 300.0, "high", 24.5764, 73.6835, "Grand 16th-century Mewar royal palace complex overlooking Lake Pichola."),
        _place("pl_udr_2", "Lake Pichola Sunset Boat & Jag Mandir", "Udaipur", "Lake Pichola", "scenic", ["scenic", "lake", "sunset", "heritage"], "09:00-18:30", "evening", 2.0, 400.0, "medium", 24.5720, 73.6790, "Serene boat cruise across Lake Pichola framing Aravalli hills and island palaces."),
        _place("pl_udr_3", "Saheliyon Ki Bari & Fateh Sagar Promenade", "Udaipur", "Fateh Sagar", "nature", ["nature", "peaceful", "garden", "lake"], "09:00-19:00", "morning", 2.0, 20.0, "low", 24.6025, 73.6852, "Fountain-lined royal courtyard gardens beside calm Fateh Sagar Lake."),
        _place("pl_udr_4", "Sajjangarh Monsoon Palace Ridge", "Udaipur", "Sajjangarh", "scenic", ["scenic", "sunset", "mountain", "peaceful"], "09:00-18:00", "evening", 2.5, 110.0, "low", 24.5936, 73.6391, "Hilltop marble palace offering panoramic 360-degree views over Udaipur's lakes."),
        _place("pl_udr_5", "Bagore Ki Haveli & Gangaur Ghat", "Udaipur", "Old City", "culture", ["culture", "heritage", "evening", "dance"], "09:30-20:00", "evening", 2.0, 100.0, "medium", 24.5797, 73.6817, "18th-century waterfront haveli hosting traditional Rajasthani folk performances."),
    ],
}


def _is_valid_key(key: str) -> bool:
    return bool(key and not key.startswith("your-") and len(key.strip()) > 6)


def _map_otm_kinds_to_category_and_slot(kinds_str: str, rate: int) -> Tuple[str, str, str]:
    lowered = (kinds_str or "").lower()
    if any(k in lowered for k in ("natural", "mountain", "waterfalls", "parks")):
        category, best_slot = "nature", "morning"
    elif any(k in lowered for k in ("religion", "temples", "monasteries")):
        category, best_slot = "spiritual", "morning"
    elif any(k in lowered for k in ("historic", "fortifications", "castles", "palaces", "architecture")):
        category, best_slot = "heritage", "afternoon"
    elif any(k in lowered for k in ("museums", "cultural", "theatres")):
        category, best_slot = "culture", "afternoon"
    elif any(k in lowered for k in ("sport", "amusements")):
        category, best_slot = "adventure", "morning"
    else:
        category, best_slot = "scenic", "evening"

    if rate >= 7:
        crowd_level = "high"
    elif rate >= 4:
        crowd_level = "medium"
    else:
        crowd_level = "low"
    return category, best_slot, crowd_level


def _fetch_opentripmap_places(
    destination: str,
    norm_dest: Optional[str],
    interests: Optional[List[str]],
    max_entry_fee_inr: Optional[float],
    exclude_crowded: bool,
) -> Optional[Dict[str, Any]]:
    settings = get_settings()
    api_key = settings.OPENTRIPMAP_API_KEY.strip()
    if not _is_valid_key(api_key):
        return None

    timeout = float(settings.OPENTRIPMAP_TIMEOUT_SECONDS)
    base_url = "https://api.opentripmap.com/0.1/en/places"
    clean_query = destination.split(",")[0].strip()

    with httpx.Client(timeout=timeout) as client:
        if norm_dest and norm_dest in _CITY_COORDS:
            lat, lon = _CITY_COORDS[norm_dest]
            resolved_name = norm_dest
        else:
            geo_resp = client.get(
                f"{base_url}/geoname",
                params={"name": clean_query, "apikey": api_key},
            )
            geo_resp.raise_for_status()
            geo = geo_resp.json()
            if not isinstance(geo, dict) or "lat" not in geo or "lon" not in geo:
                return None
            lat, lon = float(geo["lat"]), float(geo["lon"])
            resolved_name = str(geo.get("name") or clean_query)

        interest_tokens = [
            tok.strip().lower()
            for tok in (interests or [])
            if isinstance(tok, str) and tok.strip()
        ]
        otm_kinds_set: List[str] = []
        for tok in interest_tokens:
            mapped = _INTEREST_TO_OTM_KINDS.get(tok)
            if mapped:
                for k in mapped.split(","):
                    if k not in otm_kinds_set:
                        otm_kinds_set.append(k)

        params: Dict[str, Any] = {
            "radius": 20000,
            "lon": lon,
            "lat": lat,
            "rate": 2,
            "format": "json",
            "limit": 40,
            "apikey": api_key,
        }
        if otm_kinds_set:
            params["kinds"] = ",".join(otm_kinds_set)

        rad_resp = client.get(f"{base_url}/radius", params=params)
        rad_resp.raise_for_status()
        items = rad_resp.json()
        if (not isinstance(items, list) or len(items) < 12) and "kinds" in params:
            params.pop("kinds")
            rad_resp = client.get(f"{base_url}/radius", params=params)
            rad_resp.raise_for_status()
            broad_items = rad_resp.json()
            if isinstance(broad_items, list):
                existing_xids = {str(r.get("xid") or "") for r in (items if isinstance(items, list) else [])}
                merged_items = list(items) if isinstance(items, list) else []
                for b in broad_items:
                    if str(b.get("xid") or "") not in existing_xids:
                        merged_items.append(b)
                items = merged_items

        if not isinstance(items, list) or not items:
            return None

        seen_names = set()
        candidates: List[Dict[str, Any]] = []
        for raw in items:
            name = str(raw.get("name") or "").strip()
            if not name or name.lower() in seen_names:
                continue
            seen_names.add(name.lower())
            candidates.append(raw)
            if len(candidates) >= 15:
                break

        if not candidates:
            return None

        places: List[Dict[str, Any]] = []
        for raw in candidates:
            xid = str(raw.get("xid") or "")
            name = str(raw.get("name") or "").strip()
            kinds_str = str(raw.get("kinds") or "")
            rate = int(raw.get("rate") or 2)
            point = raw.get("point") or {}
            p_lat = float(point.get("lat") or lat)
            p_lon = float(point.get("lon") or lon)

            category, best_slot, crowd_level = _map_otm_kinds_to_category_and_slot(kinds_str, rate)
            if exclude_crowded and crowd_level == "high":
                continue

            entry_fee_inr = 0.0
            if max_entry_fee_inr is not None and entry_fee_inr > float(max_entry_fee_inr):
                continue

            zone = resolved_name
            description = f"{name} ({kinds_str.replace('_', ' ').replace(',', ', ')}) near {resolved_name}."
            if xid:
                try:
                    det_resp = client.get(f"{base_url}/xid/{xid}", params={"apikey": api_key})
                    if det_resp.status_code == 200:
                        det = det_resp.json()
                        addr = det.get("address") or {}
                        zone = str(addr.get("suburb") or addr.get("city_district") or addr.get("town") or resolved_name)
                        extract = (det.get("wikipedia_extracts") or {}).get("text")
                        if extract:
                            description = str(extract).strip()[:240]
                except Exception:
                    pass

            tags = [t.replace("_", " ") for t in kinds_str.split(",") if t][:6]
            if category not in tags:
                tags.append(category)

            places.append(
                _place(
                    place_id=f"otm_{xid or len(places) + 1}",
                    name=name,
                    destination=resolved_name,
                    zone=zone,
                    category=category,
                    tags=tags,
                    opening_hours="07:00-18:00",
                    best_slot=best_slot,
                    duration_hours=2.5,
                    entry_fee_inr=entry_fee_inr,
                    crowd_level=crowd_level,
                    lat=p_lat,
                    lon=p_lon,
                    description=description,
                )
            )

        if not places:
            return None

        # Supplement sparse OpenTripMap results with curated local spots so multi-day
        # itineraries have distinct zone-clustered activities across every day.
        if norm_dest and norm_dest in _PLACES and len(places) < 12:
            existing_lower = {p["name"].strip().lower() for p in places}
            for fallback_place in _PLACES[norm_dest]:
                if exclude_crowded and fallback_place["crowd_level"] == "high":
                    continue
                if max_entry_fee_inr is not None and fallback_place["entry_fee_inr"] > float(max_entry_fee_inr):
                    continue
                if fallback_place["name"].strip().lower() not in existing_lower:
                    places.append(dict(fallback_place))
                    existing_lower.add(fallback_place["name"].strip().lower())
                if len(places) >= 15:
                    break

        return {
            "tool_name": "places",
            "mocked": False,
            "provider": "opentripmap",
            "status": "ok",
            "destination": resolved_name,
            "places": places,
        }


def search_places(
    destination: str,
    interests: Optional[List[str]] = None,
    max_entry_fee_inr: Optional[float] = None,
    exclude_crowded: bool = False,
) -> Dict[str, Any]:
    """Search OpenTripMap live attractions with graceful offline catalog fallback."""
    if max_entry_fee_inr is not None and max_entry_fee_inr < 0:
        return {
            "tool_name": "places",
            "mocked": True,
            "status": "error",
            "destination": destination,
            "places": [],
            "error": "max_entry_fee_inr cannot be negative.",
        }

    norm_dest = _normalize_destination(destination)
    settings = get_settings()

    if settings.USE_LIVE_APIS and destination and destination.strip():
        try:
            live_result = _fetch_opentripmap_places(
                destination=destination,
                norm_dest=norm_dest,
                interests=interests,
                max_entry_fee_inr=max_entry_fee_inr,
                exclude_crowded=exclude_crowded,
            )
            if live_result is not None:
                return live_result
        except Exception as exc:
            logger.warning("OpenTripMap lookup failed for '%s', falling back to local catalog: %s", destination, exc)

    if not norm_dest or norm_dest not in _PLACES:
        return {
            "tool_name": "places",
            "mocked": True,
            "provider": "mock_places_catalog",
            "status": "not_found",
            "destination": destination,
            "places": [],
            "message": f"No places found for destination '{destination}'.",
        }

    interest_tokens = [
        tok.strip().lower()
        for tok in (interests or [])
        if isinstance(tok, str) and tok.strip()
    ]

    scored: List[tuple] = []
    for place in _PLACES[norm_dest]:
        if exclude_crowded and place["crowd_level"] == "high":
            continue
        if max_entry_fee_inr is not None and place["entry_fee_inr"] > float(max_entry_fee_inr):
            continue

        match_score = 0
        if interest_tokens:
            haystack = " ".join(
                [place["category"], place["name"], place["description"], *place["tags"]]
            ).lower()
            for token in interest_tokens:
                if token in haystack:
                    match_score += 1
            if match_score == 0:
                continue

        crowd_bonus = 2 if place["crowd_level"] == "low" else (1 if place["crowd_level"] == "medium" else 0)
        scored.append((match_score, crowd_bonus, -place["entry_fee_inr"], place))

    # If interest filter produced 0 results, fall back cleanly to non-crowded/fee-filtered list
    if not scored and interest_tokens:
        for place in _PLACES[norm_dest]:
            if exclude_crowded and place["crowd_level"] == "high":
                continue
            if max_entry_fee_inr is not None and place["entry_fee_inr"] > float(max_entry_fee_inr):
                continue
            crowd_bonus = 2 if place["crowd_level"] == "low" else (1 if place["crowd_level"] == "medium" else 0)
            scored.append((0, crowd_bonus, -place["entry_fee_inr"], place))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    results = [dict(item[3]) for item in scored]

    if not results:
        return {
            "tool_name": "places",
            "mocked": True,
            "provider": "mock_places_catalog",
            "status": "not_found",
            "destination": norm_dest,
            "places": [],
            "message": "No places matched the specified fee/crowd filters.",
        }

    return {
        "tool_name": "places",
        "mocked": True,
        "provider": "mock_places_catalog",
        "status": "ok",
        "destination": norm_dest,
        "places": results,
    }
