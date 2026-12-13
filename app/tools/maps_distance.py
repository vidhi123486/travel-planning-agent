"""Mocked inter-city and intra-city distance and travel-time calculator."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

_LOCATION_ALIASES: Dict[str, str] = {
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "central delhi": "Central Delhi",
    "south delhi": "South Delhi",
    "old delhi": "Old Delhi",
    "manali": "Manali",
    "old manali": "Old Manali",
    "mall road": "Mall Road",
    "mall road manali": "Mall Road",
    "solang": "Solang Valley",
    "solang valley": "Solang Valley",
    "hidimba": "Hidimba Temple",
    "hidimba temple": "Hidimba Temple",
    "hidimba devi temple": "Hidimba Temple",
    "vashisht": "Vashisht",
    "jogini falls": "Jogini Falls",
    "jogini": "Jogini Falls",
    "naggar": "Naggar",
    "sethan": "Sethan Valley",
    "sethan valley": "Sethan Valley",
    "kullu": "Kullu-Bhuntar",
    "bhuntar": "Kullu-Bhuntar",
    "kullu-bhuntar": "Kullu-Bhuntar",
    "kullu bhuntar": "Kullu-Bhuntar",
    "tirthan valley": "Tirthan Valley",
    "jaipur": "Jaipur",
    "amer": "Amer",
    "nahargarh": "Nahargarh",
    "old city jaipur": "Old City",
    "rishikesh": "Rishikesh",
    "tapovan": "Tapovan",
    "laxman jhula": "Laxman Jhula",
    "swarg ashram": "Swarg Ashram",
    "shivpuri": "Shivpuri",
    "goa": "Goa",
    "north goa - anjuna": "Anjuna",
    "anjuna": "Anjuna",
    "panjim - fontainhas": "Fontainhas",
    "fontainhas": "Fontainhas",
    "south goa - palolem": "Palolem",
    "palolem": "Palolem",
    "leh": "Leh-Ladakh",
    "ladakh": "Leh-Ladakh",
    "leh-ladakh": "Leh-Ladakh",
    "leh ladakh": "Leh-Ladakh",
    "changspa": "Changspa",
    "sham valley": "Sham Valley",
    "pangong": "Pangong",
    "munnar": "Munnar",
    "munnar town": "Munnar",
    "pothamedu": "Pothamedu",
    "suryanelli": "Suryanelli",
    "mattupetty": "Mattupetty",
    "udaipur": "Udaipur",
    "lake pichola": "Lake Pichola",
    "fateh sagar": "Fateh Sagar",
    "sajjangarh": "Sajjangarh",
    "mumbai": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "kochi": "Kochi",
    "chandigarh": "Chandigarh",
    "pune": "Pune",
    "hyderabad": "Hyderabad",
    "chennai": "Chennai",
    "kolkata": "Kolkata",
    "ahmedabad": "Ahmedabad",
}

# Representative coordinates (lat, lon) for Haversine fallback
_COORDS: Dict[str, Tuple[float, float]] = {
    "Delhi": (28.6139, 77.2090),
    "Central Delhi": (28.6129, 77.2295),
    "South Delhi": (28.5535, 77.2090),
    "Old Delhi": (28.6507, 77.2334),
    "Manali": (32.2432, 77.1892),
    "Old Manali": (32.2572, 77.1759),
    "Mall Road": (32.2432, 77.1892),
    "Solang Valley": (32.3168, 77.1574),
    "Hidimba Temple": (32.2484, 77.1806),
    "Vashisht": (32.2654, 77.1877),
    "Jogini Falls": (32.2752, 77.1932),
    "Naggar": (32.1146, 77.1645),
    "Sethan Valley": (32.2219, 77.2248),
    "Kullu-Bhuntar": (31.8768, 77.1544),
    "Tirthan Valley": (31.6400, 77.4500),
    "Jaipur": (26.9124, 75.7873),
    "Amer": (26.9855, 75.8513),
    "Nahargarh": (26.9373, 75.8155),
    "Old City": (26.9258, 75.8237),
    "Rishikesh": (30.0869, 78.2676),
    "Tapovan": (30.1306, 78.3239),
    "Laxman Jhula": (30.1264, 78.3292),
    "Swarg Ashram": (30.1195, 78.3095),
    "Shivpuri": (30.1355, 78.3894),
    "Goa": (15.4909, 73.8278),
    "Anjuna": (15.5736, 73.7407),
    "Fontainhas": (15.4968, 73.8315),
    "Palolem": (15.0100, 74.0232),
    "Leh-Ladakh": (34.1526, 77.5771),
    "Changspa": (34.1705, 77.5740),
    "Sham Valley": (34.2367, 77.1520),
    "Pangong": (33.7595, 78.6674),
    "Munnar": (10.0889, 77.0595),
    "Pothamedu": (10.0569, 77.0442),
    "Suryanelli": (10.0793, 77.2216),
    "Mattupetty": (10.1066, 77.1238),
    "Udaipur": (24.5854, 73.7125),
    "Lake Pichola": (24.5720, 73.6790),
    "Fateh Sagar": (24.6004, 73.6744),
    "Sajjangarh": (24.5936, 73.6391),
    "Mumbai": (19.0760, 72.8777),
    "Bengaluru": (12.9716, 77.5946),
    "Kochi": (9.9312, 76.2673),
    "Chandigarh": (30.7333, 76.7794),
    "Pune": (18.5204, 73.8567),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Ahmedabad": (23.0225, 72.5714),
}

# Curated road distances (km, duration_hours, route_notes)
_KNOWN_PAIRS: Dict[Tuple[str, str], Tuple[float, float, str]] = {
    ("Delhi", "Manali"): (530.0, 12.5, "NH-44 via Chandigarh and NH-3 through Mandi-Kullu valley."),
    ("Delhi", "Kullu-Bhuntar"): (480.0, 11.0, "NH-44 to Chandigarh, then Kiratpur-Manali 4-lane highway to Bhuntar."),
    ("Kullu-Bhuntar", "Manali"): (50.0, 1.5, "Scenic Beas River valley road along NH-3."),
    ("Delhi", "Jaipur"): (280.0, 5.0, "Delhi-Mumbai Expressway (NE-4) / NH-48 via Gurugram."),
    ("Delhi", "Rishikesh"): (245.0, 5.5, "Delhi-Meerut Expressway and NH-334 via Haridwar."),
    ("Delhi", "Goa"): (1890.0, 32.0, "Long-haul trans-India road corridor; air or Konkan rail strongly advised."),
    ("Delhi", "Leh-Ladakh"): (995.0, 28.0, "Seasonal summer overland via Manali-Atal Tunnel-Keylong-Sarchu (June-Sept)."),
    ("Delhi", "Munnar"): (2580.0, 44.0, "Long-distance cross-country drive; fly to Kochi (COK) + 3.8h hill drive."),
    ("Kochi", "Munnar"): (115.0, 3.75, "NH-85 Western Ghats ascent past Cheeyappara and Valara waterfalls."),
    ("Mumbai", "Goa"): (585.0, 10.5, "NH-66 coastal highway or Pune-Belagavi-Chorla Ghat route."),
    ("Old Manali", "Solang Valley"): (13.0, 0.45, "Mountain valley road along the Beas upstream past Palchan."),
    ("Old Manali", "Hidimba Temple"): (1.8, 0.15, "Short cedar-forest lane connecting Old Manali and Dungri."),
    ("Mall Road", "Jogini Falls"): (5.5, 0.4, "Drive to Vashisht Temple (4 km) followed by 1.5 km uphill stone trail."),
    ("Old Manali", "Mall Road"): (2.2, 0.15, "Manalsu bridge link into central Manali."),
    ("Vashisht", "Solang Valley"): (11.5, 0.4, "Direct uphill drive past Nehru Kund."),
    ("Mall Road", "Naggar"): (21.0, 0.75, "Left-bank Beas valley road past Apple orchards."),
    ("Mall Road", "Sethan Valley"): (14.5, 0.65, "Winding forest switchbacks ascending above Prini."),
}

_VALID_MODES = {"road", "driving", "bus", "walk", "walking", "train", "flight", "air"}


def _normalize_loc(name: str) -> Optional[str]:
    if not isinstance(name, str):
        return None
    cleaned = name.strip().lower()
    if not cleaned:
        return None
    if cleaned in _LOCATION_ALIASES:
        return _LOCATION_ALIASES[cleaned]
    primary = cleaned.split(",")[0].strip()
    return _LOCATION_ALIASES.get(primary)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def calculate_distance(
    origin: str,
    destination: str,
    mode: str = "road",
) -> Dict[str, Any]:
    """Calculate distance and estimated travel time between cities or intra-city zones."""
    norm_mode = (mode or "road").strip().lower()
    if norm_mode not in _VALID_MODES:
        return {
            "tool_name": "maps_distance",
            "mocked": True,
            "status": "error",
            "origin": origin,
            "destination": destination,
            "mode": norm_mode,
            "distance_km": 0.0,
            "duration_hours": 0.0,
            "route_notes": f"Unsupported mode '{mode}'. Use road, bus, walk, train, or flight.",
        }

    norm_origin = _normalize_loc(origin)
    norm_dest = _normalize_loc(destination)
    if not norm_origin or not norm_dest:
        return {
            "tool_name": "maps_distance",
            "mocked": True,
            "status": "not_found",
            "origin": origin,
            "destination": destination,
            "mode": norm_mode,
            "distance_km": 0.0,
            "duration_hours": 0.0,
            "route_notes": f"Coordinates or route data unavailable for '{origin}' -> '{destination}'.",
        }

    if norm_origin == norm_dest:
        return {
            "tool_name": "maps_distance",
            "mocked": True,
            "status": "ok",
            "origin": norm_origin,
            "destination": norm_dest,
            "mode": norm_mode,
            "distance_km": 0.5,
            "duration_hours": 0.1,
            "route_notes": f"Same local zone ({norm_origin}); short local walk or auto transfer.",
        }

    pair = (norm_origin, norm_dest)
    rev_pair = (norm_dest, norm_origin)

    if norm_mode in ("road", "driving", "bus") and (pair in _KNOWN_PAIRS or rev_pair in _KNOWN_PAIRS):
        dist_km, dur_h, notes = _KNOWN_PAIRS.get(pair) or _KNOWN_PAIRS[rev_pair]
        if norm_mode == "bus":
            dur_h = round(dur_h * 1.15, 2)
        return {
            "tool_name": "maps_distance",
            "mocked": True,
            "status": "ok",
            "origin": norm_origin,
            "destination": norm_dest,
            "mode": norm_mode,
            "distance_km": round(dist_km, 2),
            "duration_hours": round(dur_h, 2),
            "route_notes": notes,
        }

    lat1, lon1 = _COORDS[norm_origin]
    lat2, lon2 = _COORDS[norm_dest]
    straight_km = _haversine_km(lat1, lon1, lat2, lon2)

    if norm_mode in ("flight", "air"):
        dist_km = round(max(straight_km * 1.05, 1.0), 2)
        dur_h = round(dist_km / 650.0 + 0.6, 2)
        notes = f"Estimated direct air corridor between {norm_origin} and {norm_dest}."
    elif norm_mode in ("walk", "walking"):
        dist_km = round(max(straight_km * 1.25, 0.3), 2)
        dur_h = round(dist_km / 4.2, 2)
        notes = f"Estimated pedestrian path distance between {norm_origin} and {norm_dest}."
    elif norm_mode == "train":
        dist_km = round(max(straight_km * 1.22, 1.0), 2)
        dur_h = round(dist_km / 65.0, 2)
        notes = f"Estimated rail corridor distance between {norm_origin} and {norm_dest}."
    else:
        tortuosity = 1.38 if straight_km < 60 else 1.28
        dist_km = round(max(straight_km * tortuosity, 0.8), 2)
        avg_speed = 28.0 if straight_km < 40 else 48.0
        dur_h = round(dist_km / avg_speed, 2)
        notes = f"Haversine-derived road estimate between {norm_origin} and {norm_dest}."

    return {
        "tool_name": "maps_distance",
        "mocked": True,
        "status": "ok",
        "origin": norm_origin,
        "destination": norm_dest,
        "mode": norm_mode,
        "distance_km": dist_km,
        "duration_hours": dur_h,
        "route_notes": notes,
    }
