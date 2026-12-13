"""Mocked transport search tool (flights, overnight Volvo buses, trains, and transfers)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

_CITY_ALIASES: Dict[str, str] = {
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "del": "Delhi",
    "manali": "Manali",
    "old manali": "Manali",
    "kullu": "Kullu-Bhuntar",
    "bhuntar": "Kullu-Bhuntar",
    "kullu-bhuntar": "Kullu-Bhuntar",
    "kullu bhuntar": "Kullu-Bhuntar",
    "kuu": "Kullu-Bhuntar",
    "jaipur": "Jaipur",
    "jai": "Jaipur",
    "rishikesh": "Rishikesh",
    "goa": "Goa",
    "panaji": "Goa",
    "goi": "Goa",
    "leh": "Leh-Ladakh",
    "ladakh": "Leh-Ladakh",
    "leh-ladakh": "Leh-Ladakh",
    "leh ladakh": "Leh-Ladakh",
    "ixl": "Leh-Ladakh",
    "munnar": "Munnar",
    "udaipur": "Udaipur",
    "udr": "Udaipur",
    "mumbai": "Mumbai",
    "bom": "Mumbai",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "blr": "Bengaluru",
    "kochi": "Kochi",
    "cochin": "Kochi",
    "cok": "Kochi",
    "chandigarh": "Chandigarh",
    "ixc": "Chandigarh",
    "pune": "Pune",
    "pnq": "Pune",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "chennai": "Chennai",
    "maa": "Chennai",
    "kolkata": "Kolkata",
    "ccu": "Kolkata",
    "ahmedabad": "Ahmedabad",
    "amd": "Ahmedabad",
}


def _normalize_city(name: str) -> Optional[str]:
    """Normalize a city/hub name to canonical display name."""
    if not isinstance(name, str):
        return None
    cleaned = name.strip().lower()
    if not cleaned:
        return None
    if cleaned in _CITY_ALIASES:
        return _CITY_ALIASES[cleaned]
    # Handle strings like "Manali, Himachal Pradesh"
    primary = cleaned.split(",")[0].strip()
    if primary in _CITY_ALIASES:
        return _CITY_ALIASES[primary]
    return None


def _opt(
    opt_id: str,
    mode: str,
    carrier: str,
    route: str,
    departure_time: str,
    arrival_time: str,
    duration_hours: float,
    price_inr: float,
    notes: str,
) -> Dict[str, Any]:
    return {
        "id": opt_id,
        "mode": mode,
        "carrier": carrier,
        "route": route,
        "departure_time": departure_time,
        "arrival_time": arrival_time,
        "duration_hours": duration_hours,
        "price_inr": float(price_inr),
        "notes": notes,
    }


_ROUTES: Dict[Tuple[str, str], List[Dict[str, Any]]] = {
    ("Delhi", "Manali"): [
        _opt(
            "tr_del_man_bus_1",
            "bus",
            "HRTC Himsuta Volvo AC",
            "Delhi ISBT Kashmiri Gate -> Manali Volvo Stand",
            "20:30",
            "09:00 (+1)",
            12.5,
            1450.0,
            "Government-operated overnight Volvo AC Semi-Sleeper via Chandigarh-Mandi.",
        ),
        _opt(
            "tr_del_man_bus_2",
            "bus",
            "Zingbus Plus Volvo 9600 AC",
            "Delhi Majnu Ka Tila -> Manali Private Volvo Stand",
            "21:00",
            "09:30 (+1)",
            12.5,
            1299.0,
            "Overnight Volvo AC Semi-Sleeper with water bottle, blanket, and live tracking.",
        ),
        _opt(
            "tr_del_man_bus_3",
            "bus",
            "Laxmi Holidays Volvo AC",
            "Delhi R.K. Ashram -> Manali Mall Road",
            "19:45",
            "08:15 (+1)",
            12.5,
            1620.0,
            "Overnight Volvo AC Semi-Sleeper; peak weekend departure.",
        ),
        _opt(
            "tr_del_man_flt_1",
            "flight",
            "Alliance Air (9I-805) + Cab",
            "Delhi (DEL) -> Kullu-Bhuntar (KUU) + 50 km road transfer to Manali",
            "07:10",
            "10:15",
            3.0,
            5650.0,
            "1.5h direct flight to Kullu-Bhuntar (KUU) plus ~1.5h valley cab transfer to Manali.",
        ),
        _opt(
            "tr_del_man_flt_2",
            "flight",
            "IndiGo / Alliance Air + Cab",
            "Delhi (DEL) -> Kullu-Bhuntar (KUU) + Shared Cab to Manali",
            "11:20",
            "14:25",
            3.0,
            6400.0,
            "1.5h mountain flight (weather-dependent) plus 1.5h Beas valley road transfer.",
        ),
    ],
    ("Delhi", "Kullu-Bhuntar"): [
        _opt(
            "tr_del_kuu_bus_1",
            "bus",
            "HRTC Himsuta Volvo AC",
            "Delhi ISBT Kashmiri Gate -> Bhuntar / Kullu",
            "20:30",
            "07:45 (+1)",
            11.25,
            1350.0,
            "Overnight Volvo AC Semi-Sleeper stopping at Bhuntar and Kullu Bus Stand.",
        ),
        _opt(
            "tr_del_kuu_flt_1",
            "flight",
            "Alliance Air (9I-805)",
            "Delhi (DEL) -> Kullu-Bhuntar (KUU)",
            "07:10",
            "08:40",
            1.5,
            5250.0,
            "Direct ATR-72 mountain flight into Bhuntar Airport (KUU).",
        ),
        _opt(
            "tr_del_kuu_flt_2",
            "flight",
            "Alliance Air (9I-809)",
            "Delhi (DEL) -> Kullu-Bhuntar (KUU)",
            "12:15",
            "13:45",
            1.5,
            6100.0,
            "Afternoon direct flight; subject to Himalayan valley visibility.",
        ),
    ],
    ("Kullu-Bhuntar", "Manali"): [
        _opt(
            "tr_kuu_man_bus_1",
            "bus",
            "HRTC Ordinary / Deluxe Bus",
            "Bhuntar -> Kullu -> Manali",
            "09:00",
            "10:45",
            1.75,
            120.0,
            "Frequent local highway buses along the Beas River.",
        ),
        _opt(
            "tr_kuu_man_cab_1",
            "cab",
            "Himachal Taxi Union Sedan",
            "Kullu-Bhuntar Airport (KUU) -> Manali",
            "Flexible",
            "+1.5h",
            1.5,
            1650.0,
            "Private airport pickup directly to Old Manali or Mall Road.",
        ),
    ],
    ("Delhi", "Jaipur"): [
        _opt(
            "tr_del_jai_trn_1",
            "train",
            "Vande Bharat Express (20978)",
            "Delhi Cantt (DEC) -> Jaipur Junction (JP)",
            "18:40",
            "22:15",
            3.6,
            950.0,
            "AC Chair Car high-speed rail connection.",
        ),
        _opt(
            "tr_del_jai_trn_2",
            "train",
            "Ajmer Shatabdi Express (12015)",
            "New Delhi (NDLS) -> Jaipur Junction (JP)",
            "06:10",
            "10:35",
            4.4,
            880.0,
            "Morning Shatabdi AC Chair Car including onboard breakfast.",
        ),
        _opt(
            "tr_del_jai_bus_1",
            "bus",
            "RSRTC Volvo AC Goldline",
            "Delhi Bikaner House -> Jaipur Sindhi Camp",
            "07:00",
            "12:30",
            5.5,
            790.0,
            "Expressway AC Volvo via Delhi-Mumbai Expressway.",
        ),
        _opt(
            "tr_del_jai_flt_1",
            "flight",
            "IndiGo (6E-2104)",
            "Delhi (DEL) -> Jaipur (JAI)",
            "09:15",
            "10:15",
            1.0,
            3450.0,
            "Short domestic hop; rail is usually faster door-to-door.",
        ),
    ],
    ("Delhi", "Rishikesh"): [
        _opt(
            "tr_del_rsk_bus_1",
            "bus",
            "UTC Volvo AC",
            "Delhi ISBT Kashmiri Gate -> Rishikesh Nepali Farm / Bus Stand",
            "22:30",
            "04:30 (+1)",
            6.0,
            720.0,
            "Overnight AC Volvo via Meerut-Roorkee-Haridwar.",
        ),
        _opt(
            "tr_del_rsk_trn_1",
            "train",
            "Dehradun Shatabdi (12017) + Auto",
            "New Delhi (NDLS) -> Haridwar (HW) -> Rishikesh",
            "06:45",
            "12:15",
            5.5,
            840.0,
            "Fast morning train to Haridwar followed by 45-min shared auto/cab to Tapovan.",
        ),
        _opt(
            "tr_del_rsk_flt_1",
            "flight",
            "IndiGo (6E-2135) + Cab",
            "Delhi (DEL) -> Dehradun Jolly Grant (DED) -> Rishikesh",
            "08:30",
            "10:20",
            1.8,
            3950.0,
            "50-min flight to DED plus 35-min transfer to Rishikesh.",
        ),
    ],
    ("Delhi", "Goa"): [
        _opt(
            "tr_del_goa_flt_1",
            "flight",
            "IndiGo (6E-6211)",
            "Delhi (DEL) -> Goa Manohar (GOX)",
            "06:20",
            "08:55",
            2.6,
            4950.0,
            "Non-stop morning flight to North Goa (Mopa).",
        ),
        _opt(
            "tr_del_goa_flt_2",
            "flight",
            "Air India (AI-885)",
            "Delhi (DEL) -> Goa Dabolim (GOI)",
            "13:10",
            "15:50",
            2.7,
            5600.0,
            "Direct flight to Central/South Goa Dabolim Airport.",
        ),
        _opt(
            "tr_del_goa_trn_1",
            "train",
            "Goa Express (12780) 3AC",
            "Hazrat Nizamuddin (NZM) -> Madgaon (MAO)",
            "15:15",
            "05:40 (+2)",
            38.4,
            2150.0,
            "Long-distance 3-tier AC sleeper rail across the Konkan route.",
        ),
    ],
    ("Mumbai", "Goa"): [
        _opt(
            "tr_bom_goa_trn_1",
            "train",
            "Tejas Express (22119)",
            "Mumbai CSMT -> Madgaon (MAO)",
            "05:50",
            "14:25",
            8.6,
            1450.0,
            "Scenic Konkan Railway coastal daylight train.",
        ),
        _opt(
            "tr_bom_goa_bus_1",
            "bus",
            "IntrCity SmartBus AC Sleeper",
            "Mumbai Borivali -> Panaji / Mapusa",
            "20:00",
            "08:00 (+1)",
            12.0,
            1250.0,
            "Overnight AC sleeper coach.",
        ),
        _opt(
            "tr_bom_goa_flt_1",
            "flight",
            "Akasa Air (QP-1102)",
            "Mumbai (BOM) -> Goa (GOX)",
            "09:40",
            "10:55",
            1.25,
            3400.0,
            "Direct 75-minute flight.",
        ),
    ],
    ("Delhi", "Leh-Ladakh"): [
        _opt(
            "tr_del_leh_flt_1",
            "flight",
            "IndiGo (6E-2094)",
            "Delhi (DEL) -> Leh Kushok Bakula Rimpochee (IXL)",
            "06:15",
            "07:45",
            1.5,
            5850.0,
            "Early morning Himalayan flight (best window views & lower turbulence).",
        ),
        _opt(
            "tr_del_leh_flt_2",
            "flight",
            "Air India (AI-445)",
            "Delhi (DEL) -> Leh (IXL)",
            "08:10",
            "09:45",
            1.6,
            6650.0,
            "Direct morning service with 15 kg checked baggage.",
        ),
        _opt(
            "tr_del_leh_bus_1",
            "bus",
            "HRTC Semi-Deluxe + Shared Tempo (via Manali)",
            "Delhi -> Manali -> Keylong -> Leh (2-day overland)",
            "20:30",
            "18:00 (+2)",
            36.0,
            3200.0,
            "Seasonal summer overland route (June-Sept only) with night halt at Keylong/Jispa.",
        ),
    ],
    ("Delhi", "Munnar"): [
        _opt(
            "tr_del_mun_flt_1",
            "flight",
            "IndiGo (6E-6052) + KSRTC / Shared Cab",
            "Delhi (DEL) -> Kochi (COK) + 110 km hill transfer to Munnar",
            "06:30",
            "13:30",
            7.0,
            5900.0,
            "3.2h flight to Kochi plus 3.8h scenic drive through Cheeyappara waterfalls.",
        ),
        _opt(
            "tr_del_mun_flt_2",
            "flight",
            "Air India Express + Private Cab",
            "Delhi (DEL) -> Kochi (COK) -> Munnar",
            "10:15",
            "17:15",
            7.0,
            7200.0,
            "Direct flight to Kochi with private hillside cab transfer.",
        ),
        _opt(
            "tr_del_mun_trn_1",
            "train",
            "Kerala Express (12626) 3AC + Bus",
            "New Delhi (NDLS) -> Aluva (AWY) -> Munnar",
            "20:10",
            "10:30 (+2)",
            48.0,
            2650.0,
            "Budget rail option to Aluva plus 3.5h KSRTC mountain bus to Munnar.",
        ),
    ],
    ("Bengaluru", "Munnar"): [
        _opt(
            "tr_blr_mun_bus_1",
            "bus",
            "KSRTC Airavat Club Class",
            "Bengaluru Shantinagar -> Munnar",
            "21:15",
            "08:30 (+1)",
            11.25,
            1150.0,
            "Overnight AC Volvo sleeper/semi-sleeper direct to Munnar.",
        ),
        _opt(
            "tr_blr_mun_flt_1",
            "flight",
            "IndiGo + Cab",
            "Bengaluru (BLR) -> Kochi (COK) -> Munnar",
            "07:45",
            "12:45",
            5.0,
            4100.0,
            "1h15m flight to Kochi + 3h45m drive.",
        ),
    ],
    ("Kochi", "Munnar"): [
        _opt(
            "tr_cok_mun_bus_1",
            "bus",
            "KSRTC Super Fast / Swift",
            "Kochi / Aluva -> Munnar Bus Stand",
            "07:30",
            "11:30",
            4.0,
            220.0,
            "Budget state bus winding up Western Ghats tea estates.",
        ),
        _opt(
            "tr_cok_mun_cab_1",
            "cab",
            "Kerala Tourism Etios Cab",
            "Kochi Airport (COK) -> Munnar",
            "Flexible",
            "+3.75h",
            3.75,
            2800.0,
            "Private cab with stops at Valara and Cheeyappara waterfalls.",
        ),
    ],
    ("Delhi", "Udaipur"): [
        _opt(
            "tr_del_udr_bus_1",
            "bus",
            "RSRTC / Zingbus AC Sleeper",
            "Delhi -> Udaipur (Udiapole)",
            "20:00",
            "08:00 (+1)",
            12.0,
            1250.0,
            "Overnight AC sleeper coach via NH-48 and Jaipur bypass.",
        ),
        _opt(
            "tr_del_udr_trn_1",
            "train",
            "Mewar Express (12963) 3AC",
            "Hazrat Nizamuddin (NZM) -> Udaipur City (UDZ)",
            "18:25",
            "07:15 (+1)",
            12.8,
            1150.0,
            "Popular overnight rail link arriving right near Old City & Lake Pichola.",
        ),
        _opt(
            "tr_del_udr_flt_1",
            "flight",
            "IndiGo (6E-5064)",
            "Delhi (DEL) -> Udaipur (UDR)",
            "09:40",
            "11:05",
            1.4,
            4650.0,
            "Direct morning flight to Maharana Pratap Airport (45 min cab to Lake Pichola).",
        ),
    ],
    ("Pune", "Udaipur"): [
        _opt(
            "tr_pnq_udr_bus_1",
            "bus",
            "VRL / Zingbus AC Sleeper",
            "Pune (Wakad / Swargate) -> Udaipur (Udiapole)",
            "18:30",
            "10:30 (+1)",
            16.0,
            1650.0,
            "Overnight AC sleeper coach via Mumbai-Ahmedabad NH-48.",
        ),
        _opt(
            "tr_pnq_udr_trn_1",
            "train",
            "Pune-Udaipur / Chetak Express (via Vadodara)",
            "Pune Jn (PUNE) -> Udaipur City (UDZ)",
            "16:15",
            "10:45 (+1)",
            18.5,
            1480.0,
            "3AC overnight rail connection to Udaipur City Station.",
        ),
        _opt(
            "tr_pnq_udr_flt_1",
            "flight",
            "IndiGo / Air India Express",
            "Pune (PNQ) -> Udaipur (UDR)",
            "10:25",
            "11:55",
            1.5,
            4850.0,
            "1.5h flight to Maharana Pratap Airport plus 45 min cab to Lake Pichola.",
        ),
    ],
}


def _build_reverse_options(
    origin: str,
    destination: str,
    forward_options: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    reversed_opts: List[Dict[str, Any]] = []
    for idx, opt in enumerate(forward_options, start=1):
        reversed_opts.append(
            {
                "id": f"{opt['id']}_rev_{idx}",
                "mode": opt["mode"],
                "carrier": opt["carrier"],
                "route": f"{origin} -> {destination}",
                "departure_time": "19:30" if opt["mode"] == "bus" else "11:00",
                "arrival_time": "08:00 (+1)" if opt["mode"] == "bus" else "13:30",
                "duration_hours": opt["duration_hours"],
                "price_inr": opt["price_inr"],
                "notes": f"Return service on {origin} -> {destination} corridor. {opt['notes']}",
            }
        )
    return reversed_opts


def _synthesize_known_corridor(origin: str, destination: str) -> List[Dict[str, Any]]:
    """Provide realistic multi-modal fallback options between two recognized cities."""
    return [
        _opt(
            f"tr_{origin[:3].lower()}_{destination[:3].lower()}_bus_1",
            "bus",
            "Intercity AC Volvo Sleeper",
            f"{origin} -> {destination}",
            "20:00",
            "08:30 (+1)",
            12.5,
            1450.0,
            "Connecting intercity overnight AC coach service.",
        ),
        _opt(
            f"tr_{origin[:3].lower()}_{destination[:3].lower()}_trn_1",
            "train",
            "Indian Railways 3AC Express",
            f"{origin} -> {destination}",
            "17:30",
            "07:00 (+1)",
            13.5,
            1350.0,
            "Reserved 3-tier AC rail service (via nearest railhead if hill station).",
        ),
        _opt(
            f"tr_{origin[:3].lower()}_{destination[:3].lower()}_flt_1",
            "flight",
            "IndiGo / Air India Regional",
            f"{origin} -> {destination} (nearest airport + transfer)",
            "09:15",
            "12:15",
            3.0,
            5500.0,
            "Fastest air connection with last-mile transfer.",
        ),
    ]


def search_transport(
    origin: str,
    destination: str,
    travel_date: Optional[str] = None,
    mode: Optional[str] = None,
    max_price_inr: Optional[float] = None,
    currency: str = "INR",
) -> Dict[str, Any]:
    """Search realistic mocked transport options (buses, trains, flights, cabs)."""
    norm_currency = (currency or "INR").strip().upper()
    if norm_currency != "INR":
        return {
            "tool_name": "flight_search",
            "mocked": True,
            "status": "error",
            "origin": origin,
            "destination": destination,
            "currency": norm_currency,
            "options": [],
            "error": f"Unsupported currency: {norm_currency}. Only INR is supported.",
        }

    if max_price_inr is not None and max_price_inr < 0:
        return {
            "tool_name": "flight_search",
            "mocked": True,
            "status": "error",
            "origin": origin,
            "destination": destination,
            "currency": norm_currency,
            "options": [],
            "error": "max_price_inr cannot be negative.",
        }

    norm_origin = _normalize_city(origin)
    norm_dest = _normalize_city(destination)

    if not norm_origin or not norm_dest:
        return {
            "tool_name": "flight_search",
            "mocked": True,
            "status": "not_found",
            "origin": origin,
            "destination": destination,
            "currency": norm_currency,
            "options": [],
            "message": f"No transport data found for corridor '{origin}' -> '{destination}'.",
        }

    if norm_origin == norm_dest:
        return {
            "tool_name": "flight_search",
            "mocked": True,
            "status": "not_found",
            "origin": norm_origin,
            "destination": norm_dest,
            "currency": norm_currency,
            "options": [],
            "message": "Origin and destination are the same city; use intra-city distance/local transit.",
        }

    if (norm_origin, norm_dest) in _ROUTES:
        raw_options = [dict(o) for o in _ROUTES[(norm_origin, norm_dest)]]
    elif (norm_dest, norm_origin) in _ROUTES:
        raw_options = _build_reverse_options(
            norm_origin, norm_dest, _ROUTES[(norm_dest, norm_origin)]
        )
    else:
        raw_options = _synthesize_known_corridor(norm_origin, norm_dest)

    norm_mode = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None
    mode_aliases = {
        "volvo": "bus",
        "coach": "bus",
        "rail": "train",
        "air": "flight",
        "plane": "flight",
        "taxi": "cab",
    }
    if norm_mode:
        norm_mode = mode_aliases.get(norm_mode, norm_mode)

    filtered: List[Dict[str, Any]] = []
    for opt in raw_options:
        if norm_mode and opt["mode"].lower() != norm_mode:
            continue
        if max_price_inr is not None and opt["price_inr"] > float(max_price_inr):
            continue

        enriched = dict(opt)
        enriched["price"] = opt["price_inr"]
        enriched["currency"] = norm_currency
        if travel_date:
            enriched["travel_date"] = travel_date
        filtered.append(enriched)

    filtered.sort(key=lambda item: item["price_inr"])

    if not filtered:
        return {
            "tool_name": "flight_search",
            "mocked": True,
            "status": "not_found",
            "origin": norm_origin,
            "destination": norm_dest,
            "currency": norm_currency,
            "options": [],
            "message": "No transport options matched the specified mode/price filters.",
        }

    return {
        "tool_name": "flight_search",
        "mocked": True,
        "status": "ok",
        "origin": norm_origin,
        "destination": norm_dest,
        "currency": norm_currency,
        "options": filtered,
    }


search_flights = search_transport
