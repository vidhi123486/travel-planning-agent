"""Mocked hotel and accommodation search tool."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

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

_TYPE_ALIASES: Dict[str, str] = {
    "hostel": "hostel",
    "hostels": "hostel",
    "backpacker hostel": "hostel",
    "dorm": "hostel",
    "budget": "budget hotel",
    "budget hotel": "budget hotel",
    "budget hotels": "budget hotel",
    "budget stay": "budget hotel",
    "guesthouse": "budget hotel",
    "homestay": "budget hotel",
    "boutique": "boutique",
    "boutique hotel": "boutique",
    "heritage": "boutique",
    "resort": "resort",
    "eco-resort": "resort",
    "luxury": "resort",
    "luxury resort": "resort",
}


def _normalize_city(city: str) -> Optional[str]:
    if not isinstance(city, str):
        return None
    cleaned = city.strip().lower()
    if not cleaned:
        return None
    if cleaned in _CITY_ALIASES:
        return _CITY_ALIASES[cleaned]
    primary = cleaned.split(",")[0].strip()
    return _CITY_ALIASES.get(primary)


def _normalize_type(acc_type: Optional[str]) -> Optional[str]:
    if not isinstance(acc_type, str) or not acc_type.strip():
        return None
    cleaned = acc_type.strip().lower()
    return _TYPE_ALIASES.get(cleaned, cleaned)


def _hotel(
    hotel_id: str,
    name: str,
    city: str,
    zone: str,
    acc_type: str,
    price_per_night_inr: float,
    rating: float,
    amenities: List[str],
) -> Dict[str, Any]:
    return {
        "id": hotel_id,
        "name": name,
        "city": city,
        "zone": zone,
        "type": acc_type,
        "price_per_night_inr": float(price_per_night_inr),
        "rating": float(rating),
        "amenities": amenities,
    }


_HOTELS: Dict[str, List[Dict[str, Any]]] = {
    "Manali": [
        _hotel("ht_man_1", "Zostel Old Manali", "Manali", "Old Manali", "hostel", 750.0, 4.5, ["Wi-Fi", "Mountain View Cafe", "Common Lounge", "Heater"]),
        _hotel("ht_man_2", "The Hosteller Manali", "Manali", "Old Manali", "hostel", 680.0, 4.4, ["Wi-Fi", "Bonfire", "Co-working Area", "Lockers"]),
        _hotel("ht_man_3", "Hotel Snow Crest Inn", "Manali", "Mall Road", "budget hotel", 1650.0, 4.2, ["Wi-Fi", "Hot Water", "Room Heater", "Breakfast Available"]),
        _hotel("ht_man_4", "Himalayan Pine Guest House", "Manali", "Vashisht", "budget hotel", 1450.0, 4.3, ["Hot Spring Access", "Balcony", "Wi-Fi", "Veg Kitchen"]),
        _hotel("ht_man_5", "Johnson's Boutique Orchard", "Manali", "Mall Road", "boutique", 3600.0, 4.6, ["Apple Orchard", "Cafe", "Heated Rooms", "Parking"]),
        _hotel("ht_man_6", "Solang Valley Riverside Resort", "Manali", "Solang Valley", "resort", 6200.0, 4.7, ["River View", "Spa", "Ski Gear Desk", "Breakfast Included"]),
    ],
    "Kullu-Bhuntar": [
        _hotel("ht_kuu_1", "Tirthan Backpackers Nest", "Kullu-Bhuntar", "Bhuntar", "hostel", 650.0, 4.3, ["Wi-Fi", "River Deck", "Cafe"]),
        _hotel("ht_kuu_2", "Beas Valley Stay", "Kullu-Bhuntar", "Kullu Town", "budget hotel", 1500.0, 4.1, ["Wi-Fi", "Parking", "Hot Water", "Airport Shuttle"]),
        _hotel("ht_kuu_3", "Apple Country Boutique", "Kullu-Bhuntar", "Naggar Road", "boutique", 3200.0, 4.5, ["Valley View", "Orchard Walk", "Home-cooked Veg Meals"]),
        _hotel("ht_kuu_4", "Himalayan Trout & Pine Resort", "Kullu-Bhuntar", "Tirthan Valley", "resort", 5400.0, 4.6, ["Riverfront", "Bonfire", "Guided Treks", "Breakfast"]),
    ],
    "Delhi": [
        _hotel("ht_del_1", "Zostel Delhi Paharganj", "Delhi", "Central Delhi", "hostel", 720.0, 4.3, ["AC", "Wi-Fi", "Rooftop Cafe", "Metro Access"]),
        _hotel("ht_del_2", "Bloomrooms @ New Delhi Railway Station", "Delhi", "Central Delhi", "budget hotel", 1950.0, 4.4, ["AC", "Wi-Fi", "24h Reception", "Cafe"]),
        _hotel("ht_del_3", "Haveli Hauz Khas Boutique", "Delhi", "South Delhi", "boutique", 3900.0, 4.6, ["AC", "Breakfast", "Park View", "Wi-Fi"]),
        _hotel("ht_del_4", "The Roseate Aerocity", "Delhi", "Aerocity", "resort", 8500.0, 4.8, ["Pool", "Spa", "Airport Shuttle", "Fine Dining"]),
    ],
    "Jaipur": [
        _hotel("ht_jai_1", "Moustache Hostel Jaipur", "Jaipur", "MI Road", "hostel", 620.0, 4.5, ["AC", "Rooftop", "Wi-Fi", "City Tours"]),
        _hotel("ht_jai_2", "Hotel Pearl Palace", "Jaipur", "Hathroi Fort", "budget hotel", 1750.0, 4.4, ["AC", "Rooftop Peacock Restaurant", "Wi-Fi"]),
        _hotel("ht_jai_3", "Dera Mandawa Heritage Boutique", "Jaipur", "Old City", "boutique", 3800.0, 4.7, ["Courtyard", "Heritage Architecture", "Breakfast"]),
        _hotel("ht_jai_4", "Amer Bagh Palace Resort", "Jaipur", "Amer Road", "resort", 6800.0, 4.7, ["Pool", "Garden", "Spa", "Folk Evenings"]),
    ],
    "Rishikesh": [
        _hotel("ht_rsk_1", "The Hosteller Rishikesh Tapovan", "Rishikesh", "Tapovan", "hostel", 580.0, 4.5, ["Wi-Fi", "Yoga Deck", "Cafe", "AC"]),
        _hotel("ht_rsk_2", "Ganga Kinare Budget Inn", "Rishikesh", "Laxman Jhula", "budget hotel", 1550.0, 4.2, ["Wi-Fi", "Veg Cafe", "Ghat Access"]),
        _hotel("ht_rsk_3", "Aloha Boutique Ganges", "Rishikesh", "Tapovan", "boutique", 4100.0, 4.6, ["River View", "Infinity Pool", "Sattvic Dining"]),
        _hotel("ht_rsk_4", "Ananda Himalayan Retreat Resort", "Rishikesh", "Narendra Nagar", "resort", 8900.0, 4.8, ["Ayurveda Spa", "Yoga", "Forest Trails", "All Meals"]),
    ],
    "Goa": [
        _hotel("ht_goa_1", "Old Quarter Hostel Anjuna", "Goa", "North Goa - Anjuna", "hostel", 780.0, 4.4, ["AC", "Wi-Fi", "Scooter Rental", "Common Bar"]),
        _hotel("ht_goa_2", "Palolem Beach Budget Huts", "Goa", "South Goa - Palolem", "budget hotel", 1850.0, 4.3, ["Beach Access", "Wi-Fi", "AC", "Breakfast"]),
        _hotel("ht_goa_3", "Casa Fontainhas Boutique", "Goa", "Panjim - Fontainhas", "boutique", 3950.0, 4.7, ["Portuguese Heritage", "AC", "Courtyard Cafe"]),
        _hotel("ht_goa_4", "Benaulim Sands Resort", "Goa", "South Goa - Benaulim", "resort", 7200.0, 4.7, ["Private Beach", "Pool", "Spa", "Breakfast"]),
    ],
    "Leh-Ladakh": [
        _hotel("ht_leh_1", "Zostel Leh", "Leh-Ladakh", "Karzoo", "hostel", 850.0, 4.5, ["Oxygen Support", "Hot Water", "Mountain View", "Cafe"]),
        _hotel("ht_leh_2", "Ladakh Eco Budget Homestay", "Leh-Ladakh", "Changspa", "budget hotel", 1800.0, 4.4, ["Organic Garden", "Solar Heating", "Home Veg Meals"]),
        _hotel("ht_leh_3", "Nimmu House Boutique", "Leh-Ladakh", "Sham Valley", "boutique", 4600.0, 4.7, ["Heritage Mansion", "Apricot Orchard", "Local Cuisine"]),
        _hotel("ht_leh_4", "Grand Dragon Ladakh Resort", "Leh-Ladakh", "Old Road Leh", "resort", 8400.0, 4.8, ["Central Heating", "Oxygen Lounge", "Fine Dining"]),
    ],
    "Munnar": [
        _hotel("ht_mun_1", "Zostel Munnar Pothamedu", "Munnar", "Pothamedu", "hostel", 720.0, 4.5, ["Tea Estate View", "Wi-Fi", "Bonfire", "Cafe"]),
        _hotel("ht_mun_2", "Misty Tea Hills Budget Inn", "Munnar", "Munnar Town", "budget hotel", 1600.0, 4.3, ["Wi-Fi", "Valley View", "Breakfast", "Parking"]),
        _hotel("ht_mun_3", "Windermere Estate Boutique", "Munnar", "Pothamedu", "boutique", 4400.0, 4.8, ["Cardamom Plantation", "Nature Walks", "Breakfast"]),
        _hotel("ht_mun_4", "Fragrant Nature Tea Resort", "Munnar", "Chithirapuram", "resort", 6900.0, 4.7, ["Spa", "Hilltop Views", "Tea Tasting", "Pool"]),
    ],
    "Udaipur": [
        _hotel("ht_udr_1", "Zostel Udaipur", "Udaipur", "Old City", "hostel", 750.0, 4.6, ["Lake View Rooftop", "Wi-Fi", "Cafe", "Walking Tours"]),
        _hotel("ht_udr_2", "Lal Ghat Lakeview Budget Haveli", "Udaipur", "Lake Pichola", "budget hotel", 1650.0, 4.4, ["Lake View", "AC", "Breakfast", "Wi-Fi"]),
        _hotel("ht_udr_3", "Jagat Niwas Palace Boutique", "Udaipur", "Lake Pichola", "boutique", 4800.0, 4.8, ["Heritage Courtyard", "Lakefront Dining", "Breakfast"]),
        _hotel("ht_udr_4", "Fateh Prakash Lakeside Resort", "Udaipur", "Old City", "resort", 9200.0, 4.9, ["Royal Heritage", "Pool", "Palace Views", "Spa"]),
    ],
}


def search_hotels(
    city: str,
    check_in: Optional[str] = None,
    nights: int = 1,
    max_price_per_night: Optional[float] = None,
    accommodation_type: Optional[str] = None,
    min_rating: float = 0.0,
    currency: str = "INR",
) -> Dict[str, Any]:
    """Search mocked hotels/hostels/boutique stays/resorts in a destination city."""
    norm_currency = (currency or "INR").strip().upper()
    if norm_currency != "INR":
        return {
            "tool_name": "hotel_search",
            "mocked": True,
            "status": "error",
            "city": city,
            "nights": nights,
            "currency": norm_currency,
            "options": [],
            "error": f"Unsupported currency: {norm_currency}. Only INR is supported.",
        }

    if nights <= 0 or min_rating < 0 or (max_price_per_night is not None and max_price_per_night < 0):
        return {
            "tool_name": "hotel_search",
            "mocked": True,
            "status": "error",
            "city": city,
            "nights": nights,
            "currency": norm_currency,
            "options": [],
            "error": "nights must be >= 1, min_rating >= 0, and max_price_per_night >= 0.",
        }

    norm_city = _normalize_city(city)
    if not norm_city or norm_city not in _HOTELS:
        return {
            "tool_name": "hotel_search",
            "mocked": True,
            "status": "not_found",
            "city": city,
            "nights": nights,
            "currency": norm_currency,
            "options": [],
            "message": f"No accommodations found for city '{city}'.",
        }

    norm_type = _normalize_type(accommodation_type)
    results: List[Dict[str, Any]] = []

    for item in _HOTELS[norm_city]:
        if norm_type and item["type"].lower() != norm_type:
            continue
        if item["rating"] < float(min_rating):
            continue

        price_per_night = item["price_per_night_inr"]

        if max_price_per_night is not None and price_per_night > float(max_price_per_night):
            continue

        total_price = round(price_per_night * int(nights), 2)
        enriched = dict(item)
        enriched["price_per_night"] = price_per_night
        enriched["total_price"] = total_price
        enriched["currency"] = norm_currency
        if check_in:
            enriched["check_in"] = check_in
        results.append(enriched)

    results.sort(key=lambda h: (h["price_per_night_inr"], -h["rating"]))

    if not results:
        return {
            "tool_name": "hotel_search",
            "mocked": True,
            "status": "not_found",
            "city": norm_city,
            "nights": nights,
            "currency": norm_currency,
            "options": [],
            "message": "No accommodations matched the requested filters.",
        }

    return {
        "tool_name": "hotel_search",
        "mocked": True,
        "status": "ok",
        "city": norm_city,
        "nights": nights,
        "currency": norm_currency,
        "options": results,
    }
