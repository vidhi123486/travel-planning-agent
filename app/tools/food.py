"""Mocked food & restaurant recommendation tool with dietary filtering."""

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

_DIETARY_ALIASES: Dict[str, str] = {
    "veg": "vegetarian",
    "pure veg": "vegetarian",
    "pure-veg": "vegetarian",
    "vegetarian": "vegetarian",
    "vegan": "vegan",
    "plant-based": "vegan",
    "jain": "jain",
    "no onion no garlic": "jain",
    "gluten free": "gluten-free",
    "gluten-free": "gluten-free",
    "gf": "gluten-free",
    "non-veg": "non-vegetarian",
    "non veg": "non-vegetarian",
    "non-vegetarian": "non-vegetarian",
    "non vegetarian": "non-vegetarian",
}

_TIER_ALIASES: Dict[str, str] = {
    "low": "budget",
    "budget": "budget",
    "cheap": "budget",
    "mid": "moderate",
    "medium": "moderate",
    "moderate": "moderate",
    "mid-range": "moderate",
    "high": "upscale",
    "luxury": "upscale",
    "premium": "upscale",
    "upscale": "upscale",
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


_CANONICAL_DIETS = {"vegetarian", "non-vegetarian", "vegan", "jain", "gluten-free", "halal"}


def _normalize_dietary(items: Optional[List[str]]) -> List[str]:
    normalized: List[str] = []
    seen = set()
    for raw in items or []:
        if not isinstance(raw, str) or not raw.strip():
            continue
        cleaned = raw.strip().lower()
        tok = _DIETARY_ALIASES.get(cleaned)
        if tok is None:
            if "non-veg" in cleaned or "non veg" in cleaned or "non-vegetarian" in cleaned:
                tok = "non-vegetarian"
            elif "jain" in cleaned or "onion" in cleaned or "garlic" in cleaned:
                tok = "jain"
            elif "vegan" in cleaned:
                tok = "vegan"
            elif "vegetarian" in cleaned or cleaned in ("veg", "veg food"):
                tok = "vegetarian"
            elif "gluten" in cleaned:
                tok = "gluten-free"
            elif "halal" in cleaned:
                tok = "halal"
            else:
                tok = cleaned
        if tok not in seen:
            seen.add(tok)
            normalized.append(tok)
    return normalized


def _rest(
    rest_id: str,
    name: str,
    destination: str,
    zone: str,
    cuisine: str,
    dietary_options: List[str],
    avg_meal_cost_inr: float,
    cost_tier: str,
    rating: float,
    must_try: List[str],
) -> Dict[str, Any]:
    return {
        "id": rest_id,
        "name": name,
        "destination": destination,
        "zone": zone,
        "cuisine": cuisine,
        "dietary_options": dietary_options,
        "avg_meal_cost_inr": float(avg_meal_cost_inr),
        "cost_tier": cost_tier,
        "rating": float(rating),
        "must_try": must_try,
    }


_RESTAURANTS: Dict[str, List[Dict[str, Any]]] = {
    "Manali": [
        _rest("fd_man_1", "Cafe 1947", "Manali", "Old Manali", "Italian & Cafe", ["vegetarian", "vegan", "gluten-free"], 550.0, "moderate", 4.6, ["Wood-fired Margherita", "Herbed Trout / Veg Risotto"]),
        _rest("fd_man_2", "Sher-e-Punjab Pure Veg Dhaba", "Manali", "Mall Road", "North Indian", ["vegetarian", "jain"], 260.0, "budget", 4.4, ["Jain Dal Tadka", "Aloo Paratha", "Rajma Chawal"]),
        _rest("fd_man_3", "Drifters' Cafe", "Manali", "Old Manali", "Continental & Himachali", ["vegetarian", "vegan"], 480.0, "moderate", 4.5, ["Himachali Siddu", "Buckwheat Pancakes", "Ginger Lemon Tea"]),
        _rest("fd_man_4", "Renaissance Vegan & Tibetan Kitchen", "Manali", "Vashisht", "Tibetan & Asian", ["vegetarian", "vegan", "gluten-free"], 340.0, "budget", 4.5, ["Veg Thukpa", "Steamed Veg Momos", "Tofu Bowl"]),
        _rest("fd_man_5", "Il Forno Heritage Kitchen", "Manali", "Mall Road", "Italian", ["vegetarian", "jain", "gluten-free"], 850.0, "upscale", 4.7, ["Apple Cinnamon Crepe", "Burrata Salad"]),
        _rest("fd_man_6", "Johnson's Cafe & Trout House", "Manali", "Mall Road", "Himachali & Continental", ["non-vegetarian", "vegetarian"], 650.0, "moderate", 4.6, ["Grilled Himalayan Trout", "Himachali Chicken Curry"]),
    ],
    "Kullu-Bhuntar": [
        _rest("fd_kuu_1", "Valentino's Himachali Veg Kitchen", "Kullu-Bhuntar", "Kullu Town", "Himachali & North Indian", ["vegetarian", "jain"], 240.0, "budget", 4.3, ["Kulluvi Dham Thali", "Steamed Siddu"]),
        _rest("fd_kuu_2", "Tirthan River Eco Cafe", "Kullu-Bhuntar", "Tirthan Valley", "Cafe & Organic", ["vegetarian", "vegan", "gluten-free"], 380.0, "moderate", 4.6, ["Red Rice Veg Bowl", "Apricot Jam Toast"]),
        _rest("fd_kuu_3", "Bhuntar Highway Bhojanalaya", "Kullu-Bhuntar", "Bhuntar", "North Indian", ["vegetarian", "jain", "vegan"], 180.0, "budget", 4.2, ["Plain Dal Rice", "Phulka & Seasonal Sabzi"]),
    ],
    "Delhi": [
        _rest("fd_del_1", "Saravana Bhavan Janpath", "Delhi", "Central Delhi", "South Indian", ["vegetarian", "vegan", "jain", "gluten-free"], 320.0, "budget", 4.5, ["Masala Dosa", "Jain Sambar Idli", "Filter Coffee"]),
        _rest("fd_del_2", "Haldiram's Chandni Chowk", "Delhi", "Old Delhi", "North Indian & Street Food", ["vegetarian", "jain"], 250.0, "budget", 4.4, ["Chole Bhature", "Raj Kachori", "Jain Thali"]),
        _rest("fd_del_3", "Greenr Cafe", "Delhi", "South Delhi", "Vegan & Contemporary", ["vegetarian", "vegan", "gluten-free"], 750.0, "moderate", 4.7, ["Earth Bowl", "Jackfruit Baja Tacos", "Matcha Smoothie"]),
        _rest("fd_del_4", "Indian Accent (Veg Tasting)", "Delhi", "South Delhi", "Modern Indian", ["vegetarian", "jain", "gluten-free"], 2800.0, "upscale", 4.9, ["Blue Cheese Naan", "Daulat Ki Chaat"]),
        _rest("fd_del_5", "Karim's Jama Masjid", "Delhi", "Old Delhi", "Mughlai", ["non-vegetarian", "halal"], 450.0, "budget", 4.6, ["Mutton Burra", "Chicken Jahangiri", "Sheermal"]),
    ],
    "Jaipur": [
        _rest("fd_jai_1", "Laxmi Mishtan Bhandar (LMB)", "Jaipur", "Old City", "Rajasthani", ["vegetarian", "jain"], 350.0, "budget", 4.5, ["Dal Baati Churma", "Jain Gatte Ki Sabzi", "Paneer Ghevar"]),
        _rest("fd_jai_2", "Tapri Central", "Jaipur", "MI Road", "Cafe & Fusion", ["vegetarian", "vegan", "gluten-free"], 480.0, "moderate", 4.7, ["Vada Pav", "Masala Chai", "Millet Khichdi"]),
        _rest("fd_jai_3", "Rawat Mishtan Bhandar", "Jaipur", "Hathroi Fort", "Rajasthani Snacks", ["vegetarian"], 200.0, "budget", 4.4, ["Pyaaz Kachori", "Mawa Kachori"]),
        _rest("fd_jai_4", "1135 AD Amer Courtyard", "Jaipur", "Amer", "Royal Rajasthani", ["vegetarian", "jain", "gluten-free"], 1600.0, "upscale", 4.7, ["Royal Veg Thali", "Ker Sangri"]),
        _rest("fd_jai_5", "Handi Restaurant MI Road", "Jaipur", "MI Road", "Mughlai & Rajasthani", ["non-vegetarian", "vegetarian"], 520.0, "moderate", 4.5, ["Laal Maas", "Handi Chicken", "Tandoori Roti"]),
    ],
    "Rishikesh": [
        _rest("fd_rsk_1", "Chotiwala Restaurant", "Rishikesh", "Swarg Ashram", "North Indian Sattvic", ["vegetarian", "jain"], 240.0, "budget", 4.3, ["Sattvic Thali", "Aloo Poori", "Lassi"]),
        _rest("fd_rsk_2", "Little Buddha Cafe", "Rishikesh", "Laxman Jhula", "Multi-Cuisine & Health", ["vegetarian", "vegan", "gluten-free"], 420.0, "moderate", 4.6, ["Avocado Hummus Platter", "Buddha Bowl", "Herbal Tea"]),
        _rest("fd_rsk_3", "Tat Cafe Tapovan", "Rishikesh", "Tapovan", "Vegan & Cafe", ["vegetarian", "vegan", "jain", "gluten-free"], 450.0, "moderate", 4.6, ["Millet Upma", "Vegan Smoothie Bowl", "Ganga View Chai"]),
        _rest("fd_rsk_4", "Beatles Organic Courtyard", "Rishikesh", "Tapovan", "Organic Indian", ["vegetarian", "vegan", "jain"], 650.0, "moderate", 4.5, ["Jain Paneer Tikka", "Ayurvedic Khichdi"]),
    ],
    "Goa": [
        _rest("fd_goa_1", "Bean Me Up", "Goa", "North Goa - Anjuna", "Vegan & Goan", ["vegetarian", "vegan", "gluten-free"], 550.0, "moderate", 4.6, ["Vegan Goan Curry", "Tofu Kombucha Bowl"]),
        _rest("fd_goa_2", "Navtara Veg Restaurant", "Goa", "Panjim - Fontainhas", "South & Goan Veg", ["vegetarian", "jain"], 260.0, "budget", 4.4, ["Goan Veg Xacuti", "Jain Pav Bhaji", "Neer Dosa"]),
        _rest("fd_goa_3", "Zest Vegan Cafe", "Goa", "South Goa - Palolem", "Plant-Based & Raw", ["vegetarian", "vegan", "gluten-free"], 500.0, "moderate", 4.7, ["Jackfruit Curry", "Coconut Chia Bowl"]),
        _rest("fd_goa_4", "Gunpowder Assagao", "Goa", "North Goa - Anjuna", "Coastal South Indian", ["vegetarian", "gluten-free"], 1100.0, "upscale", 4.7, ["Appam & Vegetable Stew", "Malabar Parotta"]),
        _rest("fd_goa_5", "Ritz Classic Panjim", "Goa", "Panjim - Fontainhas", "Goan Seafood", ["non-vegetarian", "gluten-free"], 480.0, "moderate", 4.6, ["Goan Fish Thali", "Prawn Balchao"]),
    ],
    "Leh-Ladakh": [
        _rest("fd_leh_1", "Tibetan Kitchen Leh", "Leh-Ladakh", "Old Road Leh", "Ladakhi & Tibetan", ["vegetarian", "vegan"], 350.0, "budget", 4.5, ["Veg Mokthuk", "Thenthuk Noodle Soup", "Tingmo"]),
        _rest("fd_leh_2", "Bon Appetit", "Leh-Ladakh", "Changspa", "Continental & Organic", ["vegetarian", "vegan", "gluten-free"], 620.0, "moderate", 4.6, ["Apricot Crumble", "Roasted Buckwheat Salad"]),
        _rest("fd_leh_3", "Neha Pure Veg & Jain Bhojanalaya", "Leh-Ladakh", "Old Road Leh", "North Indian", ["vegetarian", "jain"], 280.0, "budget", 4.3, ["Jain Rajma Chawal", "Jeera Aloo", "Phulka"]),
        _rest("fd_leh_4", "Lamayuru Restaurant Leh", "Leh-Ladakh", "Old Road Leh", "Tibetan & North Indian", ["non-vegetarian", "vegetarian"], 400.0, "budget", 4.4, ["Chicken Thukpa", "Mutton Momos"]),
    ],
    "Munnar": [
        _rest("fd_mun_1", "Saravana Bhavan Munnar", "Munnar", "Munnar Town", "Kerala & South Indian", ["vegetarian", "vegan", "jain", "gluten-free"], 240.0, "budget", 4.4, ["Appam & Veg Kurma", "Puttu Kadala Curry", "Jain Dosa"]),
        _rest("fd_mun_2", "Rapsy Restaurant", "Munnar", "Munnar Town", "Kerala & Cafe", ["vegetarian", "vegan"], 300.0, "budget", 4.5, ["Banana Pancakes", "Kerala Sadya Meals"]),
        _rest("fd_mun_3", "Copper Castle Spice Terrace", "Munnar", "Pothamedu", "Kerala Fine Dining", ["vegetarian", "jain", "gluten-free"], 780.0, "upscale", 4.6, ["Cardamom Veg Biryani", "Idiyappam Coconut Stew"]),
        _rest("fd_mun_4", "SnS Restaurant Munnar", "Munnar", "Munnar Town", "Kerala Multi-Cuisine", ["non-vegetarian", "vegetarian"], 350.0, "budget", 4.3, ["Malabar Chicken Curry", "Kerala Parotta"]),
    ],
    "Udaipur": [
        _rest("fd_udr_1", "Natraj Dining Hall", "Udaipur", "Station Road", "Rajasthani & Jain", ["vegetarian", "jain"], 280.0, "budget", 4.5, ["Unlimited Rajasthani Thali", "Jain Dal Baati"]),
        _rest("fd_udr_2", "Millets of Mewar", "Udaipur", "Lake Pichola", "Organic & Vegan", ["vegetarian", "vegan", "gluten-free"], 480.0, "moderate", 4.7, ["Rajasthani Millet Thali", "Vegan Kadhi"]),
        _rest("fd_udr_3", "Jheel's Ginger Coffee Bar", "Udaipur", "Old City", "Cafe & Veg Continental", ["vegetarian", "vegan"], 420.0, "moderate", 4.6, ["Lakeside Masala Chai", "Veg Wood-Fired Pizza"]),
        _rest("fd_udr_4", "Ambrai Lakeside Veg Terrace", "Udaipur", "Lake Pichola", "Mewari Fine Dining", ["vegetarian", "jain", "gluten-free"], 950.0, "upscale", 4.8, ["Gatte Ki Sabzi", "Ker Sangri"]),
        _rest("fd_udr_5", "1559 AD Bistro & Grill", "Udaipur", "Fateh Sagar", "Mewari & Continental", ["non-vegetarian", "vegetarian"], 750.0, "moderate", 4.6, ["Rajasthani Laal Maas", "Smoked Mewari Chicken"]),
        _rest("fd_udr_6", "Bawarchi Mewar Dhaba", "Udaipur", "Old City", "Rajasthani & North Indian", ["non-vegetarian", "vegetarian"], 320.0, "budget", 4.4, ["Mewari Jungli Maas", "Butter Chicken & Naan"]),
    ],
}


def recommend_food(
    destination: str,
    dietary_restrictions: Optional[List[str]] = None,
    budget_tier: Optional[str] = None,
    cuisine: Optional[str] = None,
) -> Dict[str, Any]:
    """Recommend mocked local restaurants filtered by dietary restrictions, budget tier, and cuisine."""
    norm_dest = _normalize_destination(destination)
    diet_filters = _normalize_dietary(dietary_restrictions)

    if not norm_dest or norm_dest not in _RESTAURANTS:
        return {
            "tool_name": "food",
            "mocked": True,
            "status": "not_found",
            "destination": destination,
            "dietary_filter": diet_filters,
            "restaurants": [],
            "message": f"No restaurant data found for destination '{destination}'.",
        }

    norm_tier = (
        _TIER_ALIASES.get(budget_tier.strip().lower(), budget_tier.strip().lower())
        if isinstance(budget_tier, str) and budget_tier.strip()
        else None
    )
    norm_cuisine = (
        cuisine.strip().lower()
        if isinstance(cuisine, str) and cuisine.strip()
        else None
    )

    matches: List[Dict[str, Any]] = []
    for item in _RESTAURANTS[norm_dest]:
        item_diets = {d.lower() for d in item["dietary_options"]}
        if diet_filters and not all(req in item_diets for req in diet_filters):
            continue
        if norm_tier and item["cost_tier"].lower() != norm_tier:
            continue
        if norm_cuisine and norm_cuisine not in item["cuisine"].lower():
            continue
        matches.append(dict(item))

    # Relax tier/cuisine if strict combination yielded zero while keeping dietary restrictions strict
    if not matches and (norm_tier or norm_cuisine):
        for item in _RESTAURANTS[norm_dest]:
            item_diets = {d.lower() for d in item["dietary_options"]}
            if diet_filters and not all(req in item_diets for req in diet_filters):
                continue
            matches.append(dict(item))

    # If mixed canonical + unrecognized extra dietary tokens returned zero, match canonical tags
    if not matches and len(diet_filters) > 1:
        canonical_reqs = [req for req in diet_filters if req in _CANONICAL_DIETS]
        if canonical_reqs:
            for item in _RESTAURANTS[norm_dest]:
                item_diets = {d.lower() for d in item["dietary_options"]}
                if all(req in item_diets for req in canonical_reqs):
                    matches.append(dict(item))

    matches.sort(key=lambda r: (-r["rating"], r["avg_meal_cost_inr"]))

    if not matches:
        return {
            "tool_name": "food",
            "mocked": True,
            "status": "not_found",
            "destination": norm_dest,
            "dietary_filter": diet_filters,
            "restaurants": [],
            "message": "No restaurants matched the requested dietary/budget filters.",
        }

    return {
        "tool_name": "food",
        "mocked": True,
        "status": "ok",
        "destination": norm_dest,
        "dietary_filter": diet_filters,
        "restaurants": matches,
    }
