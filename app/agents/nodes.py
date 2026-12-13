"""LangGraph agent nodes for travel planning, research, optimization, and reflection."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.agents.state import TravelAgentState
from app.core.config import get_settings
from app.core.llm import invoke_llm_json, invoke_llm_text
from app.rag.retriever import query_user_memory, retrieve_travel_knowledge
from app.tools import (
    calculate_distance,
    estimate_budget,
    get_weather_forecast,
    recommend_food,
    search_hotels,
    search_places,
    search_transport,
    select_tools_for_intent,
)

logger = logging.getLogger(__name__)

# Canonical destination mapping (case-insensitive)
KNOWN_DESTINATIONS: Dict[str, str] = {
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "manali": "Manali",
    "old manali": "Manali",
    "kullu": "Kullu",
    "kullu-bhuntar": "Kullu-Bhuntar",
    "kullu bhuntar": "Kullu-Bhuntar",
    "bhuntar": "Kullu-Bhuntar",
    "jaipur": "Jaipur",
    "rishikesh": "Rishikesh",
    "goa": "Goa",
    "leh": "Leh-Ladakh",
    "ladakh": "Leh-Ladakh",
    "leh-ladakh": "Leh-Ladakh",
    "leh ladakh": "Leh-Ladakh",
    "munnar": "Munnar",
    "udaipur": "Udaipur",
    "pune": "Pune",
    "mumbai": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "chennai": "Chennai",
    "kolkata": "Kolkata",
    "ahmedabad": "Ahmedabad",
    "kochi": "Kochi",
    "chandigarh": "Chandigarh",
}

NON_PLACE_WORDS = {
    "me",
    "us",
    "you",
    "them",
    "him",
    "her",
    "it",
    "my",
    "our",
    "your",
    "a",
    "an",
    "the",
    "this",
    "that",
    "there",
    "here",
    "trip",
    "trips",
    "travel",
    "vacation",
    "holiday",
    "weekend",
    "days",
    "day",
    "nights",
    "night",
    "budget",
    "inr",
    "rupees",
    "visit",
    "explore",
    "go",
    "stay",
    "eat",
    "plan",
    "book",
    "find",
    "check",
    "get",
    "convert",
    "mountains",
    "mountain",
    "hills",
    "hill",
    "beaches",
    "beach",
    "destinations",
    "destination",
    "places",
    "place",
    "general",
    "unknown",
    "all",
    "none",
    "trekking",
    "crowds",
    "fewer",
    "good",
    "best",
    "food",
    "weather",
    "hotel",
    "hotels",
    "flight",
    "flights",
    "bus",
    "buses",
}

CURRENCY_ALIASES: Dict[str, str] = {
    "₹": "INR",
    "inr": "INR",
    "rs": "INR",
    "rs.": "INR",
    "rupee": "INR",
    "rupees": "INR",
}

WORD_NUMBERS: Dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

TRAVEL_STYLE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "adventure": ("adventure", "adventurous", "paragliding", "rafting", "zipline", "skiing", "camping", "thrill"),
    "trekking": ("trek", "trekking", "treks", "hike", "hiking", "trail", "trails"),
    "scenic": ("scenic", "views", "viewpoint", "valley", "waterfall", "waterfalls", "lake", "nature", "mountain", "mountains", "himalayan"),
    "peaceful": ("peaceful", "quiet", "calm", "serene", "offbeat", "relax", "relaxing", "fewer crowds", "less crowded", "uncrowded", "low crowd"),
    "cultural": ("cultural", "culture", "heritage", "temple", "temples", "fort", "palace", "museum", "history", "spiritual", "monastery"),
    "beach": ("beach", "beaches", "coastal", "sea", "snorkeling"),
    "luxury": ("luxury", "premium", "spa", "5-star", "five star"),
    "budget": ("budget", "cheap", "affordable", "backpacker", "economical", "low cost"),
    "family": ("family", "kids", "children"),
    "solo": ("solo",),
    "foodie": ("culinary", "street food", "cafe hopping", "foodie"),
}

ACCOMMODATION_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "hostel": ("hostel", "hostels", "dorm", "backpacker stay"),
    "budget hotel": (
        "budget hotel",
        "budget hotels",
        "budget-friendly hotel",
        "budget-friendly hotels",
        "budget friendly hotel",
        "budget friendly hotels",
        "budget-friendly stay",
        "budget friendly stay",
        "budget stay",
        "cheap hotel",
        "cheap hotels",
        "guesthouse",
        "homestay",
        "affordable hotel",
        "affordable hotels",
    ),
    "boutique": ("boutique", "boutique hotel", "heritage stay", "cottage"),
    "resort": ("resort", "resorts", "luxury hotel", "5 star hotel", "five star hotel"),
}

MONTH_PATTERN = re.compile(
    r"\b(?:in|for|during|on)\s+(january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|summer|winter|monsoon|spring|autumn)\b"
    r"|\b(20\d{2}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def _merge_unique(existing: Optional[List[str]], additions: Optional[List[str]]) -> List[str]:
    """Merge string lists preserving order and case-insensitive uniqueness."""
    seen = {item.lower() for item in (existing or []) if item}
    merged = [item for item in (existing or []) if item]
    for item in additions or []:
        cleaned = str(item).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            merged.append(cleaned)
    return merged


def _normalize_place_name(raw: Optional[str]) -> Optional[str]:
    """Normalize a place name using known destination aliases."""
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip(" .,!?;:\"'"))
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered in NON_PLACE_WORDS:
        return None
    if lowered in KNOWN_DESTINATIONS:
        return KNOWN_DESTINATIONS[lowered]
    # Check if cleaned contains a known multi-word destination
    for alias, canonical in sorted(KNOWN_DESTINATIONS.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"\b" + re.escape(alias) + r"\b", lowered):
            return canonical
    # Allow custom city names if they look like valid proper place names
    tokens = lowered.split()
    if 1 <= len(tokens) <= 2 and all(t not in NON_PLACE_WORDS and t.isalpha() for t in tokens):
        return cleaned.title()
    return None


def _extract_origin_destination(message: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract origin and destination deterministically from natural language."""
    origin: Optional[str] = None
    destination: Optional[str] = None
    text = message.strip()
    lowered = text.lower()

    # 1. Explicit "from X to Y" or "from X -> Y"
    m_from_to = re.search(
        r"\bfrom\s+([A-Za-z][A-Za-z\s-]{1,28}?)\s+(?:to|->)\s+([A-Za-z][A-Za-z\s-]{1,28}?)"
        r"(?=\s+(?:for|with|in|on|under|within|budget|around|during|by|and|,|\.|\?|$)|[,?.!]|$)",
        text,
        re.IGNORECASE,
    )
    if m_from_to:
        cand_orig = _normalize_place_name(m_from_to.group(1))
        cand_dest = _normalize_place_name(m_from_to.group(2))
        if cand_orig:
            origin = cand_orig
        if cand_dest:
            destination = cand_dest

    # 2. "<KnownOrigin> to/-> <Dest>" without "from"
    if not destination:
        m_arrow = re.search(
            r"\b([A-Za-z][A-Za-z\s-]{1,25}?)\s*(?:->|to)\s*([A-Za-z][A-Za-z\s-]{1,25}?)"
            r"(?=\s+(?:for|with|in|on|under|within|budget|around|during|by|trip|itinerary|and|,|\.|\?|$)|[,?.!]|$)",
            text,
            re.IGNORECASE,
        )
        if m_arrow:
            left_raw = m_arrow.group(1).strip().lower()
            right_raw = m_arrow.group(2).strip()
            # Only treat left as origin if it is a known destination/city
            if left_raw in KNOWN_DESTINATIONS:
                origin = origin or KNOWN_DESTINATIONS[left_raw]
                cand_dest = _normalize_place_name(right_raw)
                if cand_dest:
                    destination = cand_dest

    # 3. Explicit destination change phrases (e.g. "change destination to Jaipur", "switch to Rishikesh")
    m_change_dest = re.search(
        r"(?:change|switch|update|move|set)\s+(?:the\s+)?(?:destination\s+)?(?:to|as)\s+([A-Za-z][A-Za-z\s-]{1,25}?)"
        r"(?=\s+(?:for|with|in|on|under|within|budget|around|and|,|\.|\?|$)|[,?.!]|$)",
        text,
        re.IGNORECASE,
    )
    if m_change_dest:
        cand_dest = _normalize_place_name(m_change_dest.group(1))
        if cand_dest:
            destination = cand_dest

    # 4. Standalone "from <Origin>"
    if not origin:
        m_from = re.search(
            r"\bfrom\s+([A-Za-z][A-Za-z\s-]{1,25}?)"
            r"(?=\s+(?:to|for|with|in|on|under|within|budget|around|during|and|,|\.|\?|$)|[,?.!]|$)",
            text,
            re.IGNORECASE,
        )
        if m_from:
            cand_orig = _normalize_place_name(m_from.group(1))
            if cand_orig:
                origin = cand_orig

    # 5. "trip/visit/to/in <Destination>"
    if not destination:
        m_to = re.search(
            r"(?:\btrip\s+to|\btravel\s+to|\bgoing\s+to|\bfly\s+to|\bvisit|\bdestination\s*(?:is|:)?|\bweather\s+(?:in|for|at)|\bfood\s+(?:in|at)|\brestaurants?\s+(?:in|at)|\bin|\bto)\s+"
            r"([A-Za-z][A-Za-z\s-]{1,25}?)"
            r"(?=\s+(?:for|with|in|on|under|within|budget|around|during|and|,|\.|\?|$)|[,?.!]|$)",
            text,
            re.IGNORECASE,
        )
        if m_to:
            cand_dest = _normalize_place_name(m_to.group(1))
            if cand_dest and cand_dest != origin:
                destination = cand_dest

    # 6. Scan for any known destination mentioned directly in message
    if not destination:
        for alias, canonical in sorted(KNOWN_DESTINATIONS.items(), key=lambda kv: -len(kv[0])):
            if re.search(r"\b" + re.escape(alias) + r"\b", lowered):
                if origin and canonical == origin:
                    continue
                destination = canonical
                break

    return origin, destination


def _extract_days(message: str) -> Optional[int]:
    """Extract trip duration in days."""
    m = re.search(r"\b(\d{1,2})\s*(?:-|\s)?days?\b", message, re.IGNORECASE)
    if m:
        val = int(m.group(1))
        return val if 1 <= val <= 60 else None

    m_word = re.search(
        r"\b(" + "|".join(WORD_NUMBERS.keys()) + r")\s*(?:-|\s)?days?\b",
        message,
        re.IGNORECASE,
    )
    if m_word:
        return WORD_NUMBERS[m_word.group(1).lower()]

    m_nights = re.search(r"\b(\d{1,2})\s*(?:-|\s)?nights?\b", message, re.IGNORECASE)
    if m_nights:
        val = int(m_nights.group(1))
        return val if 1 <= val <= 60 else None

    return None


def _extract_budget_and_currency(message: str) -> Tuple[Optional[float], Optional[str]]:
    """Extract budget amount and INR currency from message."""
    budget: Optional[float] = None
    currency: Optional[str] = None

    # 1. Rupee symbol before number: ₹25,000
    m_sym = re.search(r"(₹)\s*([\d,]+(?:\.\d+)?)\s*(k)?\b", message, re.IGNORECASE)
    if m_sym:
        currency = "INR"
        amount = float(m_sym.group(2).replace(",", ""))
        if m_sym.group(3):
            amount *= 1000.0
        if amount > 0:
            budget = amount

    # 2. Number followed by INR currency code: 25000 INR | 25k INR | 25000 rupees
    if budget is None:
        m_post = re.search(
            r"\b([\d,]+(?:\.\d+)?)\s*(k)?\s*(inr|rs\.?|rupees?)\b",
            message,
            re.IGNORECASE,
        )
        if m_post:
            amount = float(m_post.group(1).replace(",", ""))
            if m_post.group(2):
                amount *= 1000.0
            if amount > 0:
                budget = amount
                currency = "INR"

    # 3. Budget keyword followed by number: "budget 15000", "under 20,000", "budget of 25k"
    if budget is None:
        m_kw = re.search(
            r"(?:budget|under|within|max|maximum|around|spend|limit|cost|up to|below|make\s+it|increase\s+budget\s+to|reduce\s+budget\s+to)\s*"
            r"(?:of|is|:|to|around|about)?\s*"
            r"(?:(₹)|\b(inr|rs\.?|rupees?)\b)?\s*"
            r"([\d,]+(?:\.\d+)?)\s*(k)?\b(?!\s*(?:-|\s)?(?:days?|nights?)\b)",
            message,
            re.IGNORECASE,
        )
        if m_kw:
            sym = m_kw.group(1) or m_kw.group(2)
            amount = float(m_kw.group(3).replace(",", ""))
            if m_kw.group(4):
                amount *= 1000.0
            if amount > 0:
                budget = amount
                if sym:
                    currency = "INR"

    # 3b. "for 20000" / "for 25k" (avoid matching day/night/people counts)
    if budget is None:
        m_for = re.search(
            r"\bfor\s+(?:(₹)|\b(inr|rs\.?|rupees?)\b)?\s*([\d,]+(?:\.\d+)?)\s*(k)?\b"
            r"(?!\s*(?:-|\s)?(?:days?|nights?|people|persons?|adults?|guests?|km|hours?)\b)",
            message,
            re.IGNORECASE,
        )
        if m_for:
            amount = float(m_for.group(3).replace(",", ""))
            if m_for.group(4):
                amount *= 1000.0
            if amount >= 500:
                budget = amount
                if m_for.group(1) or m_for.group(2):
                    currency = "INR"

    # 4. Standalone INR currency mention without number
    if currency is None:
        m_curr_only = re.search(
            r"(₹)|\b(inr|rs\.?|rupees?)\b",
            message,
            re.IGNORECASE,
        )
        if m_curr_only:
            currency = "INR"

    return budget, currency


def _extract_travel_dates(message: str) -> Optional[str]:
    """Extract travel month, season, or ISO date if mentioned."""
    m = MONTH_PATTERN.search(message)
    if not m:
        return None
    return (m.group(1) or m.group(2)).strip()


def _extract_styles_diet_accom(
    message: str,
) -> Tuple[List[str], List[str], List[str], Optional[str], List[str]]:
    """Extract travel styles, dietary restrictions, accommodation types, budget tier, and feedback."""
    lowered = message.lower()

    styles: List[str] = []
    for style, kws in TRAVEL_STYLE_KEYWORDS.items():
        if any(re.search(r"\b" + re.escape(kw) + r"\b", lowered) for kw in kws):
            styles.append(style)

    dietary: List[str] = []
    if re.search(r"\bnon[- ]?veg(?:etarian)?\b", lowered):
        dietary.append("non-vegetarian")
    if re.search(r"(?<!non-)(?<!non\s)\b(?:pure\s+)?veg(?:etarian)?\b|\bno\s+meat\b", lowered):
        dietary.append("vegetarian")
    if re.search(r"\bvegan\b", lowered):
        dietary.append("vegan")
    if re.search(r"\bjain\b", lowered):
        dietary.append("jain")
    if re.search(r"\bgluten[- ]?free\b", lowered):
        dietary.append("gluten-free")
    if re.search(r"\bhalal\b", lowered):
        dietary.append("halal")

    accom: List[str] = []
    for acc_type, kws in ACCOMMODATION_KEYWORDS.items():
        if any(re.search(r"\b" + re.escape(kw) + r"\b", lowered) for kw in kws):
            accom.append(acc_type)

    budget_tier: Optional[str] = None
    if "luxury" in styles or "resort" in accom:
        budget_tier = "luxury"
    elif "budget" in styles or "hostel" in accom or "budget hotel" in accom:
        budget_tier = "budget"
    elif "boutique" in accom:
        budget_tier = "mid-range"

    feedback: List[str] = []
    for phrase in ("too expensive", "avoid crowded", "fewer crowds", "less crowded", "prefer bus", "prefer train"):
        if phrase in lowered:
            feedback.append(phrase)

    return styles, dietary, accom, budget_tier, feedback


def _extract_slots_from_text(message: str) -> Dict[str, Any]:
    """Run full deterministic slot extraction on a single message."""
    origin, destination = _extract_origin_destination(message)
    days = _extract_days(message)
    budget, currency = _extract_budget_and_currency(message)
    travel_dates = _extract_travel_dates(message)
    styles, dietary, accom, budget_tier, feedback = _extract_styles_diet_accom(message)
    return {
        "origin": origin,
        "destination": destination,
        "days": days,
        "budget": budget,
        "currency": currency,
        "travel_dates": travel_dates,
        "travel_styles": styles,
        "dietary_restrictions": dietary,
        "accommodation_types": accom,
        "budget_tier": budget_tier,
        "past_feedback": feedback,
    }


def _is_clarification_assistant_msg(content: str) -> bool:
    """Detect whether an assistant message was a clarification prompt."""
    lowered = content.lower()
    cues = (
        "which destination",
        "how many days",
        "could you share",
        "could you please share",
        "your destination",
        "share your destination",
        "please tell me",
        "missing details",
        "clarify",
        "destination and",
        "number of days",
    )
    return any(c in lowered for c in cues)


def _merge_recent_clarification_slots(recent_messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collect partial slots from recent user turns belonging to an ongoing clarification."""
    if not recent_messages:
        return {}

    # Walk backwards until we hit a non-clarification assistant response (completed prior turn)
    relevant_user_msgs: List[str] = []
    for msg in reversed(recent_messages):
        role = (msg.get("role") or "").lower()
        content = msg.get("content") or ""
        if role == "assistant":
            if _is_clarification_assistant_msg(content):
                continue
            break
        if role == "user" and content:
            relevant_user_msgs.append(content)

    relevant_user_msgs.reverse()
    merged: Dict[str, Any] = {
        "origin": None,
        "destination": None,
        "days": None,
        "budget": None,
        "currency": None,
        "travel_dates": None,
        "travel_styles": [],
        "dietary_restrictions": [],
        "accommodation_types": [],
    }
    for text in relevant_user_msgs:
        slots = _extract_slots_from_text(text)
        for key in ("origin", "destination", "days", "budget", "currency", "travel_dates"):
            if slots.get(key) is not None:
                merged[key] = slots[key]
        merged["travel_styles"] = _merge_unique(merged["travel_styles"], slots.get("travel_styles"))
        merged["dietary_restrictions"] = _merge_unique(
            merged["dietary_restrictions"], slots.get("dietary_restrictions")
        )
        merged["accommodation_types"] = _merge_unique(
            merged["accommodation_types"], slots.get("accommodation_types")
        )
    return merged


def _has_affirmative_approval(message: str) -> bool:
    """Return True if message contains an approval phrase."""
    lowered = message.strip().lower()
    return bool(
        re.search(
            r"\b(?:approve|approved|yes|confirm|confirmed|go ahead|looks good|accept|accepted|proceed|ok\s+proceed)\b",
            lowered,
        )
    )


def _has_rejection_phrase(message: str) -> bool:
    """Return True if message explicitly rejects a plan."""
    lowered = message.strip().lower()
    return bool(
        re.search(
            r"\b(?:reject|rejected|decline|declined|cancel|cancelled|no|don't approve|do not approve|disapprove)\b",
            lowered,
        )
    )


def _is_semantic_search_request(message: str, destination: Optional[str], days: Optional[int]) -> bool:
    """Detect destination discovery / semantic search queries."""
    lowered = message.lower()
    has_discovery_cue = bool(
        re.search(
            r"\b(?:destinations?|where should i|where can i|which places?|suggest\b|recommend\b|looking for|best places|find places)\b",
            lowered,
        )
    )
    has_descriptor = bool(
        re.search(
            r"\b(?:mountain|mountains|hill|hills|trek|trekking|hiking|peaceful|quiet|fewer crowds|less crowded|uncrowded|offbeat|beach|beaches|scenic|spiritual|nature|waterfall|adventure)\b",
            lowered,
        )
    )
    # Must NOT have a concrete target destination + trip-planning day count
    if destination is not None and days is not None:
        return False
    if destination is None and (has_discovery_cue and has_descriptor):
        return True
    # Also handle "peaceful mountain destinations with good trekking and fewer crowds" (no explicit verb)
    if destination is None and "destination" in lowered and has_descriptor:
        return True
    return False


def _is_budget_query(message: str, destination: Optional[str], days: Optional[int]) -> bool:
    """Detect standalone currency conversion or budget estimation queries."""
    lowered = message.lower()
    has_trip_plan_cue = bool(re.search(r"\b(?:plan|itinerary|trip|visit|travel to)\b", lowered))
    has_fx_cue = bool(
        re.search(
            r"\b(?:convert|conversion|exchange rate|rate between)\b"
            r"|(?<!\w)-?\d+(?:\.\d+)?\s*(?:k\s*)?(?!day\b|hrs\b|min\b|sec\b|goa\b|leh\b)[a-z]{3}\s+(?:to|in)\s+(?!day\b|hrs\b|min\b|sec\b|goa\b|leh\b)[a-z]{3}\b",
            lowered,
        )
    )
    if has_fx_cue and not has_trip_plan_cue:
        return True
    has_budget_calc_cue = bool(
        re.search(r"\b(?:estimate\s+budget|budget\s+breakdown|how\s+much\s+does|cost\s+estimate)\b", lowered)
    )
    has_explicit_plan = bool(re.search(r"\b(?:plan|itinerary)\b", lowered))
    if has_budget_calc_cue and not has_explicit_plan and (destination is None or days is None):
        return True
    return False


def _is_weather_query(message: str, destination: Optional[str], days: Optional[int]) -> bool:
    """Detect standalone weather queries."""
    lowered = message.lower()
    has_weather = bool(
        re.search(r"\b(?:weather|temperature|forecast|rain|raining|climate|snowfall|monsoon|how cold|how hot)\b", lowered)
    )
    has_plan = bool(re.search(r"\b(?:plan|itinerary|trip|hotel|flight|stay|book)\b", lowered))
    return has_weather and not has_plan and destination is not None and days is None


def _is_food_query(message: str, destination: Optional[str], days: Optional[int]) -> bool:
    """Detect standalone food/restaurant recommendation queries."""
    lowered = message.lower()
    has_food = bool(
        re.search(r"\b(?:restaurants?|food|eat|dining|cafes?|cuisine|dishes|street food|where to eat)\b", lowered)
    )
    has_plan = bool(re.search(r"\b(?:plan|itinerary|trip|hotel|flight|stay|book)\b", lowered))
    return has_food and not has_plan and destination is not None and days is None


async def supervisor_node(state: TravelAgentState) -> Dict[str, Any]:
    """Parse intent, extract & merge slots/preferences, and enforce HITL gates."""
    settings = get_settings()
    message = (state.get("message") or "").strip()
    user_prefs = dict(state.get("user_preferences") or {})
    recent_messages = list(state.get("recent_messages") or [])
    existing_trip = state.get("existing_trip")
    approve_plan = state.get("approve_plan")

    # 1. Deterministic extraction from current message
    current_slots = _extract_slots_from_text(message)

    # 2. Optional LLM slot enrichment when LLM is enabled (mock returns None immediately)
    llm_slots = await invoke_llm_json(
        prompt=(
            "Extract travel planning slots from this user message as JSON with keys: "
            "origin (str|null), destination (str|null), days (int|null), budget (float|null), "
            "currency (str|null), travel_dates (str|null), travel_styles (list[str]), "
            "dietary_restrictions (list[str] from: vegetarian, non-vegetarian, vegan, jain, gluten-free, halal), "
            "accommodation_types (list[str] from: hostel, budget hotel, boutique, resort), "
            "intent_hint (trip_planning|replan|semantic_search|budget_query|weather_query|food_query|null). "
            f"User message: {message}"
        )
    )
    if llm_slots:
        if current_slots["origin"] is None and llm_slots.get("origin"):
            current_slots["origin"] = _normalize_place_name(str(llm_slots["origin"]))
        if current_slots["destination"] is None and llm_slots.get("destination"):
            current_slots["destination"] = _normalize_place_name(str(llm_slots["destination"]))
        if current_slots["days"] is None and isinstance(llm_slots.get("days"), int) and llm_slots["days"] > 0:
            current_slots["days"] = llm_slots["days"]
        if current_slots["budget"] is None and isinstance(llm_slots.get("budget"), (int, float)) and llm_slots["budget"] > 0:
            current_slots["budget"] = float(llm_slots["budget"])
        if current_slots["currency"] is None and llm_slots.get("currency"):
            curr = CURRENCY_ALIASES.get(str(llm_slots["currency"]).lower())
            if curr:
                current_slots["currency"] = curr
        if current_slots["travel_dates"] is None and llm_slots.get("travel_dates"):
            current_slots["travel_dates"] = str(llm_slots["travel_dates"])
        if isinstance(llm_slots.get("travel_styles"), list):
            current_slots["travel_styles"] = _merge_unique(
                current_slots["travel_styles"], [str(s) for s in llm_slots["travel_styles"]]
            )
        if isinstance(llm_slots.get("dietary_restrictions"), list):
            _, llm_diet, _, _, _ = _extract_styles_diet_accom(
                " ".join(str(s) for s in llm_slots["dietary_restrictions"])
            )
            current_slots["dietary_restrictions"] = _merge_unique(
                current_slots["dietary_restrictions"], llm_diet
            )
        if isinstance(llm_slots.get("accommodation_types"), list):
            _, _, llm_accom, _, _ = _extract_styles_diet_accom(
                " ".join(str(s) for s in llm_slots["accommodation_types"])
            )
            current_slots["accommodation_types"] = _merge_unique(
                current_slots["accommodation_types"], llm_accom
            )

    # 3. Check HITL awaiting_approval state BEFORE merging preferences
    if existing_trip and existing_trip.get("status") == "awaiting_approval":
        has_revised_constraints = any(
            [
                current_slots.get("budget") is not None,
                current_slots.get("days") is not None,
                current_slots.get("destination") is not None
                and current_slots.get("destination") != existing_trip.get("destination"),
                current_slots.get("origin") is not None
                and current_slots.get("origin") != existing_trip.get("origin"),
                bool(current_slots.get("accommodation_types")),
                bool(current_slots.get("dietary_restrictions")),
                bool(re.search(r"\b(?:replan|change|update|increase|reduce|cheaper|make it)\b", message, re.IGNORECASE)),
            ]
        )

        # approve_plan=False NEVER approves regardless of message text
        if approve_plan is False:
            if has_revised_constraints:
                pass  # Fall through to replanning with revised constraints
            else:
                notes = list(existing_trip.get("reflection_notes") or [])
                notes.append("HITL review: User rejected the proposed itinerary.")
                dest = existing_trip.get("destination") or "your destination"
                return {
                    "intent": "hitl_rejected",
                    "origin": existing_trip.get("origin"),
                    "destination": existing_trip.get("destination"),
                    "days": existing_trip.get("days"),
                    "budget": existing_trip.get("budget"),
                    "currency": existing_trip.get("currency") or "INR",
                    "travel_styles": user_prefs.get("travel_styles") or [],
                    "dietary_restrictions": user_prefs.get("dietary_restrictions") or [],
                    "accommodation_types": user_prefs.get("accommodation_types") or [],
                    "extracted_preferences": {},
                    "tools_to_run": [],
                    "tools_used": [],
                    "itinerary": existing_trip.get("itinerary") or [],
                    "budget_breakdown": existing_trip.get("budget_breakdown") or {},
                    "reflection_notes": notes,
                    "requires_hitl": False,
                    "should_replan": False,
                    "hitl_prompt": None,
                    "status": "rejected",
                    "assistant_message": (
                        f"Understood — I have marked the proposed {dest} trip plan as rejected. "
                        "Share a revised budget, duration, or destination whenever you'd like me to replan."
                    ),
                }

        elif approve_plan is True or (_has_affirmative_approval(message) and not has_revised_constraints):
            notes = list(existing_trip.get("reflection_notes") or [])
            notes.append("HITL review: User approved the proposed itinerary.")
            dest = existing_trip.get("destination") or "your trip"
            curr = existing_trip.get("currency") or "INR"
            total_cost = (existing_trip.get("budget_breakdown") or {}).get("total")
            cost_note = f" (Total estimated cost: {total_cost} {curr})" if total_cost is not None else ""
            return {
                "intent": "hitl_approval",
                "origin": existing_trip.get("origin"),
                "destination": existing_trip.get("destination"),
                "days": existing_trip.get("days"),
                "budget": existing_trip.get("budget"),
                "currency": curr,
                "travel_styles": user_prefs.get("travel_styles") or [],
                "dietary_restrictions": user_prefs.get("dietary_restrictions") or [],
                "accommodation_types": user_prefs.get("accommodation_types") or [],
                "extracted_preferences": {},
                "tools_to_run": [],
                "tools_used": [],
                "itinerary": existing_trip.get("itinerary") or [],
                "budget_breakdown": existing_trip.get("budget_breakdown") or {},
                "reflection_notes": notes,
                "requires_hitl": False,
                "should_replan": False,
                "hitl_prompt": None,
                "status": "approved",
                "assistant_message": (
                    f"Great! Your {dest} itinerary has been approved and finalized{cost_note}."
                ),
            }

        elif _has_rejection_phrase(message) and not has_revised_constraints:
            notes = list(existing_trip.get("reflection_notes") or [])
            notes.append("HITL review: User declined the proposed itinerary.")
            dest = existing_trip.get("destination") or "your destination"
            return {
                "intent": "hitl_rejected",
                "origin": existing_trip.get("origin"),
                "destination": existing_trip.get("destination"),
                "days": existing_trip.get("days"),
                "budget": existing_trip.get("budget"),
                "currency": existing_trip.get("currency") or "INR",
                "travel_styles": user_prefs.get("travel_styles") or [],
                "dietary_restrictions": user_prefs.get("dietary_restrictions") or [],
                "accommodation_types": user_prefs.get("accommodation_types") or [],
                "extracted_preferences": {},
                "tools_to_run": [],
                "tools_used": [],
                "itinerary": existing_trip.get("itinerary") or [],
                "budget_breakdown": existing_trip.get("budget_breakdown") or {},
                "reflection_notes": notes,
                "requires_hitl": False,
                "should_replan": False,
                "hitl_prompt": None,
                "status": "rejected",
                "assistant_message": (
                    f"Understood — the proposed {dest} plan was not approved. "
                    "Let me know your updated budget or preferences to generate a new option."
                ),
            }

    # 4. Merge slots from existing_trip & recent_messages (NEVER auto-fill destination from user_preferences)
    prior_slots: Dict[str, Any] = {}
    if existing_trip is None or existing_trip.get("status") == "clarification_needed":
        prior_slots = _merge_recent_clarification_slots(recent_messages)

    base_origin = (existing_trip or {}).get("origin") or prior_slots.get("origin")
    base_dest = (existing_trip or {}).get("destination") or prior_slots.get("destination")
    base_days = (existing_trip or {}).get("days") or prior_slots.get("days")
    base_budget = (existing_trip or {}).get("budget")
    if base_budget is None:
        base_budget = prior_slots.get("budget")
    base_currency = (existing_trip or {}).get("currency") or prior_slots.get("currency")

    origin = current_slots["origin"] or base_origin
    destination = current_slots["destination"] or base_dest
    days = current_slots["days"] or base_days
    budget = current_slots["budget"] if current_slots["budget"] is not None else base_budget
    travel_dates = current_slots["travel_dates"] or prior_slots.get("travel_dates")

    currency = "INR"

    # Carry over user_preferences when omitted in current turn (canonicalize stored tags)
    travel_styles = _merge_unique(
        _merge_unique(current_slots["travel_styles"], prior_slots.get("travel_styles")),
        user_prefs.get("travel_styles"),
    )
    raw_pref_diet = user_prefs.get("dietary_restrictions") or []
    _, canonical_pref_diet, _, _, _ = _extract_styles_diet_accom(" ".join(str(x) for x in raw_pref_diet))
    dietary_restrictions = _merge_unique(
        _merge_unique(current_slots["dietary_restrictions"], prior_slots.get("dietary_restrictions")),
        canonical_pref_diet or raw_pref_diet,
    )
    if current_slots["accommodation_types"]:
        accommodation_types = current_slots["accommodation_types"]
    elif prior_slots.get("accommodation_types"):
        accommodation_types = prior_slots["accommodation_types"]
    else:
        accommodation_types = list(user_prefs.get("accommodation_types") or [])

    # Build extracted_preferences for persistence in MemoryManager
    extracted_preferences: Dict[str, Any] = {}
    if current_slots["travel_styles"]:
        extracted_preferences["travel_styles"] = current_slots["travel_styles"]
    if current_slots["dietary_restrictions"]:
        extracted_preferences["dietary_restrictions"] = current_slots["dietary_restrictions"]
    if current_slots["accommodation_types"]:
        extracted_preferences["accommodation_types"] = current_slots["accommodation_types"]
    if current_slots["budget_tier"]:
        extracted_preferences["budget_tier"] = current_slots["budget_tier"]
    if current_slots["past_feedback"]:
        extracted_preferences["past_feedback"] = current_slots["past_feedback"]
    if destination:
        extracted_preferences["preferred_destinations"] = [destination]

    # 5. Classify intent
    is_active_existing = existing_trip is not None and existing_trip.get("status") != "clarification_needed"
    has_replan_changes = False
    if is_active_existing and existing_trip is not None:
        has_replan_changes = any(
            [
                current_slots["budget"] is not None and current_slots["budget"] != existing_trip.get("budget"),
                current_slots["days"] is not None and current_slots["days"] != existing_trip.get("days"),
                current_slots["destination"] is not None and current_slots["destination"] != existing_trip.get("destination"),
                current_slots["origin"] is not None and current_slots["origin"] != existing_trip.get("origin"),
                bool(current_slots["accommodation_types"]),
                bool(current_slots["dietary_restrictions"]),
                bool(current_slots["travel_styles"]),
                bool(re.search(r"\b(?:replan|update|change|modify|adjust|cheaper|extend|shorten|reduce|increase|make it|instead)\b", message, re.IGNORECASE)),
            ]
        )

    if is_active_existing and (has_replan_changes or approve_plan is False):
        intent = "replan"
    elif _is_semantic_search_request(message, current_slots["destination"], current_slots["days"]) and not is_active_existing:
        intent = "semantic_search"
    elif _is_budget_query(message, current_slots["destination"], current_slots["days"]) and not is_active_existing:
        intent = "budget_query"
    elif _is_weather_query(message, destination, current_slots["days"]) and not is_active_existing:
        intent = "weather_query"
    elif _is_food_query(message, destination, current_slots["days"]) and not is_active_existing:
        intent = "food_query"
    else:
        intent = "trip_planning"

    # 6. HITL Clarification gate for underspecified planning requests
    if intent == "trip_planning" and (destination is None or days is None):
        missing_parts: List[str] = []
        if destination is None:
            missing_parts.append("your destination")
        if days is None:
            missing_parts.append("the number of days")
        missing_text = " and ".join(missing_parts)
        prompt = (
            f"I'd love to plan your trip! Could you please share {missing_text}"
            f"{' (and optionally your origin city and budget)' if destination is None else ' (and optionally your budget)'}?"
        )
        return {
            "intent": "clarification_needed",
            "origin": origin,
            "destination": destination,
            "days": days,
            "budget": budget,
            "currency": currency,
            "travel_dates": travel_dates,
            "travel_styles": travel_styles,
            "dietary_restrictions": dietary_restrictions,
            "accommodation_types": accommodation_types,
            "extracted_preferences": extracted_preferences,
            "tools_to_run": [],
            "tools_used": [],
            "rag_citations": [],
            "transport_options": [],
            "accommodation_options": [],
            "weather_advisory": {},
            "places_found": [],
            "food_recommendations": [],
            "distance_info": {},
            "travel_tips": [],
            "itinerary": [],
            "budget_breakdown": {},
            "reflection_notes": [],
            "replan_count": 0,
            "max_replan_iterations": settings.MAX_REPLAN_ITERATIONS,
            "constraint_passed": False,
            "should_replan": False,
            "requires_hitl": True,
            "hitl_prompt": prompt,
            "status": "clarification_needed",
            "assistant_message": prompt,
        }

    tools_to_run = select_tools_for_intent(intent, message, currency)

    return {
        "intent": intent,
        "origin": origin,
        "destination": destination,
        "days": days,
        "budget": budget,
        "currency": currency,
        "travel_dates": travel_dates,
        "travel_styles": travel_styles,
        "dietary_restrictions": dietary_restrictions,
        "accommodation_types": accommodation_types,
        "extracted_preferences": extracted_preferences,
        "tools_to_run": tools_to_run,
        "tools_used": [],
        "rag_citations": [],
        "transport_options": [],
        "accommodation_options": [],
        "weather_advisory": {},
        "places_found": [],
        "food_recommendations": [],
        "distance_info": {},
        "travel_tips": [],
        "itinerary": [],
        "budget_breakdown": {},
        "reflection_notes": [],
        "replan_count": 0,
        "max_replan_iterations": settings.MAX_REPLAN_ITERATIONS,
        "constraint_passed": False,
        "should_replan": False,
        "requires_hitl": False,
        "hitl_prompt": None,
        "status": "in_progress",
    }


async def research_node(state: TravelAgentState) -> Dict[str, Any]:
    """Retrieve grounded travel knowledge and optional user memory from ChromaDB."""
    intent = state.get("intent", "trip_planning")
    destination = state.get("destination")
    styles = state.get("travel_styles") or []
    dietary = state.get("dietary_restrictions") or []
    message = state.get("message") or ""

    query_parts = [message]
    if destination:
        query_parts.append(destination)
    if styles:
        query_parts.extend(styles)
    if dietary:
        query_parts.extend(dietary)
    query = " ".join(p for p in query_parts if p).strip() or "travel guide"

    # For semantic_search, avoid filtering to a single destination so diverse candidates surface
    dest_filter = None if intent == "semantic_search" else destination

    citations: List[Dict[str, Any]] = []
    try:
        citations = retrieve_travel_knowledge(query=query, top_k=5, destination=dest_filter)
    except Exception as exc:
        logger.warning("RAG retrieval failed: %s", exc)
        citations = []

    tips: List[str] = []
    for item in citations[:4]:
        content = (item.get("content") or "").strip()
        if content:
            first_sentence = content.split(".")[0].strip()
            if first_sentence:
                src = item.get("source") or "knowledge_base"
                tips.append(f"{first_sentence} ({src}).")

    # Optional semantic user memory recall
    user_id = state.get("user_id")
    if user_id:
        try:
            memories = query_user_memory(user_id=user_id, query=query, top_k=3)
            for mem in memories:
                mem_text = (mem.get("content") or mem.get("text") or "").strip()
                if mem_text:
                    tips.append(f"Past preference note: {mem_text}")
        except Exception as exc:
            logger.debug("Semantic user memory lookup skipped: %s", exc)

    return {
        "rag_citations": citations,
        "travel_tips": tips,
    }


async def transport_stay_node(state: TravelAgentState) -> Dict[str, Any]:
    """Invoke transport, hotel, and distance tools based on dynamic selection."""
    tools_to_run = state.get("tools_to_run") or []
    tools_used = list(state.get("tools_used") or [])
    destination = state.get("destination")
    origin = state.get("origin")
    days = int(state.get("days") or 3)
    nights = max(1, days - 1) if days > 1 else 1
    currency = (state.get("currency") or "INR").upper()
    travel_dates = state.get("travel_dates")
    preferred_accom = [a.lower() for a in (state.get("accommodation_types") or [])]

    # Sensible default origin if omitted during intercity planning
    effective_origin = origin or ("Mumbai" if (destination or "").lower() == "delhi" else "Delhi")

    transport_options: List[Dict[str, Any]] = []
    accommodation_options: List[Dict[str, Any]] = []
    distance_info: Dict[str, Any] = {}

    if "flight_search" in tools_to_run and destination:
        res = search_transport(
            origin=effective_origin,
            destination=destination,
            travel_date=travel_dates,
            currency=currency,
        )
        raw_options = list(res.get("options") or [])
        for opt in raw_options:
            enriched = dict(opt)
            if "price_inr" in enriched and enriched["price_inr"] is not None:
                enriched["round_trip_price_inr"] = round(float(enriched["price_inr"]) * 2.0, 2)
            transport_options.append(enriched)
        if "flight_search" not in tools_used:
            tools_used.append("flight_search")

    if "hotel_search" in tools_to_run and destination:
        res = search_hotels(
            city=destination,
            check_in=travel_dates,
            nights=nights,
            currency=currency,
        )
        raw_hotels = list(res.get("options") or [])
        if preferred_accom:
            raw_hotels.sort(
                key=lambda h: (
                    0 if str(h.get("type", "")).lower() in preferred_accom else 1,
                    float(h.get("price_per_night_inr", 999999)),
                )
            )
        accommodation_options = raw_hotels
        if "hotel_search" not in tools_used:
            tools_used.append("hotel_search")

    if "maps_distance" in tools_to_run and destination:
        distance_info = calculate_distance(origin=effective_origin, destination=destination, mode="road")
        if "maps_distance" not in tools_used:
            tools_used.append("maps_distance")

    return {
        "origin": origin or effective_origin,
        "transport_options": transport_options,
        "accommodation_options": accommodation_options,
        "distance_info": distance_info,
        "tools_used": tools_used,
    }


def _extract_destinations_from_text(text: str) -> List[str]:
    """Scan text for canonical known destinations in order of appearance."""
    if not text:
        return []
    lowered = text.lower()
    matches: List[Tuple[int, str]] = []
    seen: set = set()
    for alias, canonical in sorted(KNOWN_DESTINATIONS.items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(r"\b" + re.escape(alias) + r"\b", lowered):
            if canonical not in seen:
                seen.add(canonical)
                matches.append((m.start(), canonical))
    matches.sort(key=lambda item: item[0])
    return [dest for _, dest in matches]


def _extract_destinations_from_citations(citations: List[Dict[str, Any]]) -> List[str]:
    """Extract real destination names from citation metadata and content, ignoring 'general'/'unknown'."""
    candidates: List[str] = []
    for cit in citations:
        meta_dest = _normalize_place_name(cit.get("destination"))
        if meta_dest and meta_dest not in candidates:
            candidates.append(meta_dest)
        content_dests = _extract_destinations_from_text(
            f"{cit.get('source') or ''} {cit.get('content') or ''}"
        )
        for dest in content_dests:
            if dest not in candidates:
                candidates.append(dest)
    return candidates


async def experiences_node(state: TravelAgentState) -> Dict[str, Any]:
    """Invoke weather, places, and food tools based on intent and preferences."""
    intent = state.get("intent", "trip_planning")
    tools_to_run = state.get("tools_to_run") or []
    tools_used = list(state.get("tools_used") or [])
    destination = state.get("destination")
    days = int(state.get("days") or 5)
    travel_dates = state.get("travel_dates")
    styles = state.get("travel_styles") or []
    dietary = state.get("dietary_restrictions") or []
    budget_tier = (state.get("user_preferences") or {}).get("budget_tier")
    msg_lower = (state.get("message") or "").lower()

    exclude_crowded = (
        "peaceful" in styles
        or "fewer crowds" in msg_lower
        or "less crowded" in msg_lower
        or "uncrowded" in msg_lower
        or "quiet" in msg_lower
    )

    weather_advisory: Dict[str, Any] = {}
    places_found: List[Dict[str, Any]] = []
    places_provider: Optional[str] = None
    food_recommendations: List[Dict[str, Any]] = []

    if intent == "semantic_search":
        # Discover candidate destinations from RAG citations (ignoring 'general'/'unknown')
        candidates = _extract_destinations_from_citations(state.get("rag_citations") or [])
        fallback_mountain_dests = ["Munnar", "Rishikesh", "Manali", "Leh-Ladakh"]
        if len(candidates) < 2:
            for fb in fallback_mountain_dests:
                if fb not in candidates:
                    candidates.append(fb)
        candidates = candidates[:4]

        interests = list(styles) if styles else None
        if not interests and ("trek" in msg_lower or "mountain" in msg_lower):
            interests = ["trekking", "scenic", "peaceful"]

        candidate_weather: Dict[str, Any] = {}
        for cand in candidates:
            if "places" in tools_to_run:
                p_res = search_places(destination=cand, interests=interests, exclude_crowded=exclude_crowded)
                cand_places = list(p_res.get("places") or [])
                if not cand_places and (interests or exclude_crowded):
                    cand_places = list(search_places(destination=cand, exclude_crowded=exclude_crowded).get("places") or [])
                places_found.extend(cand_places)
            if "weather" in tools_to_run:
                w_res = get_weather_forecast(destination=cand, travel_date=travel_dates, days=3)
                if w_res.get("status") == "ok":
                    candidate_weather[cand] = w_res
                    if not weather_advisory:
                        weather_advisory = dict(w_res)

        if candidate_weather:
            weather_advisory["candidate_forecasts"] = candidate_weather
        if "places" in tools_to_run and "places" not in tools_used:
            tools_used.append("places")
        if "weather" in tools_to_run and "weather" not in tools_used:
            tools_used.append("weather")
    else:
        if "weather" in tools_to_run and destination:
            weather_advisory = get_weather_forecast(
                destination=destination,
                travel_date=travel_dates,
                days=days,
            )
            if "weather" not in tools_used:
                tools_used.append("weather")

        if "places" in tools_to_run and destination:
            p_res = search_places(
                destination=destination,
                interests=styles or None,
                exclude_crowded=exclude_crowded,
            )
            places_found = list(p_res.get("places") or [])
            places_provider = p_res.get("provider")
            if not places_found and (styles or exclude_crowded):
                fallback_res = search_places(destination=destination)
                places_found = list(fallback_res.get("places") or [])
                places_provider = fallback_res.get("provider") or places_provider
            if "places" not in tools_used:
                tools_used.append("places")

        if "food" in tools_to_run and destination:
            f_res = recommend_food(
                destination=destination,
                dietary_restrictions=dietary or None,
                budget_tier=budget_tier,
            )
            food_recommendations = list(f_res.get("restaurants") or [])
            if not food_recommendations and budget_tier:
                food_recommendations = list(
                    recommend_food(destination=destination, dietary_restrictions=dietary or None).get("restaurants")
                    or []
                )
            if "food" not in tools_used:
                tools_used.append("food")

    return {
        "weather_advisory": weather_advisory,
        "places_found": places_found,
        "places_provider": places_provider,
        "food_recommendations": food_recommendations,
        "tools_used": tools_used,
    }


def _select_transport_inr(
    transport_options: List[Dict[str, Any]],
    target_budget_inr: Optional[float],
    replan_count: int,
) -> Optional[Dict[str, Any]]:
    """Select optimal transport option in INR based on budget and replan iteration."""
    valid = [opt for opt in transport_options if opt.get("price_inr") is not None]
    if not valid:
        return None
    if replan_count > 0:
        return min(valid, key=lambda o: float(o["price_inr"]))

    if target_budget_inr is not None:
        max_round_trip = target_budget_inr * 0.35
        affordable = [o for o in valid if float(o["price_inr"]) * 2.0 <= max_round_trip]
        if affordable:
            # Among affordable options, prefer faster or well-priced option
            return min(affordable, key=lambda o: (float(o.get("duration_hours", 10.0)), float(o["price_inr"])))
        return min(valid, key=lambda o: float(o["price_inr"]))

    # Without budget cap, prefer balanced value
    return min(valid, key=lambda o: float(o.get("duration_hours", 10.0)) * 200.0 + float(o["price_inr"]))


def _select_hotel_inr(
    accommodation_options: List[Dict[str, Any]],
    preferred_types: List[str],
    nights: int,
    target_budget_inr: Optional[float],
    replan_count: int,
) -> Optional[Dict[str, Any]]:
    """Select accommodation in INR respecting preferences or downgrading on replan."""
    valid = [opt for opt in accommodation_options if opt.get("price_per_night_inr") is not None]
    if not valid:
        return None

    if replan_count > 0:
        # Downgrade to hostel / budget hotel / cheapest available
        low_tiers = [o for o in valid if str(o.get("type", "")).lower() in ("hostel", "budget hotel")]
        pool = low_tiers or valid
        return min(pool, key=lambda o: float(o["price_per_night_inr"]))

    pref_lower = {p.lower() for p in preferred_types}
    matching = [o for o in valid if str(o.get("type", "")).lower() in pref_lower] if pref_lower else valid
    pool = matching or valid

    if target_budget_inr is not None:
        max_stay_inr = target_budget_inr * 0.45
        within_stay_cap = [o for o in pool if float(o["price_per_night_inr"]) * nights <= max_stay_inr]
        if within_stay_cap:
            return max(within_stay_cap, key=lambda o: (float(o.get("rating", 0.0)), -float(o["price_per_night_inr"])))
        return min(pool, key=lambda o: float(o["price_per_night_inr"]))

    return max(pool, key=lambda o: float(o.get("rating", 0.0)))


def _build_clustered_itinerary(
    destination: str,
    days: int,
    nights: int,
    places_found: List[Dict[str, Any]],
    food_recommendations: List[Dict[str, Any]],
    selected_transport: Optional[Dict[str, Any]],
    selected_hotel: Optional[Dict[str, Any]],
    daily_food_inr: float,
    replan_count: int,
) -> Tuple[List[Dict[str, Any]], float]:
    """Construct a zone-clustered, slot-aligned day-wise itinerary and return (itinerary, activities_cost_inr)."""
    places = list(places_found)
    if replan_count > 0:
        # Prioritize free or low-fee attractions when trimming budget
        places.sort(key=lambda p: (float(p.get("entry_fee_inr", 0.0)), str(p.get("zone", ""))))

    # Group places by zone preserving order
    zone_order: List[str] = []
    by_zone: Dict[str, List[Dict[str, Any]]] = {}
    for place in places:
        zone = str(place.get("zone") or destination)
        if zone not in by_zone:
            zone_order.append(zone)
            by_zone[zone] = []
        by_zone[zone].append(place)

    if not zone_order:
        zone_order = [destination]
        by_zone[destination] = []

    used_ids: set = set()
    itinerary: List[Dict[str, Any]] = []
    total_activities_inr = 0.0

    hotel_name = selected_hotel.get("name", "local stay") if selected_hotel else "local stay"
    hotel_per_night_inr = float(selected_hotel.get("price_per_night_inr", 0.0)) if selected_hotel else 0.0
    transport_desc = (
        f"{selected_transport.get('carrier', '')} ({selected_transport.get('mode', 'transport')})".strip()
        if selected_transport
        else "intercity transfer"
    )

    def _pick_place(target_zone: str, slot_name: str) -> Optional[Dict[str, Any]]:
        # 1. Same zone, matching best_slot, unused
        for p in by_zone.get(target_zone, []):
            pid = p.get("id") or p.get("name")
            if pid not in used_ids and str(p.get("best_slot", "")).lower() == slot_name:
                used_ids.add(pid)
                return p
        # 2. Same zone, any slot, unused
        for p in by_zone.get(target_zone, []):
            pid = p.get("id") or p.get("name")
            if pid not in used_ids:
                used_ids.add(pid)
                return p
        # 3. Adjacent/other zone, matching best_slot, unused
        for z in zone_order:
            for p in by_zone.get(z, []):
                pid = p.get("id") or p.get("name")
                if pid not in used_ids and str(p.get("best_slot", "")).lower() == slot_name:
                    used_ids.add(pid)
                    return p
        # 4. Any unused place
        for z in zone_order:
            for p in by_zone.get(z, []):
                pid = p.get("id") or p.get("name")
                if pid not in used_ids:
                    used_ids.add(pid)
                    return p
        return None

    def _format_place(p: Dict[str, Any]) -> str:
        hours = p.get("opening_hours")
        hours_str = f" [{hours}]" if hours else ""
        fee = float(p.get("entry_fee_inr", 0.0))
        fee_str = f" (Entry: INR {int(fee)})" if fee > 0 else " (Free entry)"
        return f"{p.get('name')} in {p.get('zone', destination)}{hours_str}{fee_str}"

    for day_idx in range(1, days + 1):
        zone_idx = min(len(zone_order) - 1, ((day_idx - 1) * len(zone_order)) // days)
        primary_zone = zone_order[zone_idx]
        day_entry_fees = 0.0
        day_places: List[Dict[str, Any]] = []

        # Morning
        if day_idx == 1:
            p_morn = _pick_place(primary_zone, "morning")
            if p_morn:
                day_places.append(p_morn)
                day_entry_fees += float(p_morn.get("entry_fee_inr", 0.0))
                morning_text = f"Arrive via {transport_desc}, check in at {hotel_name}, then visit {_format_place(p_morn)}."
            else:
                morning_text = f"Arrive via {transport_desc} and check in at {hotel_name}."
        else:
            p_morn = _pick_place(primary_zone, "morning")
            if p_morn:
                day_places.append(p_morn)
                day_entry_fees += float(p_morn.get("entry_fee_inr", 0.0))
                morning_text = f"Explore {_format_place(p_morn)}."
            else:
                morning_text = f"Morning nature walk and scenic views around {primary_zone}."

        # Afternoon
        p_aft = _pick_place(primary_zone, "afternoon")
        if p_aft:
            day_places.append(p_aft)
            day_entry_fees += float(p_aft.get("entry_fee_inr", 0.0))
            afternoon_text = f"Visit {_format_place(p_aft)}."
        else:
            afternoon_text = f"Leisure exploration and local sightseeing in {primary_zone}."

        # Evening
        if day_idx == days and days > 1:
            evening_text = f"Evening local market stroll in {primary_zone} and depart via return {transport_desc}."
        else:
            p_eve = _pick_place(primary_zone, "evening")
            if p_eve:
                day_places.append(p_eve)
                day_entry_fees += float(p_eve.get("entry_fee_inr", 0.0))
                evening_text = f"Unwind at {_format_place(p_eve)}."
            else:
                evening_text = f"Sunset promenade and dinner in {primary_zone}."

        total_activities_inr += day_entry_fees

        # Meals
        meals: List[str] = []
        if food_recommendations:
            r1 = food_recommendations[(day_idx - 1) % len(food_recommendations)]
            r2 = food_recommendations[day_idx % len(food_recommendations)]
            meals.append(f"Lunch: {r1.get('name')} ({r1.get('zone', primary_zone)}) - try {', '.join((r1.get('must_try') or [])[:2]) or r1.get('cuisine', 'local fare')}")
            if r2.get("name") != r1.get("name"):
                meals.append(f"Dinner: {r2.get('name')} ({r2.get('zone', primary_zone)}) - try {', '.join((r2.get('must_try') or [])[:2]) or r2.get('cuisine', 'local fare')}")
            else:
                meals.append(f"Dinner: Local eatery in {primary_zone}")
        else:
            meals = [f"Lunch in {primary_zone}", f"Dinner in {primary_zone}"]

        stay_share = hotel_per_night_inr if (day_idx <= nights) else 0.0
        estimated_day_cost = round(stay_share + daily_food_inr + day_entry_fees, 2)

        itinerary.append(
            {
                "day": day_idx,
                "title": f"Day {day_idx}: {primary_zone} Highlights",
                "zone": primary_zone,
                "morning": morning_text,
                "afternoon": afternoon_text,
                "evening": evening_text,
                "meals": meals,
                "estimated_day_cost": estimated_day_cost,
                "notes": f"Clustered in {primary_zone} to minimize backtracking.",
            }
        )

    return itinerary, round(total_activities_inr, 2)


async def optimizer_node(state: TravelAgentState) -> Dict[str, Any]:
    """Optimize transport, stay, itinerary clustering, and budget strictly in INR."""
    intent = state.get("intent", "trip_planning")
    tools_used = list(state.get("tools_used") or [])
    currency = "INR"

    # Non-itinerary intents
    if intent in ("semantic_search", "weather_query", "food_query"):
        return {
            "itinerary": [],
            "budget_breakdown": {},
            "tools_used": tools_used,
        }

    if intent == "budget_query":
        message = state.get("message") or ""
        fx_match = re.search(
            r"(-?[\d,]+(?:\.\d+)?)\s*(k)?\s*([A-Za-z]{3})\s+(?:to|in)\s+([A-Za-z]{3})\b",
            message,
            re.IGNORECASE,
        )
        if fx_match:
            return {
                "itinerary": [],
                "budget_breakdown": {
                    "tool_name": "budget_estimator",
                    "mocked": True,
                    "status": "error",
                    "currency": "INR",
                    "error": "Only INR currency is supported; currency conversion is not enabled.",
                },
                "tools_used": tools_used,
            }

        # General budget estimation query in INR
        days = int(state.get("days") or 4)
        nights = max(1, days - 1) if days > 1 else 1
        target_budget = state.get("budget")
        target_inr = float(target_budget) if target_budget is not None else None
        bd = estimate_budget(
            transport_cost=3000.0,
            hotel_cost_per_night=1800.0,
            nights=nights,
            daily_food_cost=800.0,
            activities_cost=1500.0,
            target_budget=target_inr,
            currency="INR",
        )
        if "budget_estimator" not in tools_used:
            tools_used.append("budget_estimator")
        return {
            "itinerary": [],
            "budget_breakdown": bd,
            "tools_used": tools_used,
        }

    # Trip planning / replanning
    destination = state.get("destination") or "Manali"
    days = max(1, int(state.get("days") or 3))
    nights = max(1, days - 1) if days > 1 else 1
    budget = state.get("budget")
    replan_count = int(state.get("replan_count") or 0)

    target_budget_inr: Optional[float] = float(budget) if budget is not None else None

    transport_options = list(state.get("transport_options") or [])
    accommodation_options = list(state.get("accommodation_options") or [])
    places_found = list(state.get("places_found") or [])
    food_recommendations = list(state.get("food_recommendations") or [])
    preferred_accom = list(state.get("accommodation_types") or [])

    selected_transport = _select_transport_inr(transport_options, target_budget_inr, replan_count)
    selected_hotel = _select_hotel_inr(
        accommodation_options, preferred_accom, nights, target_budget_inr, replan_count
    )

    transport_cost_inr = round(float(selected_transport["price_inr"]) * 2.0, 2) if selected_transport else 0.0
    hotel_per_night_inr = float(selected_hotel["price_per_night_inr"]) if selected_hotel else 0.0

    # Compute daily food cost in INR
    if food_recommendations:
        meal_costs = [float(r.get("avg_meal_cost_inr", 400.0)) for r in food_recommendations]
        if replan_count > 0:
            daily_food_inr = round(min(meal_costs) * 2.0, 2)
        else:
            avg_meal = sum(meal_costs[:3]) / len(meal_costs[:3])
            daily_food_inr = round(avg_meal * 2.0, 2)
    else:
        daily_food_inr = 500.0 if replan_count > 0 else 800.0

    itinerary, activities_cost_inr = _build_clustered_itinerary(
        destination=destination,
        days=days,
        nights=nights,
        places_found=places_found,
        food_recommendations=food_recommendations,
        selected_transport=selected_transport,
        selected_hotel=selected_hotel,
        daily_food_inr=daily_food_inr,
        replan_count=replan_count,
    )

    budget_breakdown = estimate_budget(
        transport_cost=transport_cost_inr,
        hotel_cost_per_night=hotel_per_night_inr,
        nights=nights,
        daily_food_cost=daily_food_inr,
        activities_cost=activities_cost_inr,
        buffer_ratio=0.10,
        target_budget=target_budget_inr,
        currency="INR",
    )
    if selected_transport:
        budget_breakdown["selected_transport"] = f"{selected_transport.get('carrier')} ({selected_transport.get('mode')})"
    if selected_hotel:
        budget_breakdown["selected_hotel"] = f"{selected_hotel.get('name')} ({selected_hotel.get('type')})"

    if "budget_estimator" not in tools_used:
        tools_used.append("budget_estimator")

    return {
        "itinerary": itinerary,
        "budget_breakdown": budget_breakdown,
        "tools_used": tools_used,
    }


def _compose_non_itinerary_response(state: TravelAgentState) -> str:
    """Compose grounded deterministic summary for non-itinerary intents."""
    intent = state.get("intent")
    citations = state.get("rag_citations") or []

    if intent == "semantic_search":
        places = state.get("places_found") or []
        weather = state.get("weather_advisory") or {}
        candidate_forecasts = weather.get("candidate_forecasts") or {}

        # Group places by destination and rank by citation relevance + matching places count
        dest_scores: Dict[str, float] = {}
        dest_reasons: Dict[str, List[str]] = {}
        for cit in citations:
            cit_dests: List[str] = []
            meta_dest = _normalize_place_name(cit.get("destination"))
            if meta_dest:
                cit_dests.append(meta_dest)
            for content_dest in _extract_destinations_from_text(
                f"{cit.get('source') or ''} {cit.get('content') or ''}"
            ):
                if content_dest not in cit_dests:
                    cit_dests.append(content_dest)
            snippet = (cit.get("content") or "").split(".")[0].strip()
            for d in cit_dests:
                dest_scores[d] = dest_scores.get(d, 0.0) + float(cit.get("score", 0.5))
                if snippet:
                    dest_reasons.setdefault(d, []).append(snippet)

        dest_places: Dict[str, List[Dict[str, Any]]] = {}
        for p in places:
            d = _normalize_place_name(p.get("destination"))
            if not d:
                continue
            dest_places.setdefault(d, []).append(p)
            crowd_bonus = 0.2 if p.get("crowd_level") == "low" else 0.05
            dest_scores[d] = dest_scores.get(d, 0.0) + crowd_bonus

        ranked = sorted(dest_scores.items(), key=lambda kv: -kv[1])[:4]
        if not ranked:
            return (
                "Based on our travel knowledge base, consider Munnar, Rishikesh, offbeat Manali trails, "
                "or Leh-Ladakh for peaceful mountain trekking with fewer crowds."
            )

        lines = ["Here are the top recommended destinations matching your criteria:"]
        for idx, (dest_name, _) in enumerate(ranked, start=1):
            p_list = dest_places.get(dest_name, [])
            spot_names = ", ".join(p.get("name", "") for p in p_list[:3] if p.get("name"))
            w_info = candidate_forecasts.get(dest_name) or {}
            w_note = (
                f" | Weather: {w_info.get('condition')} ({w_info.get('temp_min_c')}-{w_info.get('temp_max_c')}C)"
                if w_info
                else ""
            )
            reason = (dest_reasons.get(dest_name) or ["Great trekking and scenic mountain views"])[0]
            spot_part = f" | Top low-crowd spots: {spot_names}" if spot_names else ""
            lines.append(f"{idx}. **{dest_name}**: {reason}.{spot_part}{w_note}")

        if citations:
            srcs = ", ".join(sorted({str(c.get("source")) for c in citations[:3] if c.get("source")}))
            if srcs:
                lines.append(f"Grounded sources: {srcs}")
        return "\n".join(lines)

    if intent == "budget_query":
        bd = state.get("budget_breakdown") or {}
        if bd.get("status") == "error":
            return str(bd.get("error") or "Currency conversion or budget calculation failed due to invalid input.")
        if "converted_amount" in bd:
            return (
                f"{bd.get('original_amount')} {bd.get('from_currency')} equals "
                f"{bd.get('converted_amount')} {bd.get('to_currency')} (rate: {bd.get('rate')})."
            )
        return (
            f"Estimated trip total: {bd.get('total')} {bd.get('currency', 'INR')} "
            f"(Transport: {bd.get('transport')}, Stay: {bd.get('accommodation')}, "
            f"Food: {bd.get('food')}, Activities: {bd.get('activities')}, Buffer: {bd.get('buffer')})."
        )

    if intent == "weather_query":
        w = state.get("weather_advisory") or {}
        dest = state.get("destination") or w.get("destination") or "your destination"
        if w.get("status") != "ok":
            return f"Weather advisory for {dest} is currently unavailable."
        tips = "; ".join((w.get("packing_tips") or [])[:3])
        return (
            f"Weather in {dest} ({w.get('season', 'current season')}): {w.get('condition')}, "
            f"{w.get('temp_min_c')}C to {w.get('temp_max_c')}C, precipitation risk: {w.get('precipitation_risk')}. "
            f"Advisory: {w.get('advisory')} Packing tips: {tips}."
        )

    if intent == "food_query":
        foods = state.get("food_recommendations") or []
        dest = state.get("destination") or "your destination"
        if not foods:
            return f"No specific restaurant listings found for {dest}."
        items = [
            f"{r.get('name')} ({r.get('zone')}, ~INR {r.get('avg_meal_cost_inr')}/meal; try {', '.join((r.get('must_try') or [])[:2])})"
            for r in foods[:5]
        ]
        return f"Recommended dining options in {dest}: " + "; ".join(items) + "."

    return "Request completed."


async def reflection_node(state: TravelAgentState) -> Dict[str, Any]:
    """Validate constraints, trigger bounded replanning, or finalize/request HITL approval."""
    settings = get_settings()
    intent = state.get("intent", "trip_planning")
    notes = list(state.get("reflection_notes") or [])

    # Non-itinerary intents skip itinerary/stay checks
    if intent in ("semantic_search", "budget_query", "weather_query", "food_query"):
        bd = state.get("budget_breakdown") or {}
        if intent == "budget_query" and bd.get("status") == "error":
            notes.append(f"Budget/currency query error: {bd.get('error', 'Invalid input')}")
        else:
            notes.append(f"Completed {intent} query with grounded tool/RAG results.")
        summary = _compose_non_itinerary_response(state)
        return {
            "reflection_notes": notes,
            "constraint_passed": not (intent == "budget_query" and bd.get("status") == "error"),
            "should_replan": False,
            "requires_hitl": False,
            "hitl_prompt": None,
            "status": "completed",
            "assistant_message": summary,
        }

    # Trip planning / replanning checks
    days = int(state.get("days") or 3)
    budget = state.get("budget")
    currency = (state.get("currency") or "INR").upper()
    itinerary = state.get("itinerary") or []
    bd = state.get("budget_breakdown") or {}
    total_cost = float(bd.get("total", 0.0))
    dietary = [d.lower() for d in (state.get("dietary_restrictions") or [])]
    accom_prefs = [a.lower() for a in (state.get("accommodation_types") or [])]
    food_recs = state.get("food_recommendations") or []
    selected_hotel_desc = str(bd.get("selected_hotel") or "").lower()
    replan_count = int(state.get("replan_count") or 0)
    max_replan = int(state.get("max_replan_iterations") or settings.MAX_REPLAN_ITERATIONS)

    # 1. Budget check
    budget_ok = True if budget is None else (total_cost <= float(budget))
    # 2. Coverage check
    coverage_ok = len(itinerary) == days
    # 3. Personalization check
    diet_ok = True
    if dietary and food_recs:
        diet_ok = all(
            any(d in [opt.lower() for opt in (r.get("dietary_options") or [])] for d in dietary)
            for r in food_recs
        )
    accom_ok = True
    if accom_prefs and selected_hotel_desc:
        accom_ok = any(a in selected_hotel_desc for a in accom_prefs)
    # 4. Route logic check (avoid excessive same-zone ping-pong)
    route_ok = True
    if len(itinerary) >= 3:
        zones = [day.get("zone") for day in itinerary]
        # Flag only if a previously left zone is revisited unnecessarily while multiple unique zones exist
        unique_zones = len(set(zones))
        if unique_zones >= 2 and any(zones[i] == zones[i + 2] and zones[i] != zones[i + 1] for i in range(len(zones) - 2)):
            route_ok = False

    if not budget_ok:
        if replan_count < max_replan:
            next_replan = replan_count + 1
            notes.append(
                f"Iteration {next_replan}: Estimated cost {total_cost:.2f} {currency} exceeds budget "
                f"{float(budget):.2f} {currency}. Replanning with lower-cost transport, stay, and free activities."
            )
            return {
                "replan_count": next_replan,
                "reflection_notes": notes,
                "constraint_passed": False,
                "should_replan": True,
                "requires_hitl": False,
            }

        # Reached max_replan_iterations and still over budget -> HITL approval checkpoint
        threshold = round(float(budget) * settings.HITL_BUDGET_THRESHOLD_MULTIPLIER, 2)
        exceeds_threshold = total_cost > threshold
        notes.append(
            f"Budget constraint unresolved after {replan_count} replanning attempts: "
            f"minimum feasible cost is {total_cost:.2f} {currency} vs budget {float(budget):.2f} {currency} "
            f"(HITL threshold: {threshold:.2f} {currency}). Requesting user approval."
        )
        hitl_prompt = (
            f"The minimum feasible cost for your {days}-day {state.get('destination')} trip is "
            f"{total_cost:.2f} {currency}, which exceeds your {float(budget):.2f} {currency} budget"
            f"{f' (and the {threshold:.2f} {currency} threshold)' if exceeds_threshold else ''}. "
            "Would you like to approve this plan or revise your budget/duration?"
        )
        return {
            "reflection_notes": notes,
            "constraint_passed": False,
            "should_replan": False,
            "requires_hitl": True,
            "hitl_prompt": hitl_prompt,
            "status": "awaiting_approval",
            "assistant_message": hitl_prompt,
        }

    # Budget satisfied (or no budget cap)
    weather_provider = (state.get("weather_advisory") or {}).get("provider")
    places_provider = state.get("places_provider")
    provider_parts: List[str] = []
    if places_provider:
        provider_parts.append(f"places={places_provider}")
    if weather_provider:
        provider_parts.append(f"weather={weather_provider}")
    provider_note = f" | Sources: {', '.join(provider_parts)}" if provider_parts else ""

    notes.append(
        f"Constraints verified: {len(itinerary)}/{days} days covered"
        + (f", total {total_cost:.2f} {currency} within budget {float(budget):.2f} {currency}" if budget is not None else "")
        + (", dietary preferences matched" if dietary and diet_ok else "")
        + (", accommodation preference matched" if accom_prefs and accom_ok else (", accommodation adjusted for budget" if accom_prefs else ""))
        + (", zone-clustered route" if route_ok else ", multi-zone route noted")
        + provider_note
        + "."
    )

    existing_trip = state.get("existing_trip")
    is_replan = (intent == "replan") or (
        existing_trip is not None and existing_trip.get("status") != "clarification_needed"
    )
    final_status = "replanned" if is_replan else "draft"

    dest = state.get("destination") or "your destination"
    orig = state.get("origin") or "Delhi"
    weather = state.get("weather_advisory") or {}
    citations = state.get("rag_citations") or []

    # Optional LLM polish while keeping deterministic summary as reliable baseline
    deterministic_msg = (
        f"Here is your {days}-day {orig} to {dest} itinerary ({final_status}):\n"
        f"- **Transport & Stay**: {bd.get('selected_transport', 'Standard transport')} | "
        f"{bd.get('selected_hotel', 'Selected stay')}\n"
        f"- **Total Estimated Budget**: {total_cost:.2f} {currency}"
        + (f" (within your {float(budget):.2f} {currency} budget)" if budget is not None else "")
        + "\n"
        f"- **Weather**: {weather.get('condition', 'Pleasant')} "
        f"({weather.get('temp_min_c', '-')}-{weather.get('temp_max_c', '-')}C)\n"
        f"- **Highlights**: "
        + "; ".join(str(d.get("title") or f"Day {d.get('day')}") for d in itinerary)
    )
    if citations:
        srcs = ", ".join(sorted({str(c.get("source")) for c in citations[:3] if c.get("source")}))
        if srcs:
            deterministic_msg += f"\n- **Grounded Sources**: {srcs}"

    llm_summary = await invoke_llm_text(
        prompt=(
            f"Summarize this verified {days}-day trip from {orig} to {dest} concisely in 3-5 sentences, "
            f"preserving exact total cost ({total_cost:.2f} {currency}), transport ({bd.get('selected_transport')}), "
            f"hotel ({bd.get('selected_hotel')}), and weather ({weather.get('condition')}). "
            f"Itinerary titles: {[d.get('title') for d in itinerary]}."
        )
    )

    return {
        "reflection_notes": notes,
        "constraint_passed": coverage_ok and budget_ok,
        "should_replan": False,
        "requires_hitl": False,
        "hitl_prompt": None,
        "status": final_status,
        "assistant_message": llm_summary or deterministic_msg,
    }
