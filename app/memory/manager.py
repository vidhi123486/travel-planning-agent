"""Short-term conversational memory and long-term user preference manager."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ConversationMessage, Trip, User, UserPreference


def _merge_unique(existing: Optional[List[str]], additions: Optional[List[str]]) -> List[str]:
    """Merge string lists preserving order and case-insensitive uniqueness."""
    seen = {item.lower() for item in (existing or [])}
    merged = list(existing or [])
    for item in additions or []:
        cleaned = item.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            merged.append(cleaned)
    return merged


class MemoryManager:
    """Manages short-term conversation context, long-term preferences, and trip history."""

    async def get_or_create_user(
        self,
        session: AsyncSession,
        user_id: str,
    ) -> User:
        """Fetch an existing user or create a new one with empty preferences."""
        result = await session.execute(select(User).where(User.user_id == user_id))
        user = result.scalar_one_or_none()
        if user is None:
            user = User(
                user_id=user_id,
                preferred_currency="INR",
            )
            session.add(user)
            prefs = UserPreference(user_id=user_id)
            session.add(prefs)
            await session.commit()
            await session.refresh(user)
        return user

    async def get_preferences(self, session: AsyncSession, user_id: str) -> Dict[str, Any]:
        """Return structured long-term preferences for a user."""
        await self.get_or_create_user(session, user_id)
        result = await session.execute(
            select(UserPreference).where(UserPreference.user_id == user_id)
        )
        prefs = result.scalar_one_or_none()
        user_res = await session.execute(select(User).where(User.user_id == user_id))
        user = user_res.scalar_one()

        if prefs is None:
            return {
                "preferred_currency": user.preferred_currency,
                "preferred_destinations": [],
                "travel_styles": [],
                "budget_tier": None,
                "dietary_restrictions": [],
                "accommodation_types": [],
                "past_feedback": [],
            }

        return {
            "preferred_currency": user.preferred_currency,
            "preferred_destinations": prefs.preferred_destinations or [],
            "travel_styles": prefs.travel_styles or [],
            "budget_tier": prefs.budget_tier,
            "dietary_restrictions": prefs.dietary_restrictions or [],
            "accommodation_types": prefs.accommodation_types or [],
            "past_feedback": prefs.past_feedback or [],
        }

    async def update_preferences(
        self,
        session: AsyncSession,
        user_id: str,
        updates: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Merge newly observed preferences into long-term storage."""
        await self.get_or_create_user(session, user_id)
        result = await session.execute(
            select(UserPreference).where(UserPreference.user_id == user_id)
        )
        prefs = result.scalar_one_or_none()
        if prefs is None:
            prefs = UserPreference(user_id=user_id)
            session.add(prefs)

        if updates.get("preferred_destinations"):
            prefs.preferred_destinations = _merge_unique(
                prefs.preferred_destinations, updates["preferred_destinations"]
            )
        if updates.get("travel_styles"):
            prefs.travel_styles = _merge_unique(
                prefs.travel_styles, updates["travel_styles"]
            )
        if updates.get("budget_tier"):
            prefs.budget_tier = updates["budget_tier"]
        if updates.get("dietary_restrictions"):
            prefs.dietary_restrictions = _merge_unique(
                prefs.dietary_restrictions, updates["dietary_restrictions"]
            )
        if updates.get("accommodation_types"):
            prefs.accommodation_types = _merge_unique(
                prefs.accommodation_types, updates["accommodation_types"]
            )
        if updates.get("past_feedback"):
            prefs.past_feedback = _merge_unique(
                prefs.past_feedback, updates["past_feedback"]
            )

        await session.commit()
        return await self.get_preferences(session, user_id)

    async def save_message(
        self,
        session: AsyncSession,
        session_id: str,
        user_id: str,
        role: str,
        content: str,
        trip_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ConversationMessage:
        """Persist a conversation message."""
        msg = ConversationMessage(
            session_id=session_id,
            user_id=user_id,
            trip_id=trip_id,
            role=role,
            content=content,
            metadata_json=metadata or {},
        )
        session.add(msg)
        await session.commit()
        await session.refresh(msg)
        return msg

    async def get_recent_messages(
        self,
        session: AsyncSession,
        session_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Retrieve recent messages for short-term conversational context."""
        result = await session.execute(
            select(ConversationMessage)
            .where(ConversationMessage.session_id == session_id)
            .order_by(ConversationMessage.id.desc())
            .limit(limit)
        )
        rows = list(reversed(result.scalars().all()))
        return [
            {
                "role": row.role,
                "content": row.content,
                "trip_id": row.trip_id,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ]

    async def save_trip(
        self,
        session: AsyncSession,
        trip_id: str,
        user_id: str,
        session_id: str,
        origin: Optional[str],
        destination: Optional[str],
        days: Optional[int],
        budget: Optional[float],
        currency: str,
        status: str,
        itinerary: List[Dict[str, Any]],
        budget_breakdown: Dict[str, Any],
        reflection_notes: List[str],
    ) -> Trip:
        """Create or update a trip record."""
        result = await session.execute(select(Trip).where(Trip.trip_id == trip_id))
        trip = result.scalar_one_or_none()
        if trip is None:
            trip = Trip(
                trip_id=trip_id,
                user_id=user_id,
                session_id=session_id,
                origin=origin,
                destination=destination,
                days=days,
                budget=budget,
                currency=currency,
                status=status,
                itinerary_json=itinerary,
                budget_breakdown_json=budget_breakdown,
                reflection_notes=reflection_notes,
            )
            session.add(trip)
        else:
            trip.origin = origin or trip.origin
            trip.destination = destination or trip.destination
            trip.days = days or trip.days
            trip.budget = budget if budget is not None else trip.budget
            trip.currency = currency or trip.currency
            trip.status = status
            trip.itinerary_json = itinerary
            trip.budget_breakdown_json = budget_breakdown
            trip.reflection_notes = reflection_notes
        await session.commit()
        await session.refresh(trip)
        return trip

    async def get_trip(self, session: AsyncSession, trip_id: str) -> Optional[Trip]:
        """Fetch a single trip by ID."""
        result = await session.execute(select(Trip).where(Trip.trip_id == trip_id))
        return result.scalar_one_or_none()

    async def get_history(
        self,
        session: AsyncSession,
        user_id: str,
        session_id: Optional[str] = None,
        trip_id: Optional[str] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        """Fetch user preferences, conversation messages, and trips."""
        prefs = await self.get_preferences(session, user_id)

        msg_query = select(ConversationMessage).where(ConversationMessage.user_id == user_id)
        if session_id:
            msg_query = msg_query.where(ConversationMessage.session_id == session_id)
        if trip_id:
            msg_query = msg_query.where(ConversationMessage.trip_id == trip_id)
        msg_query = msg_query.order_by(ConversationMessage.id.asc()).limit(limit)

        msg_rows = (await session.execute(msg_query)).scalars().all()
        messages = [
            {
                "id": m.id,
                "session_id": m.session_id,
                "trip_id": m.trip_id,
                "role": m.role,
                "content": m.content,
                "metadata": m.metadata_json or {},
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in msg_rows
        ]

        trip_query = select(Trip).where(Trip.user_id == user_id)
        if session_id:
            trip_query = trip_query.where(Trip.session_id == session_id)
        if trip_id:
            trip_query = trip_query.where(Trip.trip_id == trip_id)
        trip_query = trip_query.order_by(Trip.updated_at.desc()).limit(limit)

        trip_rows = (await session.execute(trip_query)).scalars().all()
        trips = [
            {
                "trip_id": t.trip_id,
                "session_id": t.session_id,
                "origin": t.origin,
                "destination": t.destination,
                "days": t.days,
                "budget": t.budget,
                "currency": t.currency,
                "status": t.status,
                "itinerary": t.itinerary_json or [],
                "budget_breakdown": t.budget_breakdown_json or {},
                "reflection_notes": t.reflection_notes or [],
                "created_at": t.created_at.isoformat() if t.created_at else None,
                "updated_at": t.updated_at.isoformat() if t.updated_at else None,
            }
            for t in trip_rows
        ]

        return {
            "user_id": user_id,
            "preferences": prefs,
            "messages": messages,
            "trips": trips,
        }
