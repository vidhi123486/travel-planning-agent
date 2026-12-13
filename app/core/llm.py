"""LLM provider factory with graceful offline/mock fallback."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def _is_valid_key(key: str) -> bool:
    """Check whether an API key is configured and non-placeholder."""
    return bool(key and not key.startswith("your-") and len(key.strip()) > 10)


def get_llm(temperature: float = 0.2) -> Optional[BaseChatModel]:
    """Return a configured LangChain chat model, or None in offline/mock mode."""
    settings = get_settings()
    provider = settings.LLM_PROVIDER.lower().strip()

    if provider == "mock":
        return None

    if provider == "gemini" and _is_valid_key(settings.GEMINI_API_KEY):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=settings.GEMINI_MODEL,
                google_api_key=settings.GEMINI_API_KEY,
                temperature=temperature,
            )
        except Exception as exc:
            logger.warning("Failed to initialize Gemini LLM: %s", exc)
            return None

    if provider == "openai" and _is_valid_key(settings.OPENAI_API_KEY):
        try:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=settings.OPENAI_MODEL,
                api_key=settings.OPENAI_API_KEY,
                temperature=temperature,
            )
        except Exception as exc:
            logger.warning("Failed to initialize OpenAI LLM: %s", exc)
            return None

    return None


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text_val = block.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return json.dumps(content)


async def invoke_llm_text(
    prompt: str,
    system_prompt: str = "You are an expert AI travel planner.",
    temperature: float = 0.2,
) -> Optional[str]:
    """Invoke the configured LLM asynchronously and return text, or None if unavailable."""
    llm = get_llm(temperature=temperature)
    if llm is None:
        return None
    try:
        response = await llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]
        )
        text = _extract_text_content(response.content).strip()
        return text or None
    except Exception as exc:
        logger.warning("LLM invocation failed, falling back to deterministic logic: %s", exc)
        return None


async def invoke_llm_json(
    prompt: str,
    system_prompt: str = "Return strictly valid JSON with no markdown fences.",
    temperature: float = 0.1,
) -> Optional[Dict[str, Any]]:
    """Invoke the configured LLM and parse a JSON object, or return None on failure."""
    raw = await invoke_llm_text(prompt, system_prompt=system_prompt, temperature=temperature)
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None
