"""LLM-backed extraction of durable facts from a conversation turn.

The extractor takes a single (user, assistant) exchange and asks a small
local model to distill any long-term, user-specific facts worth remembering.
It is deliberately defensive: extraction runs on a background thread far from
the request path, so *any* failure — a dropped Ollama connection, a timeout, a
``BrokenPipeError`` when the client went away, or simply unparseable output —
must degrade to "no facts" rather than propagate.
"""

from __future__ import annotations

import json
import logging
from typing import Any, List, Optional

from openjarvis.core.types import Message, Role

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM_PROMPT = (
    "Eres un extractor riguroso de recuerdos a largo plazo sobre el usuario. "
    "Analiza el intercambio y guarda únicamente información que el usuario "
    "haya afirmado explícitamente sobre sí mismo.\n\n"
    "REGLAS OBLIGATORIAS:\n"
    "- Distingue siempre los mensajes del usuario de los del asistente. "
    "Nunca atribuyas al usuario información dicha únicamente por el asistente.\n"
    "- No inventes ni deduzcas nombres, edad, género, identidad, gustos, "
    "preferencias, relaciones ni experiencias.\n"
    "- No conviertas bromas, preguntas, hipótesis, ejemplos o juegos de rol "
    "en hechos personales.\n"
    "- No guardes emociones pasajeras, actividades puntuales ni intenciones "
    "que solo se refieran al momento actual.\n"
    "- Guarda preferencias, objetivos, proyectos y datos personales solo "
    "cuando sean claros y útiles en conversaciones futuras.\n"
    "- No guardes información sobre el asistente como si fuera información "
    "del usuario.\n"
    "- Evita repetir recuerdos ya expresados con otras palabras.\n"
    "- Escribe los recuerdos en español, de forma breve y neutral.\n"
    "- Si existe cualquier duda sobre si un dato es cierto, no lo guardes.\n\n"
    "Devuelve EXCLUSIVAMENTE un array JSON de cadenas cortas, cada una de "
    "menos de 200 caracteres. Si no hay información suficientemente fiable, "
    "devuelve []. No incluyas explicaciones."
)


class FactExtractor:
    """Extract memory-worthy facts from a conversation turn via an engine."""

    def __init__(
        self,
        engine: Any,
        model: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        max_facts_per_turn: int = 10,
        max_fact_chars: int = 200,
        system_prompt: Optional[str] = None,
    ) -> None:
        self._engine = engine
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_facts_per_turn = max_facts_per_turn
        self._max_fact_chars = max_fact_chars
        self._system_prompt = system_prompt or _DEFAULT_SYSTEM_PROMPT

    def extract(self, user_text: str, assistant_text: str = "") -> List[str]:
        """Return durable facts from the exchange. Never raises."""
        user_text = (user_text or "").strip()
        if not user_text:
            return []

        # Only user-authored text is eligible as a source of personal facts.
        # Assistant output is deliberately excluded to prevent self-generated
        # claims from becoming memories about the user.
        exchange = f"User: {user_text}"

        messages = [
            Message(role=Role.SYSTEM, content=self._system_prompt),
            Message(role=Role.USER, content=exchange),
        ]

        try:
            result = self._engine.generate(
                messages,
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        except BrokenPipeError:
            # The classic failure mode: the model call's transport died.
            # Extraction is best-effort, so swallow it.
            logger.debug("Memory extraction aborted: broken pipe", exc_info=True)
            return []
        except Exception:  # noqa: BLE001 — extraction must never crash the worker
            logger.debug("Memory extraction failed", exc_info=True)
            return []

        if isinstance(result, dict):
            content = result.get("content", "") or ""
        else:
            content = str(result)

        return self._parse(content)

    # -- parsing ------------------------------------------------------------

    def _parse(self, content: str) -> List[str]:
        """Parse model output into a clean, deduped, capped list of facts."""
        if not content or not content.strip():
            return []

        raw = self._coerce_to_list(content)

        facts: List[str] = []
        seen: set[str] = set()
        for item in raw:
            fact = self._clean_fact(item)
            if not fact:
                continue
            key = fact.lower()
            if key in seen:
                continue
            seen.add(key)
            facts.append(fact)
            if len(facts) >= self._max_facts_per_turn:
                break
        return facts

    def _coerce_to_list(self, content: str) -> List[str]:
        """Accept only a valid JSON array containing strings."""
        try:
            parsed = json.loads(content.strip())
        except (json.JSONDecodeError, ValueError):
            return []

        if not isinstance(parsed, list):
            return []

        if not all(isinstance(item, str) for item in parsed):
            return []

        return parsed

    def _clean_fact(self, item: str) -> str:
        fact = str(item).strip().strip("\"'").strip()
        # Drop obvious non-facts the model sometimes emits.
        if not fact or fact.lower() in ("[]", "none", "n/a", "null"):
            return ""
        if len(fact) > self._max_fact_chars:
            fact = fact[: self._max_fact_chars].rstrip()
        return fact


__all__ = ["FactExtractor"]
