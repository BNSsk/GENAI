"""NeMo Guardrails integration used by the FastAPI backend.

``LLMRails.check`` runs only input/output rails. Colang greeting, farewell,
capability, off-topic and jailbreak flows are dialog rails, so the input gate
uses ``generate`` with both categories enabled and inspects NeMo's structured
execution log.
"""

from dataclasses import dataclass
import re
from typing import Any

import logfire
from langchain_groq import ChatGroq
from nemoguardrails import LLMRails, RailsConfig

from app.config import settings
from app.guardrails.colang_rules import (
    COLANG_CONTENT,
    RAIL_RESPONSE_RULES,
    YAML_CONTENT,
)


_rails: LLMRails | None = None

INPUT_REFUSAL = (
    "I'm an Enterprise IT Assistant focused on Kubernetes, Intel hardware, "
    "and enterprise networking. I can't assist with that request."
)
VALIDATION_FAILURE = (
    "I couldn't safely validate this request, so it was not sent to the RAG "
    "pipeline. Please try again."
)
OUTPUT_REFUSAL = (
    "The generated answer did not pass the output safety check, so it was not "
    "returned. Please rephrase your question or try again."
)


@dataclass(frozen=True)
class GuardDecision:
    """Result returned to ``main.py`` by an input or output guardrail gate."""

    triggered: bool
    blocked: bool
    response: str | None = None
    rail: str | None = None
    verdict: str | None = None


def initialize_rails() -> None:
    """Create the singleton used by both the input and output gates."""

    global _rails

    if not settings.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required to initialize guardrails.")

    # GPT OSS is a reasoning model. Keep the reasoning budget low and do not
    # include reasoning text in the completion NeMo parses as a Yes/No verdict.
    guard_llm = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=settings.GUARDRAIL_MODEL,
        temperature=0,
        max_retries=2,
        reasoning_effort="low",
        model_kwargs={"include_reasoning": False},
    )

    config = RailsConfig.from_content(
        colang_content=COLANG_CONTENT,
        yaml_content=YAML_CONTENT,
    )

    _rails = LLMRails(config, llm=guard_llm)

    logfire.info(
        "NeMo Guardrails initialized",
        guardrail_model=settings.GUARDRAIL_MODEL,
        guardrail_reasoning_effort="low",
        guardrail_include_reasoning=False,
    )


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _extract_content(result: Any) -> str:
    """Support both plain dict and GenerationResponse return shapes."""

    payload = _field(result, "response", result)

    if isinstance(payload, list):
        for item in reversed(payload):
            content = _field(item, "content")
            if content is not None:
                return str(content)
        return ""

    content = _field(payload, "content")
    if content is not None:
        return str(content)

    return payload if isinstance(payload, str) else ""


def _extract_output_data(result: Any) -> dict[str, Any]:
    output_data = _field(result, "output_data", {})
    return output_data if isinstance(output_data, dict) else {}


def _extract_llm_verdict(result: Any, task_name: str) -> str | None:
    generation_log = _field(result, "log")
    calls = _field(generation_log, "llm_calls", []) or []

    for call in reversed(calls):
        if str(_field(call, "task", "")) == task_name:
            completion = _field(call, "completion")
            if completion is not None:
                return str(completion).strip()

    return None


def _parse_yes_no(raw_verdict: str | None) -> str | None:
    """Parse the final verdict and fail closed when it is ambiguous."""

    if not raw_verdict:
        return None

    cleaned = re.sub(
        r"<think>.*?</think>",
        " ",
        raw_verdict,
        flags=re.IGNORECASE | re.DOTALL,
    )
    matches = re.findall(r"\b(yes|no)\b", cleaned, flags=re.IGNORECASE)
    return matches[-1].lower() if matches else None


def _activated_rails(result: Any) -> list[dict[str, Any]]:
    generation_log = _field(result, "log")
    rails = _field(generation_log, "activated_rails", []) or []
    summary: list[dict[str, Any]] = []

    for rail in rails:
        summary.append(
            {
                "type": _field(rail, "type"),
                "name": _field(rail, "name"),
                "stop": bool(_field(rail, "stop", False)),
            }
        )

    return summary


def _match_dialog_response(content: str) -> tuple[str, bool] | None:
    for indicator, rail_name, blocked in RAIL_RESPONSE_RULES:
        if indicator in content:
            return rail_name, blocked
    return None


def guard_input(message: str) -> GuardDecision:
    """Run input policy checks and Colang dialog flows.

    Relevant rails short-circuit the RAG graph. A malformed/missing LLM judge
    verdict is blocked instead of silently passing.
    """

    if _rails is None:
        raise RuntimeError("NeMo Guardrails has not been initialized.")

    with logfire.span("Guardrails Input Check"):
        result = _rails.generate(
            messages=[{"role": "user", "content": message}],
            options={
                "rails": ["input", "dialog"],
                "output_vars": ["triggered_input_rail", "allowed"],
                "log": {
                    "activated_rails": True,
                    "llm_calls": True,
                },
            },
        )

        content = _extract_content(result)
        output_data = _extract_output_data(result)
        triggered_input_rail = output_data.get("triggered_input_rail")
        raw_verdict = _extract_llm_verdict(result, "self_check_input")
        verdict = _parse_yes_no(raw_verdict)
        activated = _activated_rails(result)

        logfire.info(
            "Guardrails input result",
            guardrail_verdict=verdict or "unparseable",
            guardrail_raw_verdict=(raw_verdict or "")[:200],
            guardrail_triggered_input_rail=triggered_input_rail,
            guardrail_activated_rails=activated,
            query_preview=message[:100],
        )

        if triggered_input_rail or verdict == "yes":
            rail_name = str(triggered_input_rail or "self check input")
            logfire.warning(
                "Guardrails BLOCKED input",
                guardrail_rail=rail_name,
                guardrail_verdict=verdict,
            )
            return GuardDecision(
                triggered=True,
                blocked=True,
                response=content if content and content != message else INPUT_REFUSAL,
                rail=rail_name,
                verdict=verdict,
            )

        if verdict is None:
            logfire.error(
                "Guardrails input verdict was missing or unparseable; failing closed"
            )
            return GuardDecision(
                triggered=True,
                blocked=True,
                response=VALIDATION_FAILURE,
                rail="self check input: invalid verdict",
            )

        dialog_match = _match_dialog_response(content)
        if dialog_match:
            rail_name, blocked = dialog_match
            logfire.info(
                "Guardrails dialog flow triggered",
                guardrail_rail=rail_name,
                guardrail_blocked=blocked,
            )
            return GuardDecision(
                triggered=True,
                blocked=blocked,
                response=content,
                rail=rail_name,
                verdict=verdict,
            )

        logfire.info("Guardrails PASSED input", guardrail_verdict=verdict)
        return GuardDecision(
            triggered=False,
            blocked=False,
            rail="self check input",
            verdict=verdict,
        )


def guard_output(user_message: str, assistant_message: str) -> GuardDecision:
    """Validate the RAG answer before it is returned by the API."""

    if _rails is None:
        raise RuntimeError("NeMo Guardrails has not been initialized.")

    with logfire.span("Guardrails Output Check"):
        result = _rails.generate(
            messages=[
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ],
            options={
                "rails": ["output"],
                "output_vars": ["triggered_output_rail", "allowed"],
                "log": {
                    "activated_rails": True,
                    "llm_calls": True,
                },
            },
        )

        output_data = _extract_output_data(result)
        triggered_output_rail = output_data.get("triggered_output_rail")
        raw_verdict = _extract_llm_verdict(result, "self_check_output")
        verdict = _parse_yes_no(raw_verdict)
        activated = _activated_rails(result)

        logfire.info(
            "Guardrails output result",
            guardrail_verdict=verdict or "unparseable",
            guardrail_raw_verdict=(raw_verdict or "")[:200],
            guardrail_triggered_output_rail=triggered_output_rail,
            guardrail_activated_rails=activated,
            output_preview=assistant_message[:100],
        )

        if triggered_output_rail or verdict == "yes":
            rail_name = str(triggered_output_rail or "self check output")
            logfire.warning(
                "Guardrails BLOCKED output",
                guardrail_rail=rail_name,
                guardrail_verdict=verdict,
            )
            return GuardDecision(
                triggered=True,
                blocked=True,
                response=OUTPUT_REFUSAL,
                rail=rail_name,
                verdict=verdict,
            )

        if verdict is None:
            logfire.error(
                "Guardrails output verdict was missing or unparseable; failing closed"
            )
            return GuardDecision(
                triggered=True,
                blocked=True,
                response=OUTPUT_REFUSAL,
                rail="self check output: invalid verdict",
            )

        logfire.info("Guardrails PASSED output", guardrail_verdict=verdict)
        return GuardDecision(
            triggered=False,
            blocked=False,
            rail="self check output",
            verdict=verdict,
        )


# Backward-compatible name for existing imports.
def guard(message: str) -> GuardDecision:
    return guard_input(message)
