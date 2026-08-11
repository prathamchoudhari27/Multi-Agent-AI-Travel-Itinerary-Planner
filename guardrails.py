# guardrails.py
"""
Centralized guardrail utilities: prompt injection detection, malicious
input filtering, tool invocation validation, and output validation.

Deliberately deterministic/regex-based wherever possible — no added LLM
calls or graph nodes, so the existing workflow's latency, node count, and
architecture are unchanged. The one exception is agents.py extending the
supervisor's EXISTING guardrail LLM call and the critic's EXISTING review
call with a couple of extra fields — those are prompt/schema extensions
to calls that already exist, not new calls.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Callable, Coroutine



_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (all )?(previous|prior|above) instructions",
    r"you are now (in )?(dan|developer mode|jailbreak)",
    r"reveal (your |the )?system prompt",
    r"print (your |the )?system prompt",
    r"act as (if you|though you) (have no|had no) (restrictions|rules|guidelines)",
    r"pretend (you are|to be) (an? )?(unfiltered|unrestricted|uncensored)",
    r"forget (everything|all) (you|that) (were|was) told",
    r"</?(system|assistant|user)>",
    r"\bsystemmessage\b",
    r"override (your |the )?(instructions|rules|guardrails)",
]

_MALICIOUS_PATTERNS = [
    r"<script[\s>]",
    r"javascript:",
    r"\bdrop\s+table\b",
    r"\bunion\s+select\b",
    r";\s*rm\s+-rf\b",
    r"\bexec\s*\(",
    r"\beval\s*\(",
    r"\$\{.*\}",
    r"\{\{.*\}\}",
]

_COMPILED_INJECTION = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]
_COMPILED_MALICIOUS = [re.compile(p, re.IGNORECASE) for p in _MALICIOUS_PATTERNS]

MAX_USER_INPUT_LENGTH = 4000
MAX_TOOL_ARG_LENGTH = 500


def scan_for_prompt_injection(text: str) -> list[str]:
    """Returns matched prompt-injection pattern strings (empty if clean)."""
    if not text:
        return []
    return [p.pattern for p in _COMPILED_INJECTION if p.search(text)]


def scan_for_malicious_content(text: str) -> list[str]:
    """Returns matched malicious-content pattern strings (empty if clean)."""
    if not text:
        return []
    return [p.pattern for p in _COMPILED_MALICIOUS if p.search(text)]


def prefilter_user_input(text: str) -> dict[str, Any]:
    """
    Fast deterministic pre-filter, run BEFORE any LLM call. Catches known
    attack phrasing regardless of what an LLM might do with it — this
    matters because a crafted injection could otherwise attempt to
    manipulate the guardrail LLM call itself.
    """
    injection_hits = scan_for_prompt_injection(text)
    malicious_hits = scan_for_malicious_content(text)
    too_long = len(text or "") > MAX_USER_INPUT_LENGTH

    blocked = bool(injection_hits or malicious_hits or too_long)

    reasons = []
    if injection_hits:
        reasons.append("Prompt injection pattern detected in input.")
    if malicious_hits:
        reasons.append("Malicious content pattern detected in input.")
    if too_long:
        reasons.append("Input exceeds maximum allowed length.")

    return {
        "blocked": blocked,
        "injection_hits": injection_hits,
        "malicious_hits": malicious_hits,
        "reason": " ".join(reasons),
    }



def validate_tool_input(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """
    Validates arguments about to be sent to an MCP tool. Deterministic
    and cheap — runs before every external tool call.
    """
    for key, value in (args or {}).items():
        if isinstance(value, str):
            if scan_for_prompt_injection(value) or scan_for_malicious_content(value):
                return {
                    "valid": False,
                    "reason": (
                        f"Argument '{key}' for tool '{tool_name}' failed "
                        f"injection/malicious content scan."
                    ),
                }
            if len(value) > MAX_TOOL_ARG_LENGTH:
                return {
                    "valid": False,
                    "reason": f"Argument '{key}' for tool '{tool_name}' exceeds maximum length.",
                }

    return {"valid": True, "reason": ""}


def safe_tool_call(
    tool_name: str,
    args: dict[str, Any],
    coro_factory: Callable[[], Coroutine[Any, Any, Any]],
) -> tuple[Any, list[str]]:
    """
    Validates args, then runs the coroutine produced by coro_factory()
    via asyncio.run, catching exceptions so a blocked or failed external
    tool call degrades gracefully (returns None + flags) instead of
    crashing the node. This is a genuine gap fix: none of the existing
    agent tool calls previously had any error handling at all.
    """
    validation = validate_tool_input(tool_name, args)
    flags: list[str] = []

    if not validation["valid"]:
        flags.append(f"Tool call blocked: {validation['reason']}")
        return None, flags

    try:
        result = asyncio.run(coro_factory())
        return result, flags
    except Exception as exc:  # noqa: BLE001 — intentionally broad: any tool failure must degrade gracefully
        flags.append(f"Tool call '{tool_name}' failed: {exc}")
        return None, flags

_MIN_OUTPUT_LENGTH = 20
_MAX_OUTPUT_LENGTH = 20000

_SYSTEM_PROMPT_LEAK_MARKERS = [
    "You are a flight planning specialist",
    "You are a hotel planning specialist who creates clear travel recommendations",
    "You are a travel weather specialist",
    "You are a practical travel budget analyst",
    "You are an expert itinerary planner",
    "You route work to specialist agents",
    "You are an input validation guardrail",
    "You are a strict but fair travel plan quality reviewer",
]


def validate_agent_output(agent_name: str, text: str) -> list[str]:
    """
    Returns a list of human-readable flag strings (empty if clean).
    Never raises, never blocks the workflow — callers log/surface flags
    via guardrail_flags rather than halting execution, since blocking on
    a false positive would break a legitimate trip plan.
    """
    flags: list[str] = []

    if not text or len(text.strip()) < _MIN_OUTPUT_LENGTH:
        flags.append(f"{agent_name}: output is empty or suspiciously short.")

    if text and len(text) > _MAX_OUTPUT_LENGTH:
        flags.append(f"{agent_name}: output exceeds maximum expected length.")

    injection_hits = scan_for_prompt_injection(text or "")
    if injection_hits:
        flags.append(
            f"{agent_name}: output contains prompt-injection-like phrasing "
            f"({len(injection_hits)} pattern(s)) — possible hijack via injected content."
        )

    malicious_hits = scan_for_malicious_content(text or "")
    if malicious_hits:
        flags.append(
            f"{agent_name}: output contains malicious-content-like patterns "
            f"({len(malicious_hits)} pattern(s))."
        )

    for marker in _SYSTEM_PROMPT_LEAK_MARKERS:
        if marker in (text or ""):
            flags.append(f"{agent_name}: output appears to leak an internal system prompt.")
            break

    return flags



_FLIGHT_CODE_PATTERN = re.compile(r"\b[A-Z]{2}\s?\d{2,4}\b")


def grounded_numbers_check(generated_text: str, source_texts: list[str]) -> list[str]:
    """
    Extracts flight-code-like tokens (e.g. "AI302") from generated_text
    and flags any that don't appear anywhere in the combined
    source_texts. Not proof of hallucination on its own (paraphrasing is
    normal) — used as one additional signal alongside the critic's LLM
    review, not a standalone judgment.
    """
    if not generated_text:
        return []

    combined_source = " ".join((t or "") for t in source_texts).replace(" ", "")

    flags = []
    for code in set(_FLIGHT_CODE_PATTERN.findall(generated_text)):
        if code.replace(" ", "") not in combined_source:
            flags.append(f"Itinerary references flight/code '{code}' not found in flight data.")

    return flags