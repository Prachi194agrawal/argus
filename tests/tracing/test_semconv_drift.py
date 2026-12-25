"""Our pinned GenAI semconv names (v0.1.0) must match the installed OpenTelemetry package.

If this test fails after a dependency upgrade, the conventions changed: update
``argus/tracing/semconv.py`` and the adapter together, and record it in an ADR.
"""

from __future__ import annotations

from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as g

from argus.tracing import semconv as sc

PAIRS = {
    "GEN_AI_OPERATION_NAME": sc.GEN_AI_OPERATION_NAME,
    "GEN_AI_PROVIDER_NAME": sc.GEN_AI_PROVIDER_NAME,
    "GEN_AI_REQUEST_MODEL": sc.GEN_AI_REQUEST_MODEL,
    "GEN_AI_RESPONSE_MODEL": sc.GEN_AI_RESPONSE_MODEL,
    "GEN_AI_RESPONSE_ID": sc.GEN_AI_RESPONSE_ID,
    "GEN_AI_RESPONSE_FINISH_REASONS": sc.GEN_AI_RESPONSE_FINISH_REASONS,
    "GEN_AI_REQUEST_TEMPERATURE": sc.GEN_AI_REQUEST_TEMPERATURE,
    "GEN_AI_REQUEST_MAX_TOKENS": sc.GEN_AI_REQUEST_MAX_TOKENS,
    "GEN_AI_REQUEST_SEED": sc.GEN_AI_REQUEST_SEED,
    "GEN_AI_REQUEST_CHOICE_COUNT": sc.GEN_AI_REQUEST_CHOICE_COUNT,
    "GEN_AI_USAGE_INPUT_TOKENS": sc.GEN_AI_USAGE_INPUT_TOKENS,
    "GEN_AI_USAGE_OUTPUT_TOKENS": sc.GEN_AI_USAGE_OUTPUT_TOKENS,
    "GEN_AI_INPUT_MESSAGES": sc.GEN_AI_INPUT_MESSAGES,
    "GEN_AI_OUTPUT_MESSAGES": sc.GEN_AI_OUTPUT_MESSAGES,
    "GEN_AI_CONVERSATION_ID": sc.GEN_AI_CONVERSATION_ID,
    "GEN_AI_AGENT_NAME": sc.GEN_AI_AGENT_NAME,
    "GEN_AI_AGENT_ID": sc.GEN_AI_AGENT_ID,
    "GEN_AI_AGENT_VERSION": sc.GEN_AI_AGENT_VERSION,
    "GEN_AI_TOOL_NAME": sc.GEN_AI_TOOL_NAME,
    "GEN_AI_TOOL_CALL_ID": sc.GEN_AI_TOOL_CALL_ID,
    "GEN_AI_TOOL_TYPE": sc.GEN_AI_TOOL_TYPE,
    "GEN_AI_TOOL_CALL_ARGUMENTS": sc.GEN_AI_TOOL_CALL_ARGUMENTS,
    "GEN_AI_TOOL_CALL_RESULT": sc.GEN_AI_TOOL_CALL_RESULT,
}


def test_attribute_names_match_installed_package() -> None:
    for const, ours in PAIRS.items():
        assert getattr(g, const) == ours, const


def test_operation_names_are_well_known() -> None:
    known = {v.value for v in g.GenAiOperationNameValues}
    assert {sc.OP_CHAT, sc.OP_INVOKE_AGENT, sc.OP_INVOKE_WORKFLOW, sc.OP_EXECUTE_TOOL} <= known


def test_provider_names_use_well_known_values_where_they_exist() -> None:
    for ours in ("gemini", "groq", "ollama", "openai", "anthropic"):
        assert sc.provider_name(ours) in sc.WELL_KNOWN_PROVIDERS_V0_1_0
    assert sc.provider_name("custom") == "custom"


def test_known_provider_list_drift() -> None:
    """The installed Python package (0.67b1) predates semconv-genai v0.1.0. Exact drift found 2026-12-15:
    v0.1.0 renamed ``mistral_ai`` -> ``mistral`` and added ``moonshot_ai`` and ``ollama``.
    If this fails, one side changed: review it, update semconv.py, and record it in ADR-0001."""
    installed = {v.value for v in g.GenAiProviderNameValues}
    assert installed - sc.WELL_KNOWN_PROVIDERS_V0_1_0 == {"mistral_ai"}
    assert sc.WELL_KNOWN_PROVIDERS_V0_1_0 - installed == {"mistral", "moonshot_ai", "ollama"}
