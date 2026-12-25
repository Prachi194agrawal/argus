"""OpenTelemetry GenAI semantic-convention names, pinned to semconv-genai **v0.1.0**.

Why this module exists: the GenAI conventions are still "Development" status and moved to
``open-telemetry/semantic-conventions-genai`` in 2026 (tag v0.1.0, 2026-11-21; ADR-0001). Keeping
every attribute name in one place means a future rename is a one-file change, and
``tests/tracing/test_semconv_drift.py`` fails if these names stop matching the installed
``opentelemetry-semantic-conventions`` package.

Sources (v0.1.0): docs/gen-ai/client-inference.md, gen-ai-agent-spans.md ("invoke agent internal
span": in-process agents use span kind INTERNAL), execute-tool.md, docs/registry/attributes/gen-ai.md.
"""

from __future__ import annotations

SEMCONV_GENAI_VERSION = "0.1.0"

# ---- operation names (gen_ai.operation.name well-known values)
OP_CHAT = "chat"
OP_INVOKE_AGENT = "invoke_agent"  # in-process LLM-driven agent -> span kind INTERNAL
OP_INVOKE_WORKFLOW = "invoke_workflow"  # app-defined control flow (e.g. LangGraph StateGraph)
AGENT_OPERATIONS = frozenset({OP_INVOKE_AGENT, OP_INVOKE_WORKFLOW})
OP_EXECUTE_TOOL = "execute_tool"

# ---- attributes
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_ID = "gen_ai.response.id"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_REQUEST_SEED = "gen_ai.request.seed"
GEN_AI_REQUEST_CHOICE_COUNT = "gen_ai.request.choice.count"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_INPUT_MESSAGES = "gen_ai.input.messages"  # Opt-In (content capture)
GEN_AI_OUTPUT_MESSAGES = "gen_ai.output.messages"  # Opt-In (content capture)
GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_AGENT_ID = "gen_ai.agent.id"
GEN_AI_AGENT_VERSION = "gen_ai.agent.version"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"
GEN_AI_TOOL_TYPE = "gen_ai.tool.type"
GEN_AI_TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"  # Opt-In
GEN_AI_TOOL_CALL_RESULT = "gen_ai.tool.call.result"  # Opt-In
ERROR_TYPE = "error.type"

# ---- message part types used in gen_ai.input/output.messages (JSON)
PART_TEXT = "text"
PART_TOOL_CALL = "tool_call"
PART_TOOL_CALL_RESPONSE = "tool_call_response"
PART_REASONING = "reasoning"

# ---- provider names: well-known values where they exist, custom otherwise (spec allows custom)
# Well-known gen_ai.provider.name values in semconv-genai v0.1.0 (docs/registry/attributes/gen-ai.md).
# Note: the Python package opentelemetry-semantic-conventions 0.67b1 predates v0.1.0 and lacks "ollama".
WELL_KNOWN_PROVIDERS_V0_1_0 = frozenset(
    {
        "anthropic",
        "aws.bedrock",
        "azure.ai.inference",
        "azure.ai.openai",
        "cohere",
        "deepseek",
        "gcp.gemini",
        "gcp.gen_ai",
        "gcp.vertex_ai",
        "groq",
        "ibm.watsonx.ai",
        "mistral",
        "moonshot_ai",
        "ollama",
        "openai",
        "perplexity",
        "x_ai",
    }
)
PROVIDER_NAMES = {
    "gemini": "gcp.gemini",
    "groq": "groq",
    "ollama": "ollama",
    "openai": "openai",
    "anthropic": "anthropic",
    "openrouter": "openrouter",  # no well-known value in v0.1.0
    "fake": "argus.fake",
}

# ---- Argus-specific attributes (custom namespace, not part of the spec)
ARGUS_ROLE = "argus.llm.role"
ARGUS_REQUEST_KEY = "argus.llm.request_key"
ARGUS_CACHE_HIT = "argus.llm.cache_hit"
ARGUS_COST_USD = "argus.llm.cost_usd"
ARGUS_HYPOTHETICAL_COST_USD = "argus.llm.hypothetical_cost_usd"
ARGUS_ROTATED_FROM = "argus.llm.rotated_from"
ARGUS_ACTOR = "argus.actor"
ARGUS_RUN_ID = "argus.run_id"
ARGUS_TASK_ID = "argus.task_id"
ARGUS_TOOL_IS_ERROR = "argus.tool.is_error"
ARGUS_TOOL_ERROR_MESSAGE = "argus.tool.error_message"  # semconv's result attr is for successes only
ARGUS_STEP_EVENT = "argus.step"  # span event name for agent steps that are not LLM/tool spans
ARGUS_STEP_KIND = "argus.step.kind"
ARGUS_STEP_CONTENT = "argus.step.content"


def provider_name(provider: str) -> str:
    return PROVIDER_NAMES.get(provider, provider)
