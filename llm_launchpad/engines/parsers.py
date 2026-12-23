"""Multi-family vLLM tool-calling and reasoning parser auto-detection."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class ParserRecommendation:
    """Auto-detected vLLM parser settings for coding-agent compatibility."""

    tool_call_parser: str | None = None
    reasoning_parser: str | None = None
    family: str = "generic"


_QWEN_DOTTED_MINOR_RE = re.compile(r"^qwen3\.\d+[-.]")


def detect_vllm_parsers(
    model_name: str | None,
    *,
    model_config: dict[str, Any] | None = None,
    chat_template: str | None = None,
) -> ParserRecommendation:
    """Detect conservative vLLM tool-call and reasoning parsers across major model families.

    Inspects the model name, ``config.json`` (``model_type`` / ``architectures``),
    and ``tokenizer_config.json`` (``chat_template``) so coding agents work out
    of the box beyond Qwen.
    """
    slug = (model_name or "").strip().rsplit("/", 1)[-1].casefold()
    cfg = model_config or {}
    model_type = str(cfg.get("model_type") or "").strip().casefold()
    architectures = " ".join(str(a).casefold() for a in (cfg.get("architectures") or []))
    template = (chat_template or "").casefold()

    if any(marker in slug for marker in ("embedding", "reranker", "bge-", "e5-")):
        return ParserRecommendation(family="embedding")

    has_think_tag = "<think>" in template or "reasoning_content" in template

    # 1. Qwen family (preserves exact Qwen 2.5 / QwQ / Qwen 3 / Qwen 3.5+ rules)
    if (
        slug.startswith(("qwen3", "qwen2.5", "qwq-"))
        or model_type.startswith(("qwen2", "qwen3"))
        or "qwen" in architectures
    ):
        is_vl = "-vl" in slug or "vl" in model_type
        if slug.startswith("qwen3-coder-"):
            return ParserRecommendation(tool_call_parser="qwen3_xml", reasoning_parser=None, family="qwen3-coder")
        if _QWEN_DOTTED_MINOR_RE.match(slug):
            return ParserRecommendation(
                tool_call_parser=None if is_vl else "qwen3_xml",
                reasoning_parser="qwen3",
                family="qwen3.x",
            )
        if slug.startswith(("qwen3-", "qwq-")):
            return ParserRecommendation(
                tool_call_parser=None if is_vl else "hermes",
                reasoning_parser="qwen3",
                family="qwen3",
            )
        if slug.startswith("qwen2.5-"):
            return ParserRecommendation(
                tool_call_parser=None if is_vl else "hermes",
                reasoning_parser="qwen3" if has_think_tag else None,
                family="qwen2.5",
            )
        if "<function=" in template:
            return ParserRecommendation(
                tool_call_parser="qwen3_xml",
                reasoning_parser="qwen3" if has_think_tag else None,
                family="qwen",
            )
        return ParserRecommendation(
            tool_call_parser="hermes",
            reasoning_parser="qwen3" if has_think_tag else None,
            family="qwen",
        )

    # 2. DeepSeek R1 / V3 / V4
    if "deepseek" in slug or "deepseek" in model_type or "deepseek" in architectures:
        reasoning = "deepseek_r1" if ("r1" in slug or has_think_tag or "v3.1" in slug or "v3.2" in slug or "v4" in slug) else None
        tool_parser = "deepseek_v31" if ("v3.1" in slug or "v3.2" in slug or "v4" in slug or "<｜tool▁calls▁begin｜>" in template) else "deepseek_v3"
        return ParserRecommendation(tool_call_parser=tool_parser, reasoning_parser=reasoning, family="deepseek")

    # 3. GLM-4 / GLM-4.5 / GLM-5
    if slug.startswith("glm-") or slug.startswith("glm4") or slug.startswith("glm5") or model_type.startswith("glm"):
        return ParserRecommendation(
            tool_call_parser="glm45",
            reasoning_parser="glm45" if (has_think_tag or "4.5" in slug or "glm-5" in slug or "glm5" in slug) else None,
            family="glm",
        )

    # 4. Kimi K2 / K3
    if "kimi" in slug or "kimi" in model_type:
        return ParserRecommendation(
            tool_call_parser="kimi_k2",
            reasoning_parser="deepseek_r1" if has_think_tag else None,
            family="kimi",
        )

    # 5. MiniMax M1 / M2 / M3
    if "minimax" in slug or "minimax" in model_type:
        return ParserRecommendation(
            tool_call_parser="minimax_m2",
            reasoning_parser="deepseek_r1" if has_think_tag else None,
            family="minimax",
        )

    # 6. Mistral / Devstral / Mixtral / Ministral / NemoChonk
    if any(key in slug or key in model_type for key in ("mistral", "devstral", "mixtral", "ministral", "nemochonk")):
        return ParserRecommendation(
            tool_call_parser="mistral",
            reasoning_parser="mistral" if ("[think]" in template or has_think_tag) else None,
            family="mistral",
        )

    # 7. Nemotron (check before generic Llama since Llama-Nemotron names include both)
    if "nemotron" in slug or "nemotron" in model_type:
        return ParserRecommendation(
            tool_call_parser="hermes",
            reasoning_parser="deepseek_r1" if has_think_tag else None,
            family="nemotron",
        )

    # 8. Llama 3 / Llama 4
    if "llama" in slug or model_type in {"llama", "llama4"}:
        if "llama-4" in slug or "llama4" in slug or model_type == "llama4":
            return ParserRecommendation(tool_call_parser="llama4_pythonic", reasoning_parser=None, family="llama4")
        return ParserRecommendation(
            tool_call_parser="llama3_json",
            reasoning_parser="deepseek_r1" if has_think_tag else None,
            family="llama3",
        )

    # 9. OpenAI GPT-OSS
    if "gpt-oss" in slug or "gpt_oss" in model_type:
        return ParserRecommendation(tool_call_parser="openai", reasoning_parser="openai_gptoss", family="gpt-oss")

    # 10. Granite
    if "granite" in slug or "granite" in model_type:
        return ParserRecommendation(
            tool_call_parser="granite",
            reasoning_parser="granite" if has_think_tag else None,
            family="granite",
        )

    # 11. Template-based generic fallback (Hermes / <tool_call> + <think>)
    tool_parser = "hermes" if "<tool_call>" in template else None
    reasoning_parser = "deepseek_r1" if has_think_tag else None
    return ParserRecommendation(tool_call_parser=tool_parser, reasoning_parser=reasoning_parser, family="generic")
