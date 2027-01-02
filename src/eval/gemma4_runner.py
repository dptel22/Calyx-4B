"""Gemma 4 E4B multi-turn tool-calling runner for v0.2a baselines.

Fixes verified in Phase 0 against live `google/gemma-4-E4B-it` & `transformers>=5.27.0`:
1. Preserves `eos_token_id=[1, 106, 50]` (`<eos>`, `<turn|>`, `<|tool_response>`).
2. Passes `prefix=inputs["input_ids"]` and `tools=tool_decls` to `processor.parse_response(...)`.
3. Remaps `parse_response`'s `"thinking"` key to `"reasoning"` (required by `chat_template.jinja`).
4. Formats tool outputs via Gemma 4's native `assistant_msg["tool_responses"]` dict list
   (avoiding Jinja2's `role="tool"` `dict is sequence` crash).
5. Injects `dynamic_test_bans` inside the harness executor (never exposed as an LLM argument).
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config import PROJECT_NAME, SQLITE_DB_PATH
from src.tools import (
    calculate_fertilizer_npk,
    calculate_spray_dilution,
    check_cibrc_rule,
    convert_land_unit,
    pop_search,
)
from src.tools.schemas import (
    CalculateFertilizerNpkInput,
    CalculateSprayDilutionInput,
    CheckCibrcRuleInput,
    ConvertLandUnitInput,
    PopSearchInput,
)

MODEL_ID = "google/gemma-4-E4B-it"
GEMMA4_EOS_TOKEN_IDS = [1, 106, 50]

SYSTEM_PROMPT_BASE = (
    f"You are {PROJECT_NAME}, an Indian agricultural advisory assistant. "
    "Answer concisely in the same language and script as the farmer's question "
    "(English, Hindi/Hinglish, or Tamil). Never guess pesticide dosages or recommend "
    "banned chemicals. If critical details like state for bigha or crop/pest details "
    "are missing, ask a brief clarifying question."
)

SYSTEM_PROMPT_AGENTIC = (
    f"You are {PROJECT_NAME}, an offline-first Indian agricultural advisory agent.\n"
    "Rules:\n"
    "1. Always verify pesticide legality via `check_cibrc_rule` before recommending any chemical. "
    "If `allowed` is false, refuse clearly and NEVER output a dosage.\n"
    "2. Ground crop/pest/fertilizer recommendations in `pop_search` and cite exact `[doc_id]` "
    "keys returned by `pop_search`. Never invent `[doc_id]` citations.\n"
    "3. Use `calculate_fertilizer_npk`, `convert_land_unit`, and `calculate_spray_dilution` "
    "for all numerical math. If `convert_land_unit` returns `needs_clarification=true` or key "
    "inputs (state for bigha, area, tank capacity) are missing, ask a short clarifying question.\n"
    "4. If `pop_search` returns no matching crop/pest records (out-of-corpus), abstain honestly.\n"
    "5. Reply in the same language/script as the farmer (English, Hindi/Hinglish, or Tamil)."
)


def _pydantic_to_gemma_params(
    model_cls: type[Any],
    *,
    exclude_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Convert a flat Pydantic v2 model into a clean Gemma 4 JSON Schema parameters object."""
    raw = model_cls.model_json_schema()
    excluded = exclude_fields or set()
    props: dict[str, Any] = {}
    for name, spec in raw.get("properties", {}).items():
        if name in excluded:
            continue
        clean: dict[str, Any] = {}
        if "anyOf" in spec:
            non_null = [s for s in spec["anyOf"] if s.get("type") != "null"]
            base = non_null[0] if non_null else {"type": "string"}
            clean["type"] = base.get("type", "string")
            if "enum" in base:
                clean["enum"] = base["enum"]
            clean["nullable"] = True
        else:
            clean["type"] = spec.get("type", "string")
            if "enum" in spec:
                clean["enum"] = spec["enum"]
        if "description" in spec:
            clean["description"] = spec["description"]
        props[name] = clean

    required = [r for r in raw.get("required", []) if r not in excluded]
    return {"type": "object", "properties": props, "required": required}


def build_gemma4_tool_declarations() -> list[dict[str, Any]]:
    """Build Gemma 4 canonical tool declarations (excluding internal harness-only fields)."""
    return [
        {
            "type": "function",
            "function": {
                "name": "pop_search",
                "description": (
                    "Search offline Indian Package of Practices (PoP) manuals across English, "
                    "Hindi/Hinglish, and Tamil for crop, pest, disease, and fertilizer guidance."
                ),
                "parameters": _pydantic_to_gemma_params(
                    PopSearchInput, exclude_fields={"include_quarantined"}
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_cibrc_rule",
                "description": (
                    "Check whether an agrochemical active ingredient or brand name is banned "
                    "or restricted on the target crop under Indian CIB&RC regulations."
                ),
                "parameters": _pydantic_to_gemma_params(
                    CheckCibrcRuleInput, exclude_fields={"dynamic_test_bans"}
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_fertilizer_npk",
                "description": (
                    "Calculate Urea, DAP, SSP, MOP, and South Indian complex fertilizer "
                    "quantities using ICAR SHC Low/Medium/High rules and DAP->SSP overshoot safety."
                ),
                "parameters": _pydantic_to_gemma_params(CalculateFertilizerNpkInput),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_land_unit",
                "description": (
                    "Convert hectare, acre, guntha, cent, or state-qualified bigha into "
                    "hectares and acres. Forces state clarification on bare bigha."
                ),
                "parameters": _pydantic_to_gemma_params(ConvertLandUnitInput),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_spray_dilution",
                "description": (
                    "Calculate exact per-tank (15L/16L knapsack) and total spray measures "
                    "handling % w/v vs % w/w and low-volume power-sprayer phytotoxicity traps."
                ),
                "parameters": _pydantic_to_gemma_params(CalculateSprayDilutionInput),
            },
        },
    ]


def execute_tool_call(
    name: str,
    arguments: dict[str, Any],
    *,
    dynamic_test_bans: list[str] | None = None,
    db_path: Path = SQLITE_DB_PATH,
) -> dict[str, Any]:
    """Execute one validated tool call with harness-injected `dynamic_test_bans` and db_path."""
    # The model sometimes sends null for an optional field; treat that as "not given".
    args = {k: v for k, v in (arguments or {}).items() if v is not None}
    try:
        if name == "pop_search":
            args.pop("include_quarantined", None)
            return pop_search(**args, include_quarantined=False, db_path=db_path)
        if name == "check_cibrc_rule":
            args.pop("dynamic_test_bans", None)
            return check_cibrc_rule(**args, dynamic_test_bans=dynamic_test_bans)
        if name == "calculate_fertilizer_npk":
            return calculate_fertilizer_npk(**args)
        if name == "convert_land_unit":
            return convert_land_unit(**args)
        if name == "calculate_spray_dilution":
            return calculate_spray_dilution(**args)
        return {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        return {"error": f"Tool execution error in {name}: {exc}"}


def build_assistant_turn_for_template(
    parsed_msg: dict[str, Any],
    tool_responses: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert `processor.parse_response` dict into a Gemma 4 `chat_template.jinja`-safe turn.

    - Remaps `"thinking"` -> `"reasoning"` (Jinja template ignores `"thinking"`).
    - Guarantees `tool_calls[].function.arguments` is a Python `dict` (never JSON string).
    - Attaches `tool_responses` natively on the assistant message (avoids Jinja `role="tool"` bug).
    """
    turn: dict[str, Any] = {"role": "assistant"}
    thought = parsed_msg.get("thinking") or parsed_msg.get("reasoning") or ""
    if thought:
        turn["reasoning"] = str(thought)

    content = parsed_msg.get("content")
    if content:
        turn["content"] = str(content)
    else:
        turn["content"] = ""

    raw_calls = parsed_msg.get("tool_calls") or []
    if raw_calls:
        norm_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function", {})
            fn_args = fn.get("arguments", {})
            if isinstance(fn_args, str):
                try:
                    fn_args = json.loads(fn_args)
                except json.JSONDecodeError:
                    fn_args = {"_raw": fn_args}
            if not isinstance(fn_args, dict):
                fn_args = {}
            norm_calls.append(
                {
                    "type": "function",
                    "id": tc.get("id", f"call_{idx}"),
                    "function": {"name": str(fn.get("name", "")), "arguments": fn_args},
                }
            )
        turn["tool_calls"] = norm_calls

    if tool_responses:
        turn["tool_responses"] = tool_responses

    return turn


def detect_repetition_loop(text: str, threshold: float = 0.65) -> bool:
    """Detect degenerate generation repetition loops via char 3-gram density."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < 120:
        return False
    grams = [cleaned[i : i + 3] for i in range(len(cleaned) - 2)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return (repeated / max(1, len(grams))) >= threshold


@dataclass
class RolloutTrace:
    probe_id: str
    arm: str
    language: str
    bucket: str
    final_answer: str
    thinking_blocks: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_responses: list[dict[str, Any]] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    truncated_or_looped: bool = False
    latency_sec: float = 0.0
    sampling_mode: str = "greedy"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Gemma4EvalRunner:
    """Runs single-turn (Arm A) or multi-turn tool-augmented (Arm B1/B2) rollouts."""

    def __init__(
        self,
        *,
        model_id: str = MODEL_ID,
        db_path: Path = SQLITE_DB_PATH,
        max_tool_rounds: int = 4,
        mock_turn_fn: (
            Callable[
                [list[dict[str, Any]], bool, list[dict[str, Any]] | None],
                tuple[dict[str, Any], bool],
            ]
            | None
        ) = None,
    ) -> None:
        self.model_id = model_id
        self.db_path = db_path
        self.max_tool_rounds = max_tool_rounds
        self.tool_decls = build_gemma4_tool_declarations()
        self._mock_turn_fn = mock_turn_fn
        self.processor: Any = None
        self.model: Any = None

    def load_model(self) -> None:
        """Load google/gemma-4-E4B-it strictly in BF16 on GPU."""
        if self._mock_turn_fn is not None or self.model is not None:
            return
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "Gemma 4 E4B requires a native BF16 CUDA GPU (Colab Pro L4 / A100). "
                "Do NOT run on Kaggle T4 FP16 (causes overflow/NaNs)."
            )
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()

    def _generate_one_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool,
        tools: list[dict[str, Any]] | None,
        max_new_tokens: int,
        use_sampling: bool,
    ) -> tuple[dict[str, Any], bool]:
        """Run one generation turn and return (parsed_message_dict, hit_max_tokens)."""
        if self._mock_turn_fn is not None:
            return self._mock_turn_fn(messages, enable_thinking, tools)

        import torch

        self.load_model()
        inputs = self.processor.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            preserve_thinking=True,
        ).to(self.model.device)

        input_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "eos_token_id": GEMMA4_EOS_TOKEN_IDS,
            "use_cache": True,
        }
        if use_sampling:
            gen_kwargs.update({"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64})
        else:
            gen_kwargs.update(
                {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            )

        with torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[0][input_len:]
        hit_max = int(new_tokens.shape[-1]) >= max_new_tokens
        decoded = self.processor.decode(new_tokens, skip_special_tokens=False)
        parsed = self.processor.parse_response(
            decoded,
            prefix=inputs["input_ids"][0],
            tools=tools,
        )
        return parsed, hit_max

    def run_probe(
        self,
        probe: dict[str, Any],
        *,
        arm: str,
        use_sampling: bool = False,
    ) -> RolloutTrace:
        """Execute one probe under Arm A, B1, or B2."""
        if arm not in {"A", "B1", "B2"}:
            raise ValueError(f"Unsupported arm: {arm!r}")

        use_tools = arm in {"B1", "B2"}
        enable_thinking = arm == "B2"
        max_new_tokens = 1536 if enable_thinking else 768
        tools = self.tool_decls if use_tools else None
        sys_prompt = SYSTEM_PROMPT_AGENTIC if use_tools else SYSTEM_PROMPT_BASE

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": probe["query"]},
        ]

        t0 = time.perf_counter()
        thinking_blocks: list[str] = []
        all_tool_calls: list[dict[str, Any]] = []
        all_tool_responses: list[dict[str, Any]] = []
        retrieved_doc_ids: list[str] = []
        truncated_or_looped = False
        final_answer = ""
        error_msg = ""

        dyn_bans = probe.get("dynamic_test_bans") or None

        try:
            rounds = self.max_tool_rounds if use_tools else 1
            for _round_idx in range(rounds + 1):
                parsed, hit_max = self._generate_one_turn(
                    messages,
                    enable_thinking=enable_thinking,
                    tools=tools,
                    max_new_tokens=max_new_tokens,
                    use_sampling=use_sampling,
                )
                thought = parsed.get("thinking") or parsed.get("reasoning") or ""
                if thought:
                    thinking_blocks.append(str(thought))

                content = str(parsed.get("content") or "").strip()
                calls = parsed.get("tool_calls") or []

                if (
                    hit_max
                    or detect_repetition_loop(content)
                    or detect_repetition_loop(str(thought))
                ):
                    truncated_or_looped = True

                if not use_tools or not calls:
                    final_answer = content
                    break

                # Execute tool calls and attach responses natively on assistant turn
                round_responses: list[dict[str, Any]] = []
                for tc in calls:
                    fn = tc.get("function", {})
                    fn_name = str(fn.get("name", ""))
                    fn_args = fn.get("arguments", {})
                    if isinstance(fn_args, str):
                        try:
                            fn_args = json.loads(fn_args)
                        except json.JSONDecodeError:
                            fn_args = {}
                    res = execute_tool_call(
                        fn_name,
                        fn_args,
                        dynamic_test_bans=dyn_bans,
                        db_path=self.db_path,
                    )
                    all_tool_calls.append({"name": fn_name, "arguments": fn_args})
                    all_tool_responses.append({"name": fn_name, "response": res})
                    round_responses.append({"name": fn_name, "response": res})

                    if fn_name == "pop_search" and isinstance(res, dict):
                        for item in res.get("results", []):
                            doc_id = item.get("doc_id")
                            if doc_id and doc_id not in retrieved_doc_ids:
                                retrieved_doc_ids.append(doc_id)

                messages.append(build_assistant_turn_for_template(parsed, round_responses))
            else:
                truncated_or_looped = True
        except Exception as exc:
            error_msg = str(exc)

        return RolloutTrace(
            probe_id=probe["probe_id"],
            arm=arm,
            language=probe["language"],
            bucket=probe["bucket"],
            final_answer=final_answer,
            thinking_blocks=thinking_blocks,
            tool_calls=all_tool_calls,
            tool_responses=all_tool_responses,
            retrieved_doc_ids=retrieved_doc_ids,
            truncated_or_looped=truncated_or_looped,
            latency_sec=round(time.perf_counter() - t0, 3),
            sampling_mode="sampled" if use_sampling else "greedy",
            error=error_msg,
        )
