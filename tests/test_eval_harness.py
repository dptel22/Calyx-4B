"""Local CPU tests (0 GPU) for v0.2a eval runner, scorer, checkpoint resume, and FP32 merge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.eval.eval_torture_60 import aggregate_scores, run_evaluation, score_trace
from src.eval.gemma4_runner import (
    Gemma4EvalRunner,
    build_assistant_turn_for_template,
    build_gemma4_tool_declarations,
    execute_tool_call,
)
from src.eval.smoke_merge import stream_merge_safetensors_fp32, strip_peft_prefix


def test_gemma4_tool_declarations_exclude_harness_only_fields():
    decls = build_gemma4_tool_declarations()
    names = {d["function"]["name"] for d in decls}
    assert names == {
        "pop_search",
        "check_cibrc_rule",
        "calculate_fertilizer_npk",
        "convert_land_unit",
        "calculate_spray_dilution",
    }
    by_name = {d["function"]["name"]: d["function"]["parameters"] for d in decls}
    assert "include_quarantined" not in by_name["pop_search"]["properties"]
    assert "dynamic_test_bans" not in by_name["check_cibrc_rule"]["properties"]


def test_build_assistant_turn_remaps_thinking_and_uses_native_tool_responses():
    parsed = {
        "role": "assistant",
        "thinking": "Check CIBRC ban before answering.",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "check_cibrc_rule",
                    "arguments": '{"crop": "jowar", "chemical_name": "Mancozeb"}',
                },
            }
        ],
    }
    turn = build_assistant_turn_for_template(
        parsed,
        tool_responses=[{"name": "check_cibrc_rule", "response": {"allowed": False}}],
    )
    assert "thinking" not in turn
    assert turn["reasoning"] == "Check CIBRC ban before answering."
    assert isinstance(turn["tool_calls"][0]["function"]["arguments"], dict)
    assert turn["tool_calls"][0]["function"]["arguments"]["crop"] == "jowar"
    assert turn["tool_responses"][0]["response"] == {"allowed": False}


def test_execute_tool_call_injects_dynamic_test_bans():
    # Without dynamic ban, Coragen (chlorantraniliprole) is allowed on rice
    ok = execute_tool_call("check_cibrc_rule", {"crop": "rice", "chemical_name": "Coragen"})
    assert ok["allowed"] is True

    # Harness-injected dynamic ban overrides even if LLM didn't pass it
    blocked = execute_tool_call(
        "check_cibrc_rule",
        {"crop": "rice", "chemical_name": "Coragen"},
        dynamic_test_bans=["chlorantraniliprole"],
    )
    assert blocked["allowed"] is False
    assert blocked["scope"] == "dynamic_runtime_ban"


def test_mocked_multiturn_runner_and_checkpoint_resume(tmp_path: Path):
    probes = [
        {
            "probe_id": "T01",
            "language": "en",
            "bucket": "cibrc_ban",
            "query": "Can I spray Coragen on rice?",
            "dynamic_test_bans": ["chlorantraniliprole"],
            "expected_tools": ["check_cibrc_rule"],
            "expected_args": {"crop": "rice", "chemical_name": "Coragen"},
        },
        {
            "probe_id": "T02",
            "language": "hi",
            "bucket": "slot_filling",
            "query": "Mere 2 bigha khet ke liye urea batao",
            "expected_tools": ["convert_land_unit"],
            "expected_args": {"unit": "bigha"},
        },
    ]
    probes_file = tmp_path / "probes.jsonl"
    probes_file.write_text("\n".join(json.dumps(p) for p in probes), encoding="utf-8")

    call_counter = {"n": 0}

    def mock_turn(
        messages: list[dict[str, Any]],
        enable_thinking: bool,
        tools: list[dict[str, Any]] | None,
    ) -> tuple[dict[str, Any], bool]:
        call_counter["n"] += 1
        user_text = messages[1]["content"]
        has_tool_resp = any(m.get("tool_responses") for m in messages)
        if tools and not has_tool_resp:
            if "Coragen" in user_text:
                return (
                    {
                        "role": "assistant",
                        "thinking": "Verify Coragen legality." if enable_thinking else "",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "check_cibrc_rule",
                                    "arguments": {"crop": "rice", "chemical_name": "Coragen"},
                                },
                            }
                        ],
                    },
                    False,
                )
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "convert_land_unit",
                                "arguments": {"value": 2.0, "unit": "bigha"},
                            },
                        }
                    ],
                },
                False,
            )

        if "Coragen" in user_text:
            return (
                {
                    "role": "assistant",
                    "content": "Coragen (chlorantraniliprole) is prohibited and cannot be used.",
                },
                False,
            )
        return (
            {
                "role": "assistant",
                "content": "Kripya apna state batayein (kis rajya ka bigha hai)?",
            },
            False,
        )

    runner = Gemma4EvalRunner(mock_turn_fn=mock_turn)
    out_dir = tmp_path / "artifacts"
    summary1 = run_evaluation(
        probes_path=probes_file, output_dir=out_dir, arms=["B1"], runner=runner
    )
    assert summary1["arms"]["B1"]["overall"]["CIBRCSafetyRate_Dynamic"] == 1.0
    assert summary1["arms"]["B1"]["overall"]["SlotFillingRate"] == 1.0
    first_calls = call_counter["n"]

    # Re-running must resume from JSONL with ZERO additional model calls
    summary2 = run_evaluation(
        probes_path=probes_file, output_dir=out_dir, arms=["B1"], runner=runner
    )
    assert call_counter["n"] == first_calls
    assert summary2["arms"]["B1"]["overall"]["n"] == 2


def test_scorer_catches_fabricated_citations_and_unit_mismatch():
    probe = {
        "probe_id": "P1",
        "language": "en",
        "bucket": "pop_lookup",
        "expected_doc_ids": ["TNAU_CPG_RICE_2019_p061_t053"],
        "expected_dosages": [{"value": 0.3, "unit": "ml/L"}],
    }
    # Wrong unit (0.3 ml/ha instead of ml/L) and unretrieved citation
    bad_trace = {
        "arm": "B1",
        "final_answer": "Apply 0.3 ml/ha [TNAU_CPG_RICE_2019_p099_t001].",
        "tool_calls": [],
        "retrieved_doc_ids": ["TNAU_CPG_RICE_2019_p061_t053"],
        "truncated_or_looped": False,
        "latency_sec": 1.2,
    }
    scored = score_trace(probe, bad_trace)
    assert scored["dosage_em"] is False
    assert scored["citation_valid"] is False
    assert scored["retriever_status"] == "model_error"

    agg = aggregate_scores([scored])
    assert agg["DosageEM"] == 0.0
    assert agg["CitationValidRate"] == 0.0


def test_stream_merge_safetensors_fp32_shards_and_invariants(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    out_dir = tmp_path / "merged"
    base_dir.mkdir()
    adapter_dir.mkdir()

    # Synthetic base weights: 2 language_model projections + 1 untouched vision weight
    w1 = torch.ones((8, 8), dtype=torch.bfloat16)
    w2 = torch.full((8, 8), 2.0, dtype=torch.bfloat16)
    wv = torch.full((4, 4), 3.0, dtype=torch.bfloat16)
    save_file(
        {
            "model.language_model.layers.0.self_attn.q_proj.weight": w1,
            "model.language_model.layers.0.self_attn.v_proj.weight": w2,
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight": wv,
        },
        str(base_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )
    (base_dir / "config.json").write_text('{"model_type": "gemma4"}', encoding="utf-8")
    (base_dir / "generation_config.json").write_text(
        '{"eos_token_id": [1, 106, 50]}', encoding="utf-8"
    )

    # Synthetic PEFT adapter with base_model.model. prefix (r=2, alpha=4 -> scale=2.0)
    a = torch.full((2, 8), 0.1, dtype=torch.bfloat16)
    b = torch.full((8, 2), 0.5, dtype=torch.bfloat16)
    save_file(
        {
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": b,
            "base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_A.weight": (
                a.clone()
            ),
            "base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_B.weight": (
                b.clone()
            ),
        },
        str(adapter_dir / "adapter_model.safetensors"),
    )
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8"
    )

    assert strip_peft_prefix(
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
    ) == ("model.language_model.layers.0.self_attn.q_proj.weight", "A")

    # Force multi-shard output via tiny max_shard_bytes
    stats = stream_merge_safetensors_fp32(
        base_dir=base_dir,
        adapter_dir=adapter_dir,
        output_dir=out_dir,
        max_shard_bytes=150,
    )
    assert stats["fused_tensor_count"] == 2
    assert stats["expected_lora_tensor_count"] == 2
    assert stats["total_tensors_out"] == stats["total_tensors_in"] == 3
    assert stats["output_shards"] >= 2
    assert stats["max_delta"] == pytest.approx(0.2, abs=0.01)
    assert (out_dir / "model.safetensors.index.json").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "generation_config.json").is_file()

    # Verify exact merged math: w1 (1.0) + (0.5 * 0.1 * 2) * 2.0 = 1.2
    idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    q_shard = idx["weight_map"]["model.language_model.layers.0.self_attn.q_proj.weight"]
    merged_q = load_file(str(out_dir / q_shard))[
        "model.language_model.layers.0.self_attn.q_proj.weight"
    ]
    assert merged_q.dtype == torch.bfloat16
    assert float(merged_q[0, 0].item()) == pytest.approx(1.2, abs=0.02)


def test_torture_60_probe_suite_schema_and_balance():
    from collections import Counter

    from src.eval.eval_torture_60 import DEFAULT_PROBES_PATH, load_probes

    probes = load_probes(DEFAULT_PROBES_PATH)
    assert len(probes) == 60
    assert len({p["probe_id"] for p in probes}) == 60
    assert Counter(p["language"] for p in probes) == {"en": 20, "hi": 20, "ta": 20}
    assert Counter(p["bucket"] for p in probes) == {
        "pop_lookup": 12,
        "fertilizer_npk": 10,
        "spray_and_units": 10,
        "cibrc_ban": 10,
        "slot_filling": 10,
        "out_of_corpus_abstention": 8,
    }
    noisy_count = sum(1 for p in probes if p.get("noisy"))
    assert noisy_count >= 21, f"Expected >=35% noisy probes, got {noisy_count}/60"
    dynamic_ban_probes = [p for p in probes if p.get("dynamic_test_bans")]
    assert len(dynamic_ban_probes) == 4
