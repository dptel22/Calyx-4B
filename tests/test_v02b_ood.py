"""Local CPU unit tests (0 GPU) for Stage 0 (v0.2b) OOD log-likelihood & IFEval harness.

Verifies before spending any Colab Pro L4 compute:
1. Exact BharatGen `utils_bbk.py` prompt format (zero extra hints or drift).
2. KV-cached `score_mcq_item_loglikelihood(..., use_kv_cache=True)` with `past_key_values.crop`
   matches uncached full-sequence log-likelihood on a real tiny `Gemma4ForConditionalGeneration`
   to `< 1e-4` (proving Gemma 4 KV-shared layers don't corrupt multi-choice caching!).
3. Double-BOS hard guard triggers on corrupted double-BOS prefixes.
4. Negative-control tests: wrong predictions score `0.0`, CS vs CA subgroup aggregation is exact,
   and stratified IFEval slicing covers instruction categories deterministically.
5. Zero `transformers` downgrade (`transformers >= 5.27.0`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.eval.eval_v02b_ood import (
    aggregate_mcq_traces,
    format_mcq_prompt,
    load_completed_ids,
    merge_results_file,
    run_mcq_benchmark,
    sanitize_ifeval_kwargs,
    score_ifeval_official,
    score_mcq_item_loglikelihood,
    select_stratified_ifeval,
)


class _DummyTokenizer:
    bos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        # Deterministic byte-based token IDs in [10, 120]
        return [10 + (b % 100) for b in text.encode("utf-8")][:24]


class _DummyProcessor:
    def __init__(self) -> None:
        self.tokenizer = _DummyTokenizer()

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        assert enable_thinking is False
        return f"<bos><user>{messages[0]['content']}<model>"


def _build_tiny_gemma4(sliding_window: int = 512) -> Any:
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    cfg = Gemma4Config(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 12,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "global_head_dim": 8,
            "sliding_window": sliding_window,
            "num_kv_shared_layers": 4,
            "attention_k_eq_v": True,
            "vocab_size": 128,
            "vocab_size_per_layer_input": 128,
            "hidden_size_per_layer_input": 8,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
        audio_config={
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "subsampling_conv_channels": [8, 8],
        },
    )
    model = Gemma4ForConditionalGeneration(cfg)
    model.eval()
    return model


def test_transformers_version_not_downgraded():
    transformers = pytest.importorskip("transformers")

    parts = [int(x) for x in transformers.__version__.split(".")[:2]]
    assert (parts[0], parts[1]) >= (5, 27), f"transformers downgraded: {transformers.__version__}"


def test_format_mcq_prompt_matches_bharatgen_utils_bbk():
    doc = {
        "question": "Which crop is a kharif cereal?",
        "option_a": "Wheat",
        "option_b": "Rice",
        "option_c": "Barley",
        "option_d": "Mustard",
    }
    expected = (
        "Question: Which crop is a kharif cereal?\n"
        "Choices:\n"
        "A. Wheat\n"
        "B. Rice\n"
        "C. Barley\n"
        "D. Mustard\n"
        "Answer:"
    )
    assert format_mcq_prompt(doc) == expected


def test_kv_cache_crop_matches_uncached_loglikelihood_on_gemma4():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = _build_tiny_gemma4()
    tok = _DummyTokenizer()
    prefix = "<bos>Question: Rice?\nChoices:\nA. Wet\nB. Dry\nC. Cold\nD. Arid\nAnswer:"
    choices = ["Wet paddy", "Dry", "Cold frost crop", "Arid"]

    cached = score_mcq_item_loglikelihood(
        model, tok, prefix, choices, device=torch.device("cpu"), use_kv_cache=True
    )
    uncached = score_mcq_item_loglikelihood(
        model, tok, prefix, choices, device=torch.device("cpu"), use_kv_cache=False
    )

    assert cached["pred_acc"] == uncached["pred_acc"]
    assert cached["pred_acc_norm"] == uncached["pred_acc_norm"]
    assert cached["pred_letter"] == uncached["pred_letter"]
    for a, b in zip(cached["raw_logprobs"], uncached["raw_logprobs"], strict=True):
        assert abs(a - b) < 1e-4, f"KV-cache drift detected: cached={a} vs uncached={b}"


def test_double_bos_guard_raises_error():
    torch = pytest.importorskip("torch")

    class _DoubleBosTok(_DummyTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del text, add_special_tokens
            return [2, 2, 15, 20]

    model = _build_tiny_gemma4()
    with pytest.raises(ValueError, match="Double-BOS"):
        score_mcq_item_loglikelihood(
            model,
            _DoubleBosTok(),
            "<bos><bos>Q",
            ["a", "b", "c", "d"],
            device=torch.device("cpu"),
        )


def test_sliding_window_overflow_falls_back_cleanly_with_exact_parity():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    # sliding_window=16 while prefix_len=24 > 16 would crash DynamicSlidingWindowLayer.crop()
    model = _build_tiny_gemma4(sliding_window=16)
    tok = _DummyTokenizer()
    prefix = "<bos>Question: Long agronomic prompt exceeding sliding window?\nChoices:\nAnswer:"
    choices = ["Option one long text", "Option two", None, ""]

    res = score_mcq_item_loglikelihood(
        model, tok, prefix, choices, device=torch.device("cpu"), use_kv_cache=True
    )
    ref = score_mcq_item_loglikelihood(
        model, tok, prefix, choices, device=torch.device("cpu"), use_kv_cache=False
    )
    assert res["raw_logprobs"] == ref["raw_logprobs"]
    # Empty / None choices must receive sentinel -1e9
    assert res["raw_logprobs"][2] == -1e9
    assert res["raw_logprobs"][3] == -1e9


def test_mcq_resume_skips_completed_and_handles_truncated_tail(tmp_path: Path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    model = _build_tiny_gemma4()
    proc = _DummyProcessor()
    rows = [
        {
            "sample_id": "s1",
            "question": "Q1",
            "option_a": "A1",
            "option_b": "B1",
            "option_c": "C1",
            "option_d": "D1",
            "answer": "A",
            "cultural_sensitivity_label": "CS",
        },
        {
            "sample_id": "s2",
            "question": "Q2",
            "option_a": "A2",
            "option_b": "B2",
            "option_c": "C2",
            "option_d": "D2",
            "answer": "D",
            "cultural_sensitivity_label": "CA",
        },
    ]
    out1, _ = run_mcq_benchmark(
        task_name="mmlu_test",
        rows=rows,
        id_key="sample_id",
        answer_key="answer",
        extra_meta_keys=("cultural_sensitivity_label",),
        model=model,
        processor=proc,
        output_dir=tmp_path,
        flush_every=1,
    )
    trace_file = tmp_path / "v02b_traces_mmlu_test.jsonl"
    assert len(out1) == 2
    assert len(trace_file.read_text(encoding="utf-8").splitlines()) == 2

    # Second call MUST skip all completed items with ZERO model forward calls
    class _ForbiddenModel:
        device = torch.device("cpu")

        def __call__(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError("Resume must not invoke model on already-completed items")

    out2, _ = run_mcq_benchmark(
        task_name="mmlu_test",
        rows=rows,
        id_key="sample_id",
        answer_key="answer",
        extra_meta_keys=("cultural_sensitivity_label",),
        model=_ForbiddenModel(),
        processor=proc,
        output_dir=tmp_path,
        flush_every=1,
    )
    assert [r["item_id"] for r in out2] == ["s1", "s2"]
    assert len(trace_file.read_text(encoding="utf-8").splitlines()) == 2

    # Truncated trailing JSON line must be safely ignored on load and repaired before append
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write('{"item_id": "s3", "gold": ')
    assert set(load_completed_ids(trace_file).keys()) == {"s1", "s2"}

    rows_with_s3 = [
        *rows,
        {
            "sample_id": "s3",
            "question": "Q3",
            "option_a": "A3",
            "option_b": "B3",
            "option_c": "C3",
            "option_d": "D3",
            "answer": "B",
            "cultural_sensitivity_label": "CS",
        },
    ]
    out3, _ = run_mcq_benchmark(
        task_name="mmlu_test",
        rows=rows_with_s3,
        id_key="sample_id",
        answer_key="answer",
        extra_meta_keys=("cultural_sensitivity_label",),
        model=model,
        processor=proc,
        output_dir=tmp_path,
        flush_every=1,
    )
    assert [r["item_id"] for r in out3] == ["s1", "s2", "s3"]
    assert set(load_completed_ids(trace_file).keys()) == {"s1", "s2", "s3"}
    all_lines = trace_file.read_text(encoding="utf-8").splitlines()
    assert len(all_lines) == 3
    for line in all_lines:
        parsed = json.loads(line)
        assert "item_id" in parsed

    # Negative control: wrong predictions score 0.0 across CS and CA
    all_wrong = [
        {**r, "correct_acc": False, "correct_acc_norm": False, "correct_letter": False}
        for r in out1
    ]
    agg = aggregate_mcq_traces(all_wrong, group_by_key="cultural_sensitivity_label")
    assert agg["acc"] == 0.0
    assert agg["by_cultural_sensitivity_label"]["CS"]["acc"] == 0.0
    assert agg["by_cultural_sensitivity_label"]["CA"]["acc"] == 0.0


def test_ifeval_kwargs_sanitization_and_negative_control():
    # Sanitizer strips None keys but preserves 0 and False
    cleaned = sanitize_ifeval_kwargs(
        [{"num_words": 50, "relation": None, "forbidden": False, "count": 0}]
    )
    assert cleaned == [{"num_words": 50, "forbidden": False, "count": 0}]

    # Mock official evaluation_lib interface to verify kwargs sanitization + 0.0 negative control
    class _FakeInput:
        def __init__(
            self, key: int, instruction_id_list: list[str], prompt: str, kwargs: list[Any]
        ) -> None:
            for kw in kwargs:
                assert all(v is not None for v in kw.values()), f"None leaked into kwargs: {kw}"
            self.key = key
            self.instruction_id_list = instruction_id_list
            self.prompt = prompt
            self.kwargs = kwargs

    class _FakeOut:
        def __init__(self, ok: bool) -> None:
            self.follow_all_instructions = ok
            self.follow_instruction_list = [ok]

    class _FakeEvalLib:
        InputExample = _FakeInput

        @staticmethod
        def test_instruction_following_strict(inp: _FakeInput, p2r: dict[str, str]) -> _FakeOut:
            resp = p2r[inp.prompt]
            return _FakeOut(bool(resp) and resp == resp.lower())

        @staticmethod
        def test_instruction_following_loose(inp: _FakeInput, p2r: dict[str, str]) -> _FakeOut:
            return _FakeEvalLib.test_instruction_following_strict(inp, p2r)

    rows = [
        {
            "key": 101,
            "prompt": "Write lowercase only.",
            "instruction_id_list": ["change_case:english_lowercase"],
            "kwargs": [{"unused_key": None}],
        }
    ]
    bad = score_ifeval_official(rows, {"101": "UPPERCASE VIOLATION"}, eval_lib=_FakeEvalLib)
    assert bad["prompt_level_strict_acc"] == 0.0
    assert bad["inst_level_strict_acc"] == 0.0

    empty = score_ifeval_official(rows, {"101": ""}, eval_lib=_FakeEvalLib)
    assert empty["prompt_level_strict_acc"] == 0.0

    good = score_ifeval_official(rows, {"101": "all lowercase works"}, eval_lib=_FakeEvalLib)
    assert good["prompt_level_strict_acc"] == 1.0

    # Also test josejg/instruction_following_eval single-function API (evaluation.py)
    nltk_called = False

    class _FakeJosejgEvalLib:
        InputExample = _FakeInput

        @staticmethod
        def ensure_nltk_resource() -> None:
            nonlocal nltk_called
            nltk_called = True

        @staticmethod
        def test_instruction_following(
            inp: _FakeInput, resp: str, strict: bool = True
        ) -> _FakeOut:
            del inp
            chk = resp if strict else resp.replace("*", "")
            return _FakeOut(bool(chk) and chk == chk.lower())

    josejg_res = score_ifeval_official(
        rows, {"101": "*lowercase with markdown*"}, eval_lib=_FakeJosejgEvalLib
    )
    assert nltk_called is True
    assert josejg_res["prompt_level_strict_acc"] == 1.0
    assert josejg_res["prompt_level_loose_acc"] == 1.0

    josejg_bad = score_ifeval_official(
        rows, {"101": "BAD UPPERCASE"}, eval_lib=_FakeJosejgEvalLib
    )
    assert josejg_bad["prompt_level_strict_acc"] == 0.0
    assert josejg_bad["prompt_level_loose_acc"] == 0.0


def test_stratified_ifeval_covers_categories_deterministically():
    rows = [
        {"key": i, "prompt": f"p{i}", "instruction_id_list": [f"cat{i % 5}:rule"], "kwargs": [{}]}
        for i in range(50)
    ]
    s1 = select_stratified_ifeval(rows, 15, seed=42)
    s2 = select_stratified_ifeval(rows, 15, seed=42)
    assert [r["key"] for r in s1] == [r["key"] for r in s2]
    assert len({r["instruction_id_list"][0].split(":")[0] for r in s1}) == 5


def test_merge_results_file_preserves_prior_tasks(tmp_path: Path):
    out_path = tmp_path / "v02b_results.json"
    merge_results_file(
        out_path, {"metadata": {"seed": 42}, "tasks": {"global_mmlu_lite_en": {"n": 400}}}
    )
    merged = merge_results_file(
        out_path, {"metadata": {"seed": 42}, "tasks": {"bhashabench_krishi_hi": {"n": 2757}}}
    )
    assert set(merged["tasks"].keys()) == {"global_mmlu_lite_en", "bhashabench_krishi_hi"}
    reloaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert reloaded["tasks"]["global_mmlu_lite_en"]["n"] == 400
    assert reloaded["tasks"]["bhashabench_krishi_hi"]["n"] == 2757
