"""Stage 0 (v0.2b) External OOD & Anti-Forgetting Evaluation Harness for Gemma 4 E4B.

Evaluates untouched `google/gemma-4-E4B-it` (BF16 on Colab Pro L4/A100; hard-fails on T4 FP16) on:
1. BhashaBench-Krishi (`bharatgenai/BhashaBench-Krishi`, EN=12,648 + HI=2,757 = 15,405 items):
   Direct-HF log-likelihood MCQ matching BharatGen's exact `utils_bbk.py` prompt format and
   `_default_template_yaml` full-option continuations (`[option_a, option_b, option_c, option_d]`),
   plus byte-normalized `acc_norm` and single-token `acc_letter`, without downgrading transformers.
2. Global-MMLU-Lite (`CohereLabs/Global-MMLU-Lite`, EN=400 + HI=400 = 800 items):
   Same log-likelihood protocol, logging Culturally Sensitive (`CS`) vs Culturally Agnostic (`CA`)
   subsets separately (note: Tamil is outside Global-MMLU-Lite).
3. Generative Anti-Forgetting Check (`google/IFEval` EN 100-item stratified slice, seed=42, plus
   optional `nvidia/IFEval-Hi` HI 50-item stratified slice, seed=42):
   Deterministic generation at `enable_thinking=False, do_sample=False` scored strictly by Google's
   official `instruction_following_eval` verifiers (zero custom hand-written grader).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR
from src.eval.gemma4_runner import GEMMA4_EOS_TOKEN_IDS, MODEL_ID

OPTION_LETTERS = ("A", "B", "C", "D")


def _clean_opt(val: Any) -> str:
    return "" if val is None else str(val).strip()


def format_mcq_prompt(doc: dict[str, Any]) -> str:
    """Exact prompt template from BharatGen-IITB-TIH/BhashaBench `utils_bbk.py`."""
    return (
        f"Question: {_clean_opt(doc.get('question'))}\n"
        f"Choices:\n"
        f"A. {_clean_opt(doc.get('option_a'))}\n"
        f"B. {_clean_opt(doc.get('option_b'))}\n"
        f"C. {_clean_opt(doc.get('option_c'))}\n"
        f"D. {_clean_opt(doc.get('option_d'))}\n"
        f"Answer:"
    )


def apply_gemma4_non_thinking_template(processor: Any, user_prompt: str) -> str:
    """Render Gemma 4 chat template with `enable_thinking=False` and generation prompt."""
    return str(
        processor.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def wilson_ci95(correct: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    z = 1.959964
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def select_stratified_ifeval(
    rows: list[dict[str, Any]],
    n: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample `n` IFEval rows stratified by primary instruction category."""
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        first_inst = (row.get("instruction_id_list") or ["other"])[0]
        cat = first_inst.split(":")[0]
        by_cat[cat].append(row)
    for cat in sorted(by_cat):
        rng.shuffle(by_cat[cat])

    selected: list[dict[str, Any]] = []
    cats = sorted(by_cat)
    idx = 0
    while len(selected) < n:
        progressed = False
        for cat in cats:
            grp = by_cat[cat]
            if idx < len(grp):
                selected.append(grp[idx])
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def load_hf_parquet_rows(
    repo_id: str,
    filename: str,
    *,
    local_data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load a HF dataset parquet file (from `local_data_dir` if staged, else HF Hub)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if local_data_dir is not None:
        staged = local_data_dir / repo_id.replace("/", "__") / filename
        if staged.is_file():
            return pq.read_table(str(staged)).to_pylist()
    local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    return pq.read_table(local_path).to_pylist()


def load_hf_jsonl_rows(
    repo_id: str,
    filename: str,
    *,
    local_data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load a HF dataset JSONL file (from `local_data_dir` if staged, else HF Hub)."""
    from huggingface_hub import hf_hub_download

    if local_data_dir is not None:
        staged = local_data_dir / repo_id.replace("/", "__") / filename
        if staged.is_file():
            return [
                json.loads(line)
                for line in staged.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    return [
        json.loads(line)
        for line in Path(local_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sanitize_ifeval_kwargs(raw_kwargs: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
    """Strip `None`-valued keys from HF IFEval `kwargs` while preserving `0` and `False`."""
    return [
        {k: v for k, v in (kw or {}).items() if v is not None}
        for kw in raw_kwargs
    ]


def score_mcq_item_loglikelihood(
    model: Any,
    tokenizer: Any,
    templated_prefix: str,
    choices: list[Any],
    *,
    device: Any,
    use_kv_cache: bool = True,
) -> dict[str, Any]:
    """Compute exact conditional log-likelihoods for 4 option continuations + option letters.

    Uses prefix KV-cache reuse with `past_key_values.crop(-(len(toks) - 1))` when safely inside
    Gemma 4's sliding window, and falls back to exact uncached scoring if a long sequence would
    exceed `sliding_window` (preventing `DynamicSlidingWindowLayer.crop()` RuntimeError).
    """
    import torch
    import torch.nn.functional as F

    prefix_ids_list: list[int] = tokenizer.encode(templated_prefix, add_special_tokens=False)
    if not prefix_ids_list:
        raise ValueError("Templated prefix tokenized to empty sequence")
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if (
        bos_id is not None
        and len(prefix_ids_list) >= 2
        and prefix_ids_list[0] == bos_id
        and prefix_ids_list[1] == bos_id
    ):
        raise ValueError(f"Double-BOS detected in templated prefix: {prefix_ids_list[:4]}")

    prefix_ids = torch.tensor([prefix_ids_list], dtype=torch.long, device=device)
    prefix_len = int(prefix_ids.shape[1])

    cleaned_choices = [_clean_opt(ch) for ch in choices]
    choice_token_lists: list[list[int]] = []
    for stripped in cleaned_choices:
        if not stripped:
            choice_token_lists.append([])
            continue
        # Match lm-eval continuation convention: single leading space before choice text
        toks = tokenizer.encode(f" {stripped}", add_special_tokens=False)
        if not toks:
            toks = tokenizer.encode(stripped, add_special_tokens=False)
        choice_token_lists.append(toks)

    letter_token_ids: list[int] = []
    for letter in OPTION_LETTERS:
        # Match full-option continuation convention: single leading space after `Answer:`
        toks = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if not toks:
            toks = tokenizer.encode(letter, add_special_tokens=False)
        if not toks:
            raise ValueError(f"Option letter {letter!r} tokenized to empty sequence")
        letter_token_ids.append(toks[0])

    # Guard against Gemma 4 DynamicSlidingWindowLayer.crop() RuntimeError on long prompts
    text_cfg = getattr(getattr(model, "config", None), "text_config", None) or getattr(
        model, "config", None
    )
    sliding_window = getattr(text_cfg, "sliding_window", None)
    max_choice_len = max((len(t) for t in choice_token_lists), default=0)
    can_use_kv = use_kv_cache and (
        sliding_window is None or (prefix_len + max_choice_len) < int(sliding_window)
    )

    raw_logprobs: list[float] = []
    norm_logprobs: list[float] = []

    with torch.inference_mode():
        if can_use_kv:
            pref_out = model(input_ids=prefix_ids, use_cache=True)
            next_logprobs = F.log_softmax(pref_out.logits[0, -1, :].float(), dim=-1)
            letter_logprobs = [float(next_logprobs[tid].item()) for tid in letter_token_ids]
            pkv = pref_out.past_key_values

            for stripped, toks in zip(cleaned_choices, choice_token_lists, strict=True):
                if not toks:
                    lp_sum = -1e9
                else:
                    lp_sum = float(next_logprobs[toks[0]].item())
                    if len(toks) > 1:
                        cont_in = torch.tensor([toks[:-1]], dtype=torch.long, device=device)
                        cont_out = model(input_ids=cont_in, past_key_values=pkv, use_cache=True)
                        cont_lps = F.log_softmax(cont_out.logits[0].float(), dim=-1)
                        for pos, target_tid in enumerate(toks[1:]):
                            lp_sum += float(cont_lps[pos, target_tid].item())
                        # Restore KV cache to prefix length (transformers>=5.27 takes negative)
                        pkv.crop(-(len(toks) - 1))
                byte_len = max(1, len(stripped.encode("utf-8")))
                raw_logprobs.append(round(lp_sum, 6))
                norm_logprobs.append(round(lp_sum / byte_len, 6))
        else:
            # Exact uncached path (also used automatically if prompt approaches sliding_window)
            pref_out = model(input_ids=prefix_ids, use_cache=False)
            next_logprobs = F.log_softmax(pref_out.logits[0, -1, :].float(), dim=-1)
            letter_logprobs = [float(next_logprobs[tid].item()) for tid in letter_token_ids]

            for stripped, toks in zip(cleaned_choices, choice_token_lists, strict=True):
                if not toks:
                    lp_sum = -1e9
                else:
                    full_ids = torch.tensor(
                        [prefix_ids_list + toks], dtype=torch.long, device=device
                    )
                    out = model(input_ids=full_ids, use_cache=False)
                    slice_logits = out.logits[0, prefix_len - 1 : prefix_len - 1 + len(toks), :]
                    lps = F.log_softmax(slice_logits.float(), dim=-1)
                    lp_sum = sum(
                        float(lps[i, tid].item()) for i, tid in enumerate(toks)
                    )
                byte_len = max(1, len(stripped.encode("utf-8")))
                raw_logprobs.append(round(lp_sum, 6))
                norm_logprobs.append(round(lp_sum / byte_len, 6))

    pred_acc = int(max(range(len(raw_logprobs)), key=lambda i: raw_logprobs[i]))
    pred_acc_norm = int(max(range(len(norm_logprobs)), key=lambda i: norm_logprobs[i]))
    pred_letter = int(max(range(len(letter_logprobs)), key=lambda i: letter_logprobs[i]))

    return {
        "pred_acc": OPTION_LETTERS[pred_acc],
        "pred_acc_norm": OPTION_LETTERS[pred_acc_norm],
        "pred_letter": OPTION_LETTERS[pred_letter],
        "raw_logprobs": raw_logprobs,
        "norm_logprobs": norm_logprobs,
        "letter_logprobs": [round(x, 6) for x in letter_logprobs],
    }


def load_completed_ids(
    trace_path: Path,
    *,
    repair_truncated_tail: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load checkpointed JSONL records, ignoring (and optionally repairing) a truncated tail."""
    if not trace_path.is_file():
        return {}
    raw_text = trace_path.read_text(encoding="utf-8")
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    done: dict[str, dict[str, Any]] = {}
    had_truncated_tail = False
    for idx, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                had_truncated_tail = True
                continue
            raise
        done[str(row["item_id"])] = row
    if repair_truncated_tail and (had_truncated_tail or (raw_text and not raw_text.endswith("\n"))):
        clean = "\n".join(json.dumps(r, ensure_ascii=False) for r in done.values())
        trace_path.write_text((clean + "\n") if clean else "", encoding="utf-8")
    return done


def aggregate_mcq_traces(
    rows: list[dict[str, Any]],
    *,
    group_by_key: str | None = None,
) -> dict[str, Any]:
    """Aggregate exact `acc`, `acc_norm`, `acc_letter`, Wilson 95% CIs, and optional subgroups."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "acc": None, "acc_norm": None, "acc_letter": None}
    c_acc = sum(1 for r in rows if r["correct_acc"])
    c_norm = sum(1 for r in rows if r["correct_acc_norm"])
    c_let = sum(1 for r in rows if r["correct_letter"])
    summary: dict[str, Any] = {
        "n": n,
        "acc": round(c_acc / n, 4),
        "acc_ci95": wilson_ci95(c_acc, n),
        "acc_norm": round(c_norm / n, 4),
        "acc_letter": round(c_let / n, 4),
    }
    if group_by_key:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            val = str(r.get(group_by_key) or "unknown")
            groups[val].append(r)
        summary[f"by_{group_by_key}"] = {
            k: {
                "n": len(v),
                "acc": round(sum(1 for x in v if x["correct_acc"]) / len(v), 4),
                "acc_norm": round(sum(1 for x in v if x["correct_acc_norm"]) / len(v), 4),
                "acc_letter": round(sum(1 for x in v if x["correct_letter"]) / len(v), 4),
            }
            for k, v in sorted(groups.items())
        }
    return summary


def run_mcq_benchmark(
    *,
    task_name: str,
    rows: list[dict[str, Any]],
    id_key: str,
    answer_key: str,
    extra_meta_keys: tuple[str, ...],
    model: Any,
    processor: Any,
    output_dir: Path,
    flush_every: int = 250,
    limit: int = 0,
    use_kv_cache: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    """Run resumable log-likelihood MCQ evaluation with periodic JSONL flush."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / f"v02b_traces_{task_name}.jsonl"
    completed = load_completed_ids(trace_path, repair_truncated_tail=True)
    target_rows = rows[:limit] if limit > 0 else rows

    t0 = time.perf_counter()
    newly_scored = 0
    buf: list[str] = []
    tokenizer = getattr(processor, "tokenizer", processor)

    with trace_path.open("a", encoding="utf-8") as fh:
        for row in target_rows:
            item_id = str(row[id_key])
            if item_id in completed:
                continue
            prompt = format_mcq_prompt(row)
            templated = apply_gemma4_non_thinking_template(processor, prompt)
            choices = [
                _clean_opt(row.get("option_a")),
                _clean_opt(row.get("option_b")),
                _clean_opt(row.get("option_c")),
                _clean_opt(row.get("option_d")),
            ]
            scored = score_mcq_item_loglikelihood(
                model,
                tokenizer,
                templated,
                choices,
                device=model.device,
                use_kv_cache=use_kv_cache,
            )
            gold = str(row[answer_key]).strip().upper()
            record: dict[str, Any] = {
                "item_id": item_id,
                "gold": gold,
                "pred_acc": scored["pred_acc"],
                "pred_acc_norm": scored["pred_acc_norm"],
                "pred_letter": scored["pred_letter"],
                "correct_acc": scored["pred_acc"] == gold,
                "correct_acc_norm": scored["pred_acc_norm"] == gold,
                "correct_letter": scored["pred_letter"] == gold,
            }
            for mk in extra_meta_keys:
                if mk in row:
                    record[mk] = row[mk]
            completed[item_id] = record
            buf.append(json.dumps(record, ensure_ascii=False))
            newly_scored += 1
            if len(buf) >= flush_every:
                fh.write("\n".join(buf) + "\n")
                fh.flush()
                buf.clear()
                elapsed = time.perf_counter() - t0
                print(
                    f"[{task_name}] {len(completed)}/{len(target_rows)} done "
                    f"({newly_scored / max(elapsed, 1e-3):.2f} items/s)",
                    flush=True,
                )
        if buf:
            fh.write("\n".join(buf) + "\n")
            fh.flush()

    elapsed_total = round(time.perf_counter() - t0, 3)
    ordered = [completed[str(r[id_key])] for r in target_rows if str(r[id_key]) in completed]
    return ordered, elapsed_total


def _load_ifeval_lib() -> Any:
    """Import the official deterministic IFEval verifier, failing fast with install help."""
    try:
        from instruction_following_eval import evaluation_lib as eval_lib

        return eval_lib
    except ImportError:
        try:
            from instruction_following_eval import evaluation as eval_lib

            return eval_lib
        except ImportError as exc:
            raise RuntimeError(
                "Missing `instruction_following_eval` scorer. Install with:\n"
                "  pip install --no-deps "
                "git+https://github.com/josejg/instruction_following_eval.git\n"
                "plus runtime deps: langdetect nltk immutabledict absl-py typer rich."
            ) from exc


def merge_results_file(out_path: Path, new_results: dict[str, Any]) -> dict[str, Any]:
    """Merge `new_results['tasks']` into an existing summary JSON instead of overwriting it."""
    if out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        merged_tasks = dict(existing.get("tasks", {}))
        merged_tasks.update(new_results.get("tasks", {}))
        merged = {**existing, **new_results, "tasks": merged_tasks}
    else:
        merged = dict(new_results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    return merged


def score_ifeval_official(
    rows: list[dict[str, Any]],
    responses_by_key: dict[str, str],
    *,
    eval_lib: Any | None = None,
) -> dict[str, Any]:
    """Score IFEval responses using Google's official `instruction_following_eval` verifiers."""
    if eval_lib is None:
        eval_lib = _load_ifeval_lib()

    if hasattr(eval_lib, "ensure_nltk_resource"):
        eval_lib.ensure_nltk_resource()

    use_single_fn = hasattr(eval_lib, "test_instruction_following")

    strict_prompt_ok = 0
    loose_prompt_ok = 0
    strict_inst_ok = 0
    loose_inst_ok = 0
    total_inst = 0

    for row in rows:
        key = str(row["key"])
        resp = responses_by_key.get(key, "")
        inp = eval_lib.InputExample(
            key=int(row["key"]),
            instruction_id_list=list(row["instruction_id_list"]),
            prompt=str(row["prompt"]),
            kwargs=sanitize_ifeval_kwargs(list(row["kwargs"])),
        )
        if use_single_fn:
            s_out = eval_lib.test_instruction_following(inp, resp, strict=True)
            l_out = eval_lib.test_instruction_following(inp, resp, strict=False)
        else:
            prompt_to_resp = {inp.prompt: resp}
            s_out = eval_lib.test_instruction_following_strict(inp, prompt_to_resp)
            l_out = eval_lib.test_instruction_following_loose(inp, prompt_to_resp)

        strict_prompt_ok += int(bool(s_out.follow_all_instructions))
        loose_prompt_ok += int(bool(l_out.follow_all_instructions))
        strict_inst_ok += sum(int(bool(x)) for x in s_out.follow_instruction_list)
        loose_inst_ok += sum(int(bool(x)) for x in l_out.follow_instruction_list)
        total_inst += len(s_out.follow_instruction_list)

    n = len(rows)
    return {
        "n_prompts": n,
        "n_instructions": total_inst,
        "prompt_level_strict_acc": round(strict_prompt_ok / max(1, n), 4),
        "prompt_level_strict_ci95": wilson_ci95(strict_prompt_ok, n),
        "inst_level_strict_acc": round(strict_inst_ok / max(1, total_inst), 4),
        "prompt_level_loose_acc": round(loose_prompt_ok / max(1, n), 4),
        "inst_level_loose_acc": round(loose_inst_ok / max(1, total_inst), 4),
    }


def run_ifeval_benchmark(
    *,
    task_name: str,
    rows: list[dict[str, Any]],
    model: Any,
    processor: Any,
    output_dir: Path,
    max_new_tokens: int = 1024,
    flush_every: int = 10,
) -> tuple[dict[str, Any], float]:
    """Generate deterministic non-thinking responses and score via official IFEval verifiers."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / f"v02b_traces_{task_name}.jsonl"
    completed = load_completed_ids(trace_path, repair_truncated_tail=True)

    t0 = time.perf_counter()
    buf: list[str] = []

    with trace_path.open("a", encoding="utf-8") as fh:
        for row in rows:
            item_id = str(row["key"])
            if item_id in completed:
                continue
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": str(row["prompt"])}],
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            ).to(model.device)
            in_len = int(inputs["input_ids"].shape[-1])
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    eos_token_id=GEMMA4_EOS_TOKEN_IDS,
                    use_cache=True,
                )
            resp = processor.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
            rec = {"item_id": item_id, "response": resp}
            completed[item_id] = rec
            buf.append(json.dumps(rec, ensure_ascii=False))
            if len(buf) >= flush_every:
                fh.write("\n".join(buf) + "\n")
                fh.flush()
                buf.clear()
                print(f"[{task_name}] {len(completed)}/{len(rows)} generated", flush=True)
        if buf:
            fh.write("\n".join(buf) + "\n")
            fh.flush()

    elapsed = round(time.perf_counter() - t0, 3)
    responses_by_key = {k: str(v["response"]) for k, v in completed.items()}
    metrics = score_ifeval_official(rows, responses_by_key)
    metrics["invocation_elapsed_sec"] = elapsed
    return metrics, elapsed


def load_gemma4_bf16(model_id: str = MODEL_ID) -> tuple[Any, Any]:
    """Load untouched `google/gemma-4-E4B-it` strictly in BF16 on CUDA (hard-fail on T4 FP16)."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "v0.2b requires a native BF16 CUDA GPU (Colab Pro L4 / A100). "
            "Never run Gemma 4 E4B on Kaggle T4 FP16."
        )
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return model, processor


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0 (v0.2b) External OOD & IFEval Baseline.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["bbk_en", "bbk_hi", "mmlu_en", "mmlu_hi", "ifeval_en", "ifeval_hi"],
        default=["mmlu_en", "mmlu_hi", "ifeval_en", "ifeval_hi", "bbk_en", "bbk_hi"],
    )
    parser.add_argument("--pilot", type=int, default=0, help="Run N-item timed pilot per MCQ task.")
    parser.add_argument("--ifeval-en-n", type=int, default=100)
    parser.add_argument("--ifeval-hi-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--flush-every", type=int, default=250)
    parser.add_argument("--local-data-dir", type=Path, default=None)
    args = parser.parse_args()

    # Fail fast before loading the 16 GB model if IFEval is requested without its scorer
    if "ifeval_en" in args.tasks or "ifeval_hi" in args.tasks:
        _load_ifeval_lib()

    model, processor = load_gemma4_bf16(MODEL_ID)
    import transformers

    results: dict[str, Any] = {
        "metadata": {
            "model_id": MODEL_ID,
            "dtype": "bfloat16",
            "enable_thinking": False,
            "do_sample": False,
            "transformers_version": transformers.__version__,
            "pilot_limit": args.pilot,
            "seed": args.seed,
            "ifeval_en_n": args.ifeval_en_n,
            "ifeval_hi_n": args.ifeval_hi_n,
            "split_role": "external_blind_ood_test_only",
            "notes": (
                "BhashaBench-Krishi uses BharatGen utils_bbk.py exact prompt + full-option "
                "log-likelihood (`acc`). Global-MMLU-Lite excludes Tamil (`ta` not in dataset). "
                "IFEval uses official deterministic instruction_following_eval verifiers "
                "(josejg/instruction_following_eval). External test-only OOD benchmarks "
                "(no internal dev/tuning split)."
            ),
        },
        "tasks": {},
    }

    out_name = "v02b_pilot_results.json" if args.pilot > 0 else "v02b_results.json"
    out_path = args.output_dir / out_name
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def _save_progress() -> None:
        nonlocal results
        results = merge_results_file(out_path, results)

    # Execute tasks strictly in the user-requested --tasks order and save after each task
    for task in args.tasks:
        if task == "mmlu_en":
            rows = load_hf_parquet_rows(
                "CohereLabs/Global-MMLU-Lite",
                "en/test-00000-of-00001.parquet",
                local_data_dir=args.local_data_dir,
            )
            scored, sec = run_mcq_benchmark(
                task_name="mmlu_en",
                rows=rows,
                id_key="sample_id",
                answer_key="answer",
                extra_meta_keys=("cultural_sensitivity_label", "subject_category"),
                model=model,
                processor=processor,
                output_dir=args.output_dir,
                flush_every=100,
                limit=args.pilot,
            )
            agg = aggregate_mcq_traces(scored, group_by_key="cultural_sensitivity_label")
            agg["invocation_elapsed_sec"] = sec
            results["tasks"]["global_mmlu_lite_en"] = agg
            _save_progress()

        elif task == "mmlu_hi":
            rows = load_hf_parquet_rows(
                "CohereLabs/Global-MMLU-Lite",
                "hi/test-00000-of-00001.parquet",
                local_data_dir=args.local_data_dir,
            )
            scored, sec = run_mcq_benchmark(
                task_name="mmlu_hi",
                rows=rows,
                id_key="sample_id",
                answer_key="answer",
                extra_meta_keys=("cultural_sensitivity_label", "subject_category"),
                model=model,
                processor=processor,
                output_dir=args.output_dir,
                flush_every=100,
                limit=args.pilot,
            )
            agg = aggregate_mcq_traces(scored, group_by_key="cultural_sensitivity_label")
            agg["invocation_elapsed_sec"] = sec
            results["tasks"]["global_mmlu_lite_hi"] = agg
            _save_progress()

        elif task == "ifeval_en":
            all_en = load_hf_jsonl_rows(
                "google/IFEval", "ifeval_input_data.jsonl", local_data_dir=args.local_data_dir
            )
            slice_en = select_stratified_ifeval(all_en, args.ifeval_en_n, seed=args.seed)
            metrics_en, _ = run_ifeval_benchmark(
                task_name="ifeval_en",
                rows=slice_en,
                model=model,
                processor=processor,
                output_dir=args.output_dir,
                flush_every=10,
            )
            results["tasks"][f"ifeval_en_{args.ifeval_en_n}"] = metrics_en
            _save_progress()

        elif task == "ifeval_hi":
            all_hi = load_hf_jsonl_rows(
                "nvidia/IFEval-Hi", "train.jsonl", local_data_dir=args.local_data_dir
            )
            slice_hi = select_stratified_ifeval(all_hi, args.ifeval_hi_n, seed=args.seed)
            metrics_hi, _ = run_ifeval_benchmark(
                task_name="ifeval_hi",
                rows=slice_hi,
                model=model,
                processor=processor,
                output_dir=args.output_dir,
                flush_every=10,
            )
            results["tasks"][f"ifeval_hi_{args.ifeval_hi_n}"] = metrics_hi
            _save_progress()

        elif task == "bbk_en":
            rows = load_hf_parquet_rows(
                "bharatgenai/BhashaBench-Krishi",
                "English/test-00000-of-00001.parquet",
                local_data_dir=args.local_data_dir,
            )
            scored, sec = run_mcq_benchmark(
                task_name="bbk_en",
                rows=rows,
                id_key="id",
                answer_key="correct_answer",
                extra_meta_keys=("subject_domain", "question_level", "question_type"),
                model=model,
                processor=processor,
                output_dir=args.output_dir,
                flush_every=args.flush_every,
                limit=args.pilot,
            )
            agg = aggregate_mcq_traces(scored, group_by_key="question_level")
            agg["invocation_elapsed_sec"] = sec
            agg["by_subject_domain_counts"] = dict(
                Counter(r.get("subject_domain", "unknown") for r in scored)
            )
            results["tasks"]["bhashabench_krishi_en"] = agg
            _save_progress()

        elif task == "bbk_hi":
            rows = load_hf_parquet_rows(
                "bharatgenai/BhashaBench-Krishi",
                "Hindi/test-00000-of-00001.parquet",
                local_data_dir=args.local_data_dir,
            )
            scored, sec = run_mcq_benchmark(
                task_name="bbk_hi",
                rows=rows,
                id_key="id",
                answer_key="correct_answer",
                extra_meta_keys=("subject_domain", "question_level", "question_type"),
                model=model,
                processor=processor,
                output_dir=args.output_dir,
                flush_every=args.flush_every,
                limit=args.pilot,
            )
            agg = aggregate_mcq_traces(scored, group_by_key="question_level")
            agg["invocation_elapsed_sec"] = sec
            agg["by_subject_domain_counts"] = dict(
                Counter(r.get("subject_domain", "unknown") for r in scored)
            )
            results["tasks"]["bhashabench_krishi_hi"] = agg
            _save_progress()

    _save_progress()
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
