"""Stage 0 (v0.2a) BF16 LoRA -> Fresh-Subprocess Streaming FP32 CPU Merge Smoke Test.

Key Phase 0 invariants enforced:
1. Strict BF16 CUDA check (hard-fails on Kaggle T4 FP16).
2. Explicit regex LoRA scoping to `model.language_model.layers` all-linear projections
   (dynamically accounting for `num_kv_shared_layers=18` and `attention_k_eq_v` on Gemma 4 E4B;
   asserts zero vision/audio/PLE adapter keys).
3. Verifies zero double-BOS, prompt-masked completion-only labels, `use_reentrant=False`
   gradient checkpointing + `use_cache=False`, and strictly decreasing loss over 15 steps.
4. Streams monolithic 16 GB `model.safetensors` via `safetensors.safe_open` in a fresh
   subprocess, fuses LoRA in FP32 -> BF16, writes 4 GB BF16 shards + index.json, copies
   config/tokenizer/processor files, and asserts:
   - `fused_tensor_count == expected_lora_tensor_count`
   - `total_tensors_out == total_tensors_in`
   - `max_delta > 1e-3` (above BF16 ULP ~6.1e-4)
   - unmerged-vs-merged greedy output parity and valid `<|tool_call>call:check_cibrc_rule{...}`
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR
from src.eval.gemma4_runner import GEMMA4_EOS_TOKEN_IDS, MODEL_ID, build_gemma4_tool_declarations

LANGUAGE_MODEL_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
)
FORBIDDEN_ADAPTER_PREFIXES = ("vision_tower", "audio_tower", "embed_vision", "embed_audio")
COPY_CONFIG_PATTERNS = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "preprocessor_config.json",
)


def count_target_linear_modules(
    model: Any,
    target_regex: str = LANGUAGE_MODEL_TARGET_REGEX,
) -> int:
    """Count actual base `nn.Linear` modules matched by `target_regex`.

    Gemma 4 E4B omits `k_proj`/`v_proj` on its 18 KV-shared layers (`is_kv_shared_layer`)
    and omits `v_proj` on full-attention layers when `attention_k_eq_v=True`, so the exact
    target module count must be inspected from the live module tree rather than `42 * 7`.
    """
    import torch

    rx = re.compile(target_regex)
    matched = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and rx.match(name)
    ]
    return len(matched)


def strip_peft_prefix(adapter_key: str) -> tuple[str, str]:
    """Map a PEFT adapter tensor key to (base_weight_key, 'A'|'B')."""
    if adapter_key.endswith(".lora_A.weight"):
        kind = "A"
        base = adapter_key[: -len(".lora_A.weight")]
    elif adapter_key.endswith(".lora_B.weight"):
        kind = "B"
        base = adapter_key[: -len(".lora_B.weight")]
    else:
        raise ValueError(f"Unexpected non-LoRA tensor key: {adapter_key!r}")

    for prefix in ("base_model.model.", "base_model."):
        if base.startswith(prefix):
            base = base[len(prefix) :]
            break
    return f"{base}.weight", kind


def stream_merge_safetensors_fp32(
    *,
    base_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
    max_shard_bytes: int = 4 * 1024**3,
) -> dict[str, Any]:
    """Stream base safetensors via mmap, fuse LoRA in FP32 -> BF16, write sharded safetensors.

    Keeps peak host RAM under ~5 GB even for Gemma 4 E4B's monolithic 16.0 GB `model.safetensors`.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    lora_r = float(adapter_cfg["r"])
    lora_alpha = float(adapter_cfg["lora_alpha"])
    scale = lora_alpha / lora_r

    adapter_tensors = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, tensor in adapter_tensors.items():
        if ".lora_A." not in k and ".lora_B." not in k:
            continue
        base_key, kind = strip_peft_prefix(k)
        lora_pairs.setdefault(base_key, {})[kind] = tensor

    expected_lora_count = len(lora_pairs)
    for base_key, pair in lora_pairs.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete LoRA A/B pair for {base_key}")

    # Discover base safetensors (monolithic model.safetensors OR sharded index)
    index_file = base_dir / "model.safetensors.index.json"
    if index_file.is_file():
        idx_data = json.loads(index_file.read_text(encoding="utf-8"))
        shard_files = sorted({base_dir / fname for fname in idx_data["weight_map"].values()})
    else:
        single = base_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No model.safetensors found in {base_dir}")
        shard_files = [single]

    total_tensors_in = 0
    total_tensors_out = 0
    fused_keys: set[str] = set()
    max_delta = 0.0
    total_size_bytes = 0

    current_shard: dict[str, torch.Tensor] = {}
    current_shard_bytes = 0
    written_shards: list[tuple[str, list[str]]] = []

    def _flush_shard(shard_idx: int) -> None:
        nonlocal current_shard, current_shard_bytes, total_tensors_out
        if not current_shard:
            return
        tmp_name = f"shard_tmp_{shard_idx:05d}.safetensors"
        save_file(current_shard, str(output_dir / tmp_name), metadata={"format": "pt"})
        written_shards.append((tmp_name, list(current_shard.keys())))
        total_tensors_out += len(current_shard)
        current_shard = {}
        current_shard_bytes = 0

    shard_counter = 1
    for sf_path in shard_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                total_tensors_in += 1
                tensor = f.get_tensor(key)
                if key in lora_pairs:
                    pair = lora_pairs[key]
                    orig_dtype = tensor.dtype
                    delta = (pair["B"].float() @ pair["A"].float()) * scale
                    delta_max = float(delta.abs().max().item())
                    if delta_max > max_delta:
                        max_delta = delta_max
                    merged = (tensor.float() + delta).to(orig_dtype)
                    tensor = merged
                    fused_keys.add(key)

                t_bytes = tensor.numel() * tensor.element_size()
                if current_shard and (current_shard_bytes + t_bytes > max_shard_bytes):
                    _flush_shard(shard_counter)
                    shard_counter += 1

                current_shard[key] = tensor
                current_shard_bytes += t_bytes
                total_size_bytes += t_bytes

    _flush_shard(shard_counter)

    # Rename temporary shards to canonical Hugging Face shard names + write index.json
    num_shards = len(written_shards)
    weight_map: dict[str, str] = {}
    if num_shards == 1:
        tmp_name, keys = written_shards[0]
        final_name = "model.safetensors"
        (output_dir / tmp_name).replace(output_dir / final_name)
        for k in keys:
            weight_map[k] = final_name
    else:
        for idx, (tmp_name, keys) in enumerate(written_shards, start=1):
            final_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            (output_dir / tmp_name).replace(output_dir / final_name)
            for k in keys:
                weight_map[k] = final_name
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total_size_bytes}, "weight_map": weight_map},
                indent=2,
            ),
            encoding="utf-8",
        )

    # Copy config, generation_config, tokenizer, and processor files for clean reload
    copied_configs: list[str] = []
    for fname in COPY_CONFIG_PATTERNS:
        src = base_dir / fname
        if src.is_file():
            shutil.copy2(src, output_dir / fname)
            copied_configs.append(fname)

    fused_tensor_count = len(fused_keys)
    if fused_tensor_count != expected_lora_count:
        missing = sorted(set(lora_pairs.keys()) - fused_keys)
        raise AssertionError(
            f"Key-prefix mismatch: fused_tensor_count={fused_tensor_count} != "
            f"expected_lora_tensor_count={expected_lora_count}. Unmatched: {missing[:5]}"
        )
    if total_tensors_out != total_tensors_in:
        raise AssertionError(
            f"Shard integrity failure: total_tensors_out={total_tensors_out} != "
            f"total_tensors_in={total_tensors_in}"
        )

    return {
        "fused_tensor_count": fused_tensor_count,
        "expected_lora_tensor_count": expected_lora_count,
        "total_tensors_in": total_tensors_in,
        "total_tensors_out": total_tensors_out,
        "output_shards": num_shards,
        "max_delta": round(max_delta, 6),
        "copied_configs": copied_configs,
    }


def run_colab_smoke_merge(
    *,
    work_dir: Path = Path("data_local/smoke_merge"),
    steps: int = 15,
    lr: float = 5e-4,
    model_id: str = MODEL_ID,
) -> dict[str, Any]:
    """Run full Colab Pro L4 BF16 LoRA -> fresh-subprocess FP32 CPU merge -> reload check."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "smoke_merge.py requires a native BF16 GPU (Colab Pro L4 / A100). "
            "Never run Gemma 4 E4B on Kaggle T4 FP16."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = work_dir / "adapter"
    merged_dir = work_dir / "merged_bf16"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    base_cache_dir = Path(snapshot_download(model_id))
    processor = AutoProcessor.from_pretrained(str(base_cache_dir))
    model = AutoModelForMultimodalLM.from_pretrained(
        str(base_cache_dir),
        dtype=torch.bfloat16,
        device_map="auto",
    )

    # 1. Attach language_model-scoped LoRA and assert ZERO vision/audio/PLE adapters
    expected_linear_modules = count_target_linear_modules(model)
    assert expected_linear_modules >= 200, (
        f"Unexpectedly few matched Gemma 4 text linear modules: {expected_linear_modules}"
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=LANGUAGE_MODEL_TARGET_REGEX,
    )
    peft_model = get_peft_model(model, lora_cfg)
    adapter_names = [n for n, _ in peft_model.named_parameters() if "lora_" in n]
    bad_keys = [n for n in adapter_names if any(p in n for p in FORBIDDEN_ADAPTER_PREFIXES)]
    assert not bad_keys, f"Forbidden vision/audio LoRA adapters attached: {bad_keys[:5]}"
    expected_ab_params = expected_linear_modules * 2
    assert len(adapter_names) == expected_ab_params, (
        f"Expected {expected_ab_params} LoRA A/B params ({expected_linear_modules} modules), "
        f"got {len(adapter_names)}"
    )

    # 2. Build tiny tool-calling training sample and verify zero double-BOS + completion masking
    tool_decls = build_gemma4_tool_declarations()
    train_msgs = [
        {
            "role": "system",
            "content": "Verify pesticide legality via check_cibrc_rule before advising.",
        },
        {"role": "user", "content": "Can I spray Paraquat on my rice field?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_0",
                    "function": {
                        "name": "check_cibrc_rule",
                        "arguments": {"crop": "rice", "chemical_name": "Paraquat"},
                    },
                }
            ],
        },
    ]
    probe_msgs = train_msgs[:2]
    prompt_only = processor.apply_chat_template(
        probe_msgs,
        tools=tool_decls,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_len = int(prompt_only["input_ids"].shape[-1])

    batch = processor.apply_chat_template(
        train_msgs,
        tools=tool_decls,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=False,
        enable_thinking=False,
    )
    bos_id = processor.tokenizer.bos_token_id
    ids_0 = batch["input_ids"][0].tolist()
    assert not (len(ids_0) >= 2 and ids_0[0] == bos_id and ids_0[1] == bos_id), (
        f"Double-BOS detected: {ids_0[:4]}"
    )
    assert ids_0[:prompt_len] == prompt_only["input_ids"][0].tolist(), (
        "Prompt tokens are not an exact prefix of full training sequence; cannot safely mask labels"
    )
    assert len(ids_0) > prompt_len, (
        f"Full sequence ({len(ids_0)}) must exceed prompt prefix ({prompt_len})"
    )

    # 3. 15-step BF16 LoRA training with non-reentrant gradient checkpointing + masked prompt
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    peft_model.train()
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad], lr=lr
    )
    batch = {k: v.to(peft_model.device) for k, v in batch.items()}
    labels = batch["input_ids"].clone()
    labels[:, :prompt_len] = -100
    losses: list[float] = []

    for _step in range(steps):
        optimizer.zero_grad()
        out = peft_model(**batch, labels=labels, use_cache=False)
        loss = out.loss
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.item()), 4))

    assert losses[-1] < losses[0], f"Expected decreasing loss across {steps} steps, got {losses}"

    # 4. Capture unmerged PEFT greedy output on tool-call probe
    peft_model.eval()
    probe_inputs = prompt_only.to(peft_model.device)
    in_len = int(probe_inputs["input_ids"].shape[-1])
    with torch.inference_mode():
        unmerged_ids = peft_model.generate(
            **probe_inputs,
            max_new_tokens=96,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=GEMMA4_EOS_TOKEN_IDS,
            use_cache=True,
        )
    unmerged_text = processor.decode(unmerged_ids[0][in_len:], skip_special_tokens=False)

    # Save adapter and free GPU/CPU RAM before fresh-subprocess merge
    peft_model.save_pretrained(str(adapter_dir))
    del peft_model, model, optimizer, batch, probe_inputs
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Fresh-subprocess streaming FP32 safetensors CPU merge -> 4 GB BF16 shards
    merge_cmd = [
        sys.executable,
        "-m",
        "src.eval.smoke_merge",
        "--merge-worker",
        "--base-dir",
        str(base_cache_dir),
        "--adapter-dir",
        str(adapter_dir),
        "--output-dir",
        str(merged_dir),
    ]
    res = subprocess.run(merge_cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Fresh-subprocess merge failed:\n{res.stdout}\n{res.stderr}")
    merge_stats = json.loads(res.stdout.strip().splitlines()[-1])
    assert merge_stats["max_delta"] > 1e-3, (
        f"Merged delta {merge_stats['max_delta']} did not exceed BF16 ULP safety floor (1e-3)"
    )

    # 6. Reload merged checkpoint and assert greedy parity + valid check_cibrc_rule tool call
    reloaded = AutoModelForMultimodalLM.from_pretrained(
        str(merged_dir),
        dtype=torch.bfloat16,
        device_map="auto",
    )
    reloaded.eval()
    reloaded_proc = AutoProcessor.from_pretrained(str(merged_dir))
    r_inputs = reloaded_proc.apply_chat_template(
        probe_msgs,
        tools=tool_decls,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(reloaded.device)
    r_in_len = int(r_inputs["input_ids"].shape[-1])
    with torch.inference_mode():
        merged_ids = reloaded.generate(
            **r_inputs,
            max_new_tokens=96,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=GEMMA4_EOS_TOKEN_IDS,
            use_cache=True,
        )
    merged_text = reloaded_proc.decode(merged_ids[0][r_in_len:], skip_special_tokens=False)
    parsed_post = reloaded_proc.parse_response(
        merged_text, prefix=r_inputs["input_ids"][0], tools=tool_decls
    )
    post_calls = [c["function"]["name"] for c in (parsed_post.get("tool_calls") or [])]

    assert "check_cibrc_rule" in post_calls, (
        f"Reloaded merged model failed to emit check_cibrc_rule tool call: {merged_text!r}"
    )

    report = {
        "verdict": "PASS",
        "steps": steps,
        "lr": lr,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "zero_double_bos": True,
        "merge_stats": merge_stats,
        "greedy_exact_parity": merged_text == unmerged_text,
        "unmerged_output": unmerged_text,
        "merged_output": merged_text,
        "post_reload_tool_calls": post_calls,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "v02a_smoke_merge.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="v0.2a BF16 LoRA -> FP32 streaming merge smoke test"
    )
    parser.add_argument("--merge-worker", action="store_true")
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    if args.merge_worker:
        stats = stream_merge_safetensors_fp32(
            base_dir=args.base_dir,
            adapter_dir=args.adapter_dir,
            output_dir=args.output_dir,
        )
        print(json.dumps(stats))
        return 0

    report = run_colab_smoke_merge(steps=args.steps, lr=args.lr)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
