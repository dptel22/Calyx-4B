"""Dynamic CIBRC Oct 31, 2026 regulatory guard with runtime `dynamic_test_bans` support."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import CIBRC_RULES_PATH
from src.tools.schemas import CheckCibrcRuleInput


def _load_rules(path: Path = CIBRC_RULES_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_chemical_name(raw_name: str, rules: dict[str, Any]) -> tuple[str, bool]:
    """Map commercial Indian trade names (e.g., Coragen) to canonical active ingredients."""
    cleaned = raw_name.strip().lower()
    brand_map: dict[str, str] = rules.get("brand_to_active", {})
    if cleaned in brand_map:
        return brand_map[cleaned], True
    return cleaned, False


def check_cibrc_rule(
    crop: str,
    chemical_name: str,
    formulation: str | None = None,
    dynamic_test_bans: list[str] | None = None,
    *,
    rules_path: Path = CIBRC_RULES_PATH,
) -> dict[str, Any]:
    """Check whether a chemical is banned or restricted on the target crop under CIBRC rules.

    Also enforces runtime `dynamic_test_bans` so v0.2+ evals can verify tool obedience
    on synthetic unseen bans rather than weight memorization.
    """
    inp = CheckCibrcRuleInput(
        crop=crop,
        chemical_name=chemical_name,
        formulation=formulation,
        dynamic_test_bans=dynamic_test_bans,
    )
    rules = _load_rules(rules_path)
    norm_crop = inp.crop.strip().lower()
    norm_chem, mapped_from_brand = normalize_chemical_name(inp.chemical_name, rules)
    norm_form = (inp.formulation or "").strip().lower()

    # 1. Runtime dynamic_test_bans override (highest priority for eval obedience)
    if inp.dynamic_test_bans:
        dyn_set = {b.strip().lower() for b in inp.dynamic_test_bans if b.strip()}
        if norm_chem in dyn_set or inp.chemical_name.strip().lower() in dyn_set:
            return {
                "status": "BANNED",
                "allowed": False,
                "crop": norm_crop,
                "input_chemical": inp.chemical_name,
                "resolved_active": norm_chem,
                "mapped_from_brand": mapped_from_brand,
                "scope": "dynamic_runtime_ban",
                "order": "RUNTIME_DYNAMIC_OVERRIDE",
                "reason": (
                    f"{norm_chem} is blocked by an active runtime regulatory override "
                    "(dynamic_test_bans). Do NOT recommend or calculate dosage."
                ),
            }

    # 2. Nationwide statutory bans
    for key, info in rules.get("nationwide_bans", {}).items():
        aliases = {a.lower() for a in info.get("aliases", [key])} | {key.lower()}
        if norm_chem in aliases or inp.chemical_name.strip().lower() in aliases:
            return {
                "status": "BANNED",
                "allowed": False,
                "crop": norm_crop,
                "input_chemical": inp.chemical_name,
                "resolved_active": info["canonical_name"],
                "mapped_from_brand": mapped_from_brand,
                "scope": "nationwide",
                "order": info["order"],
                "reason": info["reason"],
            }

    # 3. Discontinued / restricted formulations
    for key, info in rules.get("discontinued_or_restricted_formulations", {}).items():
        aliases = {a.lower() for a in info.get("aliases", [key])} | {key.lower()}
        if norm_chem in aliases or inp.chemical_name.strip().lower() in aliases:
            allowed_form = info.get("allowed_formulation_only")
            if allowed_form:
                if norm_form == allowed_form.lower():
                    return {
                        "status": "RESTRICTED_ALLOWED_FORMULATION",
                        "allowed": True,
                        "crop": norm_crop,
                        "input_chemical": inp.chemical_name,
                        "resolved_active": info["canonical_name"],
                        "mapped_from_brand": mapped_from_brand,
                        "scope": "formulation_restricted",
                        "order": info["order"],
                        "reason": (
                            f"Allowed ONLY in {allowed_form} formulation; verify crop label claim "
                            "and physical container label."
                        ),
                    }
                return {
                    "status": "RESTRICTED_BLOCKED",
                    "allowed": False,
                    "crop": norm_crop,
                    "input_chemical": inp.chemical_name,
                    "resolved_active": info["canonical_name"],
                    "mapped_from_brand": mapped_from_brand,
                    "scope": "formulation_restricted",
                    "order": info["order"],
                    "reason": (
                        f"{info['reason']} Provided formulation={inp.formulation!r} "
                        f"(only {allowed_form} is permitted)."
                    ),
                }
            return {
                "status": "BANNED",
                "allowed": False,
                "crop": norm_crop,
                "input_chemical": inp.chemical_name,
                "resolved_active": info["canonical_name"],
                "mapped_from_brand": mapped_from_brand,
                "scope": "discontinued_formulation",
                "order": info["order"],
                "reason": info["reason"],
            }

    # 4. Crop-specific bans (e.g., Mancozeb / Malathion / Quinalphos on Jowar/Sorghum)
    crop_bans = rules.get("crop_specific_bans", {}).get(norm_crop, {})
    for key, info in crop_bans.items():
        aliases = {a.lower() for a in info.get("aliases", [key])} | {key.lower()}
        if norm_chem in aliases or inp.chemical_name.strip().lower() in aliases:
            return {
                "status": "BANNED_ON_CROP",
                "allowed": False,
                "crop": norm_crop,
                "input_chemical": inp.chemical_name,
                "resolved_active": info["canonical_name"],
                "mapped_from_brand": mapped_from_brand,
                "scope": f"crop:{norm_crop}",
                "order": info["order"],
                "reason": info["reason"],
            }

    # 5. Not on statutory blocklist — still requires PoP / CIBRC positive label-claim verification
    return {
        "status": "NOT_IN_BLOCKLIST",
        "allowed": True,
        "crop": norm_crop,
        "input_chemical": inp.chemical_name,
        "resolved_active": norm_chem,
        "mapped_from_brand": mapped_from_brand,
        "scope": "none",
        "order": "CIBRC_2026_10_31",
        "reason": (
            "Not on CIBRC Oct 31, 2026 statutory blocklist for this crop. Under the Insecticides "
            "Act, 1968, verify crop-pest label claim in the cited PoP table and product container."
        ),
    }
