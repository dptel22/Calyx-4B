"""CIB&RC ban checker (official list updated 31.10.2026) with runtime `dynamic_test_bans`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import CIBRC_RULES_PATH
from src.tools.names import (
    chemical_index,
    find_chemicals,
    find_crops,
    has_unknown_indic_part,
    near_matches,
    tokens,
)
from src.tools.schemas import CheckCibrcRuleInput

_GRADE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%?\s*(?:w/w\s*|w/v\s*|m/m\s*)?"
    r"(EC|SL|SC|WP|WDG|WG|SP|CG|GR|G|WSC|FS|WS|DP|SE|SG)\b",
    re.IGNORECASE,
)


def _load_rules(path: Path = CIBRC_RULES_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_chemical_name(raw_name: str, rules: dict[str, Any]) -> tuple[str, bool]:
    """Map a brand, Indic spelling, or labelled product to its active ingredient(s)."""
    found = find_chemicals(raw_name, chemical_index(rules))
    if not found:
        return raw_name.strip().lower(), False
    actives = list(dict.fromkeys(active for active, _ in found))
    return " + ".join(actives), any(tokens(a) != tuple(m.split()) for a, m in found)


def _only_permitted_grade(permitted: str, *texts: str) -> bool:
    """True when a strength is stated and every number in the name or formulation belongs to it."""
    def grades(text: str) -> list[tuple[float, str]]:
        return [(float(v), kind.upper()) for v, kind in _GRADE_RE.findall(text)]

    stated = [g for t in texts for g in grades(t)]
    permitted_values = {value for value, _ in grades(permitted)}
    other_numbers = any(
        float(n) not in permitted_values
        for t in texts
        for n in re.findall(r"\d+(?:\.\d+)?", _GRADE_RE.sub(" ", t))
    )
    return bool(stated) and not other_numbers and all(g in grades(permitted) for g in stated)


def check_cibrc_rule(
    crop: str,
    chemical_name: str,
    formulation: str | None = None,
    dynamic_test_bans: list[str] | None = None,
    *,
    rules_path: Path = CIBRC_RULES_PATH,
) -> dict[str, Any]:
    """Check whether a chemical is banned or restricted on the target crop under CIBRC rules.

    A name that cannot be identified is never reported as allowed when it is in Hindi/Tamil script
    or looks like a misspelt banned chemical. `allowed` only means "not on the ban list".
    """
    inp = CheckCibrcRuleInput(
        crop=crop,
        chemical_name=chemical_name,
        formulation=formulation,
        dynamic_test_bans=dynamic_test_bans,
    )
    rules = _load_rules(rules_path)
    index = chemical_index(rules)
    found = find_chemicals(inp.chemical_name, index)
    actives = list(dict.fromkeys(active for active, _ in found))
    resolved, mapped_from_brand = normalize_chemical_name(inp.chemical_name, rules)
    crops = find_crops(inp.crop, rules.get("crop_aliases"))
    norm_crop = crops[0] if crops else inp.crop.strip().lower()
    form = inp.formulation or ""

    def result(status: str, allowed: bool, active: str, scope: str, order: str, reason: str,
               **extra: Any) -> dict[str, Any]:
        return {
            "status": status,
            "allowed": allowed,
            "crop": norm_crop,
            "input_chemical": inp.chemical_name,
            "resolved_active": active,
            "mapped_from_brand": mapped_from_brand,
            "scope": scope,
            "order": order,
            "reason": reason,
            **extra,
        }

    # 1. Runtime override (test-only bans), matched by active ingredient or exact words
    for ban in inp.dynamic_test_bans or []:
        ban_words = tokens(ban)
        if not ban_words:
            continue
        ban_actives = {active for active, _ in find_chemicals(ban, index)}
        if ban_actives & set(actives) or find_chemicals(inp.chemical_name, {ban_words: ban}):
            return result(
                "BANNED", False, resolved, "dynamic_runtime_ban", "RUNTIME_DYNAMIC_OVERRIDE",
                f"{resolved} is blocked by an active runtime regulatory override "
                "(dynamic_test_bans). Do NOT recommend or calculate dosage.",
            )

    # 2. Bans. Every ingredient is checked, so a banned part blocks the whole product.
    permitted: dict[str, Any] | None = None
    for active in actives:
        info = rules.get("nationwide_bans", {}).get(active)
        if info and not (crops and set(crops) <= set(info.get("except_crops", []))):
            return result(
                "BANNED", False, info["canonical_name"], "nationwide", info["order"],
                info["reason"],
            )
        info = rules.get("restricted_use", {}).get(active)
        if info:
            return result(
                "RESTRICTED_BLOCKED", False, info["canonical_name"], "restricted_use",
                info["order"], info["reason"],
            )
        info = rules.get("discontinued_or_restricted_formulations", {}).get(active)
        if info:
            only = info.get("allowed_formulation_only")
            if not only:
                return result(
                    "BANNED", False, info["canonical_name"], "discontinued_formulation",
                    info["order"], info["reason"],
                )
            if not _only_permitted_grade(only, inp.chemical_name, form):
                return result(
                    "RESTRICTED_BLOCKED", False, info["canonical_name"], "formulation_restricted",
                    info["order"],
                    f"{info['reason']} Provided formulation={inp.formulation!r} "
                    f"(only {only} is permitted).",
                )
            permitted = info
    crop_bans = rules.get("crop_specific_bans", {})
    for c in crops or [norm_crop]:
        for active in actives:
            info = crop_bans.get(c, {}).get(active)
            if info:
                return result(
                    "BANNED_ON_CROP", False, info["canonical_name"], f"crop:{c}", info["order"],
                    info["reason"],
                )

    # 3. Anything we cannot identify safely needs a question, not an "allowed"
    near = [
        a for a in near_matches(inp.chemical_name, index)
        if a in rules.get("nationwide_bans", {})
        or a in rules.get("discontinued_or_restricted_formulations", {})
        or a in rules.get("restricted_use", {})
        or any(a in crop_bans.get(c, {}) for c in crops)
    ]
    if near:
        return result(
            "POSSIBLE_BANNED_MATCH", False, near[0], "unresolved_name", "CIBRC_2026_10_31",
            f"{inp.chemical_name!r} looks like {near[0]}, which is banned or restricted. Ask the "
            "farmer for the exact name on the label. Do NOT give a dose until it is confirmed.",
            needs_clarification=True,
        )
    if has_unknown_indic_part(inp.chemical_name, index):
        return result(
            "NAME_NOT_RECOGNIZED", False, resolved, "unresolved_name", "CIBRC_2026_10_31",
            "Part of this name is not in the local list, so its legal status is unknown. Ask the "
            "farmer for the English name on the label and check again. Do NOT give a dose or call "
            "it banned.",
            needs_clarification=True,
        )
    if not crops and any(
        a in bans for a in actives for bans in crop_bans.values()
    ):
        return result(
            "CROP_NOT_RECOGNIZED", False, resolved, "unresolved_crop", "CIBRC_2026_10_31",
            f"{resolved} is banned on some crops and this crop name was not recognised. Check "
            "again with the exact crop name. Do NOT give a dose yet.",
            needs_clarification=True,
        )
    if permitted:
        return result(
            "RESTRICTED_ALLOWED_FORMULATION", True, permitted["canonical_name"],
            "formulation_restricted", permitted["order"],
            f"Allowed ONLY in {permitted['allowed_formulation_only']} formulation; verify crop "
            "label claim and physical container label.",
        )

    # 4. Not on the ban list. That is not the same as approved for this crop.
    return result(
        "NOT_IN_BLOCKLIST", True, resolved, "none", "CIBRC_2026_10_31",
        "Not on CIBRC Oct 31, 2026 statutory blocklist for this crop. This does NOT mean it is "
        "approved: under the Insecticides Act, 1968, verify the crop-pest label claim in the cited "
        "PoP table and product container.",
    )
