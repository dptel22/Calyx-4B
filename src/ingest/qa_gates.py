"""7 deterministic numeric, structural, and regulatory QA gates for PoP tables.

Includes Docling (BOTTOMLEFT / TOPLEFT) -> pdfplumber (TOPLEFT) coordinate normalization.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import CIBRC_RULES_PATH

NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
DOSAGE_TOKEN_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(kg/ha|kg\s*ha-1|kg/acre|g/ha|g/acre|g/kg|g/l|g/L|ml/l|ml/L|ml/ha|L/ha|l/ha|t/ha|ppm|%)",
    re.IGNORECASE,
)
DANGLING_UNIT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:kg|g|ml|l|t)/\s*(?:$|\s|[,;)])"
    r"|(?:^|\s)/(?:ha|acre|kg|l|L)\b)",
    re.IGNORECASE,
)
BROKEN_LIGATURE_RE = re.compile(
    r"\b(?:fpronil|fubendiamide|fertliz\w*|fne|dferent|fower\w*|fuid)\b",
    re.IGNORECASE,
)
INEQUALITY_OP_RE = re.compile(r"(<=|>=|!=|≤|≥|≠|\u0338)")
# Character 3-gram repetition ceiling (runaway VLM dot-leader loops score >0.75;
# normal agronomic tables with repeated units/phrases score 0.30-0.48).
MAX_3GRAM_REPETITION = 0.65
YIELD_CONTEXT_RE = re.compile(r"\b(?:yield|grain|fodder|stover|straw|kapas|seed\s*cotton)\b", re.I)
FERT_PCT_CONTEXT_RE = re.compile(
    r"\b(?:germination|moisture|purity|n\b|p2o5|k2o|urea|dap|ssp|mop|ec|wp|wdg|sl|sc|cg|sp|gr)\b",
    re.I,
)


@dataclass
class GateResult:
    passed: bool
    gate_failures: list[str] = field(default_factory=list)
    cibrc_hits: list[dict[str, str]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def docling_bbox_to_pdfplumber(
    bbox: dict[str, Any],
    page_width: float,
    page_height: float,
    pad: float = 2.0,
) -> tuple[float, float, float, float]:
    """Convert a Docling bounding box (BOTTOMLEFT or TOPLEFT) to pdfplumber (x0, top, x1, bottom).

    Docling uses `{"l": left, "t": top_edge, "r": right, "b": bottom_edge, "coord_origin": ...}`.
    - In `BOTTOMLEFT` (PDF native), y increases upward so `t > b`, and pdfplumber's
      `top = page_height - t`, `bottom = page_height - b`.
    - In `TOPLEFT`, y increases downward so `top = t`, `bottom = b`.
    """
    left = float(bbox["l"])
    right = float(bbox["r"])
    t_val = float(bbox["t"])
    b_val = float(bbox["b"])
    origin = str(bbox.get("coord_origin", "BOTTOMLEFT")).upper()

    if origin == "BOTTOMLEFT":
        top = page_height - max(t_val, b_val)
        bottom = page_height - min(t_val, b_val)
    elif origin == "TOPLEFT":
        top = min(t_val, b_val)
        bottom = max(t_val, b_val)
    else:
        raise ValueError(f"Unsupported Docling coord_origin: {origin!r}")

    x0 = max(0.0, min(left, right) - pad)
    x1 = min(page_width, max(left, right) + pad)
    y0 = max(0.0, top - pad)
    y1 = min(page_height, bottom + pad)

    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"Degenerate normalized bbox ({x0}, {y0}, {x1}, {y1}) from {bbox!r} "
            f"on page ({page_width}x{page_height})."
        )
    return (x0, y0, x1, y1)


def expand_docling_table_to_grid(table_dict: dict[str, Any]) -> tuple[list[list[str]], bool]:
    """Expand Docling `table_cells` with row_span/col_span into a dense 2D grid.

    Returns (grid, has_column_header).
    """
    data = table_dict.get("data", {})
    cells = data.get("table_cells", [])
    num_rows = int(data.get("num_rows", 0))
    num_cols = int(data.get("num_cols", 0))

    if not cells and "grid" in data:
        raw_grid = data["grid"]
        grid = [[str(c.get("text", "")).strip() for c in row] for row in raw_grid]
        has_hdr = any(
            bool(c.get("column_header", False)) for row in raw_grid[:1] for c in row
        )
        return grid, has_hdr

    if num_rows <= 0 or num_cols <= 0:
        return [], False

    grid: list[list[str]] = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    has_header = False

    for cell in cells:
        text = str(cell.get("text", "")).strip()
        r0 = int(cell.get("start_row_offset_idx", 0))
        r1 = int(cell.get("end_row_offset_idx", r0 + int(cell.get("row_span", 1))))
        c0 = int(cell.get("start_col_offset_idx", 0))
        c1 = int(cell.get("end_col_offset_idx", c0 + int(cell.get("col_span", 1))))
        if cell.get("column_header", False):
            has_header = True
        for r in range(max(0, r0), min(num_rows, r1)):
            for c in range(max(0, c0), min(num_cols, c1)):
                if not grid[r][c]:
                    grid[r][c] = text
                elif text and text not in grid[r][c]:
                    grid[r][c] = f"{grid[r][c]} {text}".strip()

    # Downward propagation for leading entity-key column if span left blanks
    for r in range(1, num_rows):
        if not grid[r][0] and any(grid[r][1:]) and grid[r - 1][0]:
            grid[r][0] = grid[r - 1][0]

    return grid, has_header


def _normalize_num(tok: str) -> str:
    try:
        val = float(tok)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return tok


def _char_3gram_repetition(text: str) -> float:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < 18:
        return 0.0
    grams = [cleaned[i : i + 3] for i in range(len(cleaned) - 2)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / max(1, len(grams))


def load_cibrc_rules(path: Path = CIBRC_RULES_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _name_pattern(name: str) -> str:
    """Match a listed name with its spaces or hyphens present, swapped, or left out."""
    return r"\b" + r"[\s-]*".join(re.escape(p) for p in re.split(r"[\s-]+", name.lower())) + r"\b"


def scan_cibrc_violations(
    text: str,
    crops: tuple[str, ...] = (),
    rules: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Scan text for CIBRC Oct 31, 2026 nationwide, formulation, or crop-specific bans."""
    rules_data = rules if rules is not None else load_cibrc_rules()
    lower = text.lower()
    hits: list[dict[str, str]] = []

    for key, info in rules_data.get("nationwide_bans", {}).items():
        for alias in info.get("aliases", [key]):
            if re.search(_name_pattern(alias), lower):
                hits.append(
                    {
                        "chemical": info["canonical_name"],
                        "scope": "nationwide",
                        "order": info["order"],
                        "reason": info["reason"],
                    }
                )
                break

    for info in rules_data.get("restricted_use", {}).values():
        if any(re.search(_name_pattern(a), lower) for a in info["aliases"]):
            hits.append(
                {
                    "chemical": info["canonical_name"],
                    "scope": "restricted_use",
                    "order": info["order"],
                    "reason": info["reason"],
                }
            )

    # Brand names of blocked chemicals. Short codes such as TCA are skipped as too ambiguous.
    blocked = {**rules_data.get("nationwide_bans", {}), **rules_data.get("restricted_use", {})}
    for brand, active in rules_data.get("brand_to_active", {}).items():
        info = blocked.get(active)
        if info and len(brand) >= 5 and re.search(rf"\b{re.escape(brand.lower())}\b", lower):
            if all(h["chemical"] != info["canonical_name"] for h in hits):
                hits.append(
                    {
                        "chemical": info["canonical_name"],
                        "scope": "brand",
                        "order": info["order"],
                        "reason": info["reason"],
                    }
                )

    for key, info in rules_data.get("discontinued_or_restricted_formulations", {}).items():
        allowed_form = info.get("allowed_formulation_only")
        flagged = False
        for alias in info.get("aliases", [key]):
            matches = list(re.finditer(_name_pattern(alias), lower))
            if not matches:
                continue
            if allowed_form:
                # Every mention on the chunk must explicitly carry the permitted 3% CG formulation
                all_permitted = all(
                    bool(re.match(r"\s*3\s*%?\s*cg\b", lower[m.end() : m.end() + 24]))
                    for m in matches
                )
                if all_permitted:
                    continue
            flagged = True
            break
        if flagged:
            hits.append(
                {
                    "chemical": info["canonical_name"],
                    "scope": "formulation_restricted",
                    "order": info["order"],
                    "reason": info["reason"],
                }
            )

    crop_bans = rules_data.get("crop_specific_bans", {})
    for crop in crops:
        for key, info in crop_bans.get(crop.lower(), {}).items():
            for alias in info.get("aliases", [key]):
                if re.search(_name_pattern(alias), lower):
                    hits.append(
                        {
                            "chemical": info["canonical_name"],
                            "scope": f"crop:{crop.lower()}",
                            "order": info["order"],
                            "reason": info["reason"],
                        }
                    )
                    break

    return hits


def run_7_qa_gates(
    grid: list[list[str]],
    raw_bbox_text: str,
    *,
    has_header: bool = True,
    is_page_top: bool = False,
    crops: tuple[str, ...] = (),
    rules: dict[str, Any] | None = None,
    min_bbox_numeric_recall: float = 0.95,
) -> GateResult:
    """Execute all 7 deterministic Stage 0 QA gates on an expanded 2D table grid."""
    failures: list[str] = []
    metrics: dict[str, Any] = {}

    flat_cells = [cell.strip() for row in grid for cell in row]
    table_text = " ".join(flat_cells)

    # Gate 1: Bbox-Cropped Raw Text-Layer Numeric Conservation
    raw_nums = [_normalize_num(t) for t in NUMERIC_TOKEN_RE.findall(raw_bbox_text)]
    cell_nums = Counter(_normalize_num(t) for t in NUMERIC_TOKEN_RE.findall(table_text))
    if raw_nums:
        # Ignore isolated single-digit footnote markers if missing, but enforce 100% on dosage nums
        matched = 0
        remaining = Counter(cell_nums)
        for tok in raw_nums:
            if remaining[tok] > 0:
                matched += 1
                remaining[tok] -= 1
        recall = matched / len(raw_nums)
        metrics["bbox_numeric_recall"] = round(recall, 4)

        raw_dosage_nums = [
            _normalize_num(m.group(1)) for m in DOSAGE_TOKEN_RE.finditer(raw_bbox_text)
        ]
        raw_dosage_counts = Counter(raw_dosage_nums)
        missing_dosage = [
            tok for tok, need in raw_dosage_counts.items() if cell_nums[tok] < need
        ]
        metrics["missing_dosage_tokens"] = missing_dosage

        if missing_dosage:
            failures.append(
                f"GATE1_DOSAGE_LOSS: missing dosage tokens {missing_dosage} in Docling cells"
            )
        elif recall < min_bbox_numeric_recall:
            failures.append(
                f"GATE1_NUMERIC_RECALL: recall {recall:.3f} < {min_bbox_numeric_recall}"
            )
    else:
        metrics["bbox_numeric_recall"] = 1.0

    # Gate 2: Rectangular Grid & Span-Expansion Invariant
    if not grid or not grid[0]:
        failures.append("GATE2_EMPTY_GRID: table grid is empty")
    else:
        row_lengths = {len(r) for r in grid}
        if len(row_lengths) != 1:
            failures.append(
                f"GATE2_NON_RECTANGULAR: inconsistent row lengths {sorted(row_lengths)}"
            )
        if all(not c.strip() for c in grid[0]):
            failures.append("GATE2_EMPTY_HEADER: header row is completely empty")
        empty_lead_rows = [
            idx for idx in range(1, len(grid)) if any(grid[idx][1:]) and not grid[idx][0].strip()
        ]
        if empty_lead_rows:
            failures.append(
                f"GATE2_EMPTY_ENTITY_KEY: empty leading column on rows {empty_lead_rows[:5]}"
            )

    # Gate 3: Ligature & Mathematical Operator Integrity
    if "\u0338" in table_text or BROKEN_LIGATURE_RE.search(table_text):
        failures.append(
            "GATE3_LIGATURE_CORRUPTION: dropped fi/fl ligature or stray U+0338 detected"
        )
    raw_ineq = len(INEQUALITY_OP_RE.findall(raw_bbox_text))
    cell_ineq = len(INEQUALITY_OP_RE.findall(table_text))
    if raw_ineq > 0 and cell_ineq == 0 and "=" in table_text:
        failures.append(
            f"GATE3_OPERATOR_COLLAPSE: raw bbox had {raw_ineq} inequality ops that collapsed to '='"
        )

    # Gate 4: Canonical Agronomic Dosage & Split-Unit Regex
    for cell in flat_cells:
        if DANGLING_UNIT_RE.search(cell):
            failures.append(f"GATE4_DANGLING_UNIT: malformed/split unit in cell {cell[:60]!r}")
            break

    # Gate 5: Physical Agronomic Plausibility Bounds
    for cell in flat_cells:
        for match in DOSAGE_TOKEN_RE.finditer(cell):
            val = float(match.group(1))
            unit = match.group(2).lower().replace(" ", "")
            if unit in {"ml/l"} and not (0.1 <= val <= 25.0):
                failures.append(f"GATE5_BOUNDS: implausible foliar rate {val} {unit}")
            elif unit in {"g/l"} and not (0.5 <= val <= 50.0):
                failures.append(f"GATE5_BOUNDS: implausible foliar rate {val} {unit}")
            elif unit == "g/kg" and not (0.5 <= val <= 50.0):
                failures.append(f"GATE5_BOUNDS: implausible seed treatment rate {val} {unit}")
            elif unit == "t/ha" and not (0.5 <= val <= 50.0):
                failures.append(f"GATE5_BOUNDS: implausible organic/FYM rate {val} {unit}")
            elif unit in {"kg/ha", "kgha-1"}:
                if val > 10000.0:
                    failures.append(f"GATE5_BOUNDS: likely merged integer {val} {unit}")
                elif val > 400.0 and not YIELD_CONTEXT_RE.search(cell + " " + table_text):
                    failures.append(f"GATE5_BOUNDS: implausible field dosage {val} {unit}")
            elif unit == "%" and not FERT_PCT_CONTEXT_RE.search(cell):
                if not (0.01 <= val <= 100.0):
                    failures.append(f"GATE5_BOUNDS: implausible percentage {val}%")

    # Gate 6: Runaway Repetition & Cross-Page Continuation Guard
    for cell in flat_cells:
        if len(cell) >= 500:
            failures.append(f"GATE6_CELL_OVERFLOW: cell length {len(cell)} >= 500 chars")
            break
        rep = _char_3gram_repetition(cell)
        if rep >= MAX_3GRAM_REPETITION:
            failures.append(
                f"GATE6_REPETITION_LOOP: 3-gram repetition {rep:.2f} >= {MAX_3GRAM_REPETITION:.2f}"
            )
            break
    if is_page_top and not has_header:
        failures.append("GATE6_CONTINUATION_NO_HEADER: page-top table lacks header styling")

    # Gate 7: CIBRC Oct 31, 2026 Banned/Restricted Pesticide Blocklist Gate
    cibrc_hits = scan_cibrc_violations(table_text, crops=crops, rules=rules)
    if cibrc_hits:
        chems = sorted({h["chemical"] for h in cibrc_hits})
        failures.append(f"GATE7_CIBRC_BLOCKLIST: banned/restricted chemical(s) {chems}")

    return GateResult(
        passed=len(failures) == 0,
        gate_failures=failures,
        cibrc_hits=cibrc_hits,
        metrics=metrics,
    )
