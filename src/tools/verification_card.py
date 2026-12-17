"""Deterministic Glass-Box Verification Card renderer for transparent field advisories."""

from __future__ import annotations

from typing import Any

from src.config import PROJECT_NAME


def render_verification_card(
    *,
    crop: str,
    state: str,
    cited_doc_ids: list[str],
    pop_excerpt: str,
    math_steps: list[str],
    cibrc_status: str,
    warnings: list[str] | None = None,
    phi_days: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> str:
    """Render a deterministic Glass-Box Verification Card with citations and safety prompt."""
    citations = ", ".join(f"[{d}]" for d in cited_doc_ids) if cited_doc_ids else "[NO_CITATION]"
    lines = [
        f"=== {PROJECT_NAME} Glass-Box Verification Card ===",
        f"Crop: {crop} | State: {state}",
        f"Citations: {citations}",
        f"CIBRC Regulatory Status: {cibrc_status}",
    ]
    if phi_days is not None:
        lines.append(f"Pre-Harvest Interval (PHI): {phi_days} days")

    lines.append("")
    lines.append("PoP Grounding Excerpt:")
    lines.append(f"  {pop_excerpt.strip() or '(No PoP excerpt retrieved — abstain on dosage)'}")

    lines.append("")
    lines.append("Step-by-Step Math Breakdown:")
    if math_steps:
        for idx, step in enumerate(math_steps, start=1):
            lines.append(f"  {idx}. {step}")
    else:
        lines.append("  (No numerical calculation performed)")

    if warnings:
        lines.append("")
        lines.append("Safety & Agronomic Warnings:")
        for w in warnings:
            lines.append(f"  - {w}")

    if extra_metadata:
        lines.append("")
        lines.append("Verification Metadata:")
        for k, v in sorted(extra_metadata.items()):
            lines.append(f"  - {k}: {v}")

    lines.append("")
    lines.append(
        "MANDATORY FIELD CHECK: Verify the active ingredient, formulation strength, "
        "crop label claim, and Pre-Harvest Interval (PHI) printed on the physical "
        "product container before mixing or applying."
    )
    return "\n".join(lines)
