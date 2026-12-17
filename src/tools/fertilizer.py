"""Deterministic fertilizer NPK solver (ICAR SHC L/M/H + DAP->SSP overshoot + complex grades).

STRICT INVARIANT: Never fabricate or alias TNAU STCR-IPNS regression constants.
`method` is always `ICAR_SHC_LMH` unless verified parsed STCR equations are supplied.
"""

from __future__ import annotations

from typing import Any

from src.tools.schemas import CalculateFertilizerNpkInput

SHC_MULTIPLIER = {"low": 1.25, "medium": 1.00, "high": 0.75}

# Nutrient fractions (N, P2O5, K2O, S)
COMPLEX_GRADES: dict[str, tuple[float, float, float, float]] = {
    "20:20:0:13": (0.20, 0.20, 0.00, 0.13),
    "17:17:17": (0.17, 0.17, 0.17, 0.00),
    "10:26:26": (0.10, 0.26, 0.26, 0.00),
    "12:32:16": (0.12, 0.32, 0.16, 0.00),
}

UREA_N = 0.46
DAP_N = 0.18
DAP_P = 0.46
SSP_P = 0.16
MOP_K = 0.60


def calculate_fertilizer_npk(
    crop: str,
    state: str = "Pan-India",
    rec_n_kg_ha: float = 0.0,
    rec_p2o5_kg_ha: float = 0.0,
    rec_k2o_kg_ha: float = 0.0,
    area_ha: float = 1.0,
    soil_n_status: str = "medium",
    soil_p_status: str = "medium",
    soil_k_status: str = "medium",
    basal_n_fraction: float = 0.5,
    preferred_p_source: str = "dap",
    complex_grade: str = "none",
) -> dict[str, Any]:
    """Compute exact fertilizer quantities (kg) with zero negative Urea and DAP->SSP safety."""
    inp = CalculateFertilizerNpkInput(
        crop=crop,
        state=state,
        rec_n_kg_ha=rec_n_kg_ha,
        rec_p2o5_kg_ha=rec_p2o5_kg_ha,
        rec_k2o_kg_ha=rec_k2o_kg_ha,
        area_ha=area_ha,
        soil_n_status=soil_n_status,  # type: ignore[arg-type]
        soil_p_status=soil_p_status,  # type: ignore[arg-type]
        soil_k_status=soil_k_status,  # type: ignore[arg-type]
        basal_n_fraction=basal_n_fraction,
        preferred_p_source=preferred_p_source,  # type: ignore[arg-type]
        complex_grade=complex_grade,  # type: ignore[arg-type]
    )

    adj_n_ha = inp.rec_n_kg_ha * SHC_MULTIPLIER[inp.soil_n_status]
    adj_p_ha = inp.rec_p2o5_kg_ha * SHC_MULTIPLIER[inp.soil_p_status]
    adj_k_ha = inp.rec_k2o_kg_ha * SHC_MULTIPLIER[inp.soil_k_status]

    target_n = adj_n_ha * inp.area_ha
    target_p = adj_p_ha * inp.area_ha
    target_k = adj_k_ha * inp.area_ha
    basal_n_budget = target_n * inp.basal_n_fraction

    warnings: list[str] = []
    if inp.state.strip().lower() == "tamil nadu":
        warnings.append(
            "Using ICAR SHC Low/Medium/High adjustment (+25%/0%/-25%). "
            "TNAU STCR-IPNS target-yield equations are not activated without parsed crop equations."
        )

    complex_kg = 0.0
    rem_n = target_n
    rem_p = target_p
    rem_k = target_k

    # 1. Optional South Indian complex grade (bounded so NO nutrient ever overshoots)
    if inp.complex_grade != "none":
        cn, cp, ck, _cs = COMPLEX_GRADES[inp.complex_grade]
        limits: list[float] = []
        if cn > 0:
            limits.append(basal_n_budget / cn)
        if cp > 0:
            limits.append(rem_p / cp)
        if ck > 0:
            limits.append(rem_k / ck)
        complex_kg = max(0.0, min(limits)) if limits else 0.0
        rem_n = max(0.0, rem_n - complex_kg * cn)
        rem_p = max(0.0, rem_p - complex_kg * cp)
        rem_k = max(0.0, rem_k - complex_kg * ck)
        basal_n_budget = max(0.0, basal_n_budget - complex_kg * cn)

    # 2. Phosphorus source with automatic Basal-N DAP Overshoot -> SSP switch
    dap_kg = 0.0
    ssp_kg = 0.0
    switched_dap_to_ssp = False

    if rem_p > 1e-6:
        if inp.preferred_p_source == "dap":
            candidate_dap = rem_p / DAP_P
            n_from_dap = candidate_dap * DAP_N
            if n_from_dap > basal_n_budget + 1e-6 or n_from_dap > rem_n + 1e-6:
                switched_dap_to_ssp = True
                ssp_kg = rem_p / SSP_P
                warnings.append(
                    f"Basal-N DAP overshoot prevented: DAP for P2O5 ({candidate_dap:.2f} kg) "
                    f"would supply {n_from_dap:.2f} kg N, exceeding basal N budget "
                    f"({basal_n_budget:.2f} kg). Automatically switched P-source to SSP (0-16-0)."
                )
            else:
                dap_kg = candidate_dap
                rem_n = max(0.0, rem_n - n_from_dap)
        else:
            ssp_kg = rem_p / SSP_P

    # 3. Remaining N via Urea (46% N) and remaining K2O via MOP (60% K2O)
    urea_kg = max(0.0, rem_n / UREA_N)
    mop_kg = max(0.0, rem_k / MOP_K)

    return {
        "method": "ICAR_SHC_LMH",
        "crop": inp.crop.strip().lower(),
        "state": inp.state,
        "area_ha": round(inp.area_ha, 4),
        "adjusted_nutrients_kg_total": {
            "N": round(target_n, 2),
            "P2O5": round(target_p, 2),
            "K2O": round(target_k, 2),
        },
        "fertilizers_kg_total": {
            "urea_46_0_0": round(urea_kg, 2),
            "dap_18_46_0": round(dap_kg, 2),
            "ssp_0_16_0": round(ssp_kg, 2),
            "mop_0_0_60": round(mop_kg, 2),
            "complex_grade": inp.complex_grade,
            "complex_kg": round(complex_kg, 2),
        },
        "switched_dap_to_ssp": switched_dap_to_ssp,
        "warnings": warnings,
    }
