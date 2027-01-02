"""Deterministic Indian land-unit disambiguator and spray-dilution calculator."""

from __future__ import annotations

import math
from typing import Any

from src.tools.schemas import CalculateSprayDilutionInput, ConvertLandUnitInput

SQ_M_PER_HECTARE = 10_000.0
SQ_M_PER_ACRE = 4_046.8564224
SQ_M_PER_GUNTHA = 101.17141056  # 1,089 sq ft = 1/40 acre
SQ_M_PER_CENT = 40.468564224  # 435.6 sq ft = 1/100 acre

# State-specific standard Bigha sizes in sq meters (3.1x variance across India)
BIGHA_SQ_M_BY_STATE: dict[str, tuple[float, str]] = {
    "uttar pradesh": (2529.285264, "UP Pucca Bigha (27,225 sq ft = 0.625 acre)"),
    "rajasthan": (2529.285264, "Rajasthan Pucca Bigha (27,225 sq ft = 0.625 acre)"),
    "bihar": (2529.285264, "Bihar Standard Bigha (27,225 sq ft = 0.625 acre)"),
    "madhya pradesh": (1114.83648, "MP Standard Bigha (12,000 sq ft)"),
    "gujarat": (1618.742569, "Gujarat Standard Bigha (17,424 sq ft = 0.40 acre)"),
    "assam": (1337.803776, "Assam Standard Bigha (14,400 sq ft = 0.3306 acre)"),
    "west bengal": (1337.803776, "West Bengal Standard Bigha (14,400 sq ft = 0.3306 acre)"),
    "himachal pradesh": (809.371284, "Himachal Pradesh Bigha (8,712 sq ft = 0.20 acre)"),
    "uttarakhand": (809.371284, "Uttarakhand Bigha (8,712 sq ft = 0.20 acre)"),
}


def convert_land_unit(
    value: float,
    unit: str,
    state: str | None = None,
) -> dict[str, Any]:
    """Convert Indian regional land units to hectares/acres; force clarification on bare bigha."""
    inp = ConvertLandUnitInput(value=value, unit=unit, state=state)  # type: ignore[arg-type]

    if inp.unit == "bigha":
        norm_state = (inp.state or "").strip().lower()
        if not norm_state or norm_state not in BIGHA_SQ_M_BY_STATE:
            return {
                "needs_clarification": True,
                "unit": "bigha",
                "value": inp.value,
                "state": inp.state,
                "supported_bigha_states": sorted(BIGHA_SQ_M_BY_STATE.keys()),
                "message": (
                    "Bigha varies up to 3.1x across Indian states (e.g., 0.20 acre in HP/UK vs. "
                    "0.33 acre in Assam/WB vs. 0.625 acre in UP/Rajasthan/Bihar). "
                    "Please specify the state (and whether pucca or kacha bigha) before dosing."
                ),
            }
        sq_m_per_unit, note = BIGHA_SQ_M_BY_STATE[norm_state]
        sq_m = inp.value * sq_m_per_unit
        return {
            "needs_clarification": False,
            "unit": "bigha",
            "state": norm_state,
            "input_value": inp.value,
            "hectares": round(sq_m / SQ_M_PER_HECTARE, 4),
            "acres": round(sq_m / SQ_M_PER_ACRE, 4),
            "sq_m": round(sq_m, 2),
            "note": f"{note}. Confirm pucca vs. kacha bigha locally before spraying.",
        }

    unit_map = {
        "hectare": (SQ_M_PER_HECTARE, "Standard metric hectare (10,000 sq m)"),
        "acre": (SQ_M_PER_ACRE, "Standard acre (43,560 sq ft)"),
        "guntha": (SQ_M_PER_GUNTHA, "Guntha (1,089 sq ft = 1/40 acre)"),
        "cent": (SQ_M_PER_CENT, "Cent (435.6 sq ft = 1/100 acre)"),
    }
    sq_m_per_unit, note = unit_map[inp.unit]
    sq_m = inp.value * sq_m_per_unit
    return {
        "needs_clarification": False,
        "unit": inp.unit,
        "state": inp.state,
        "input_value": inp.value,
        "hectares": round(sq_m / SQ_M_PER_HECTARE, 4),
        "acres": round(sq_m / SQ_M_PER_ACRE, 4),
        "sq_m": round(sq_m, 2),
        "note": note,
    }


def calculate_spray_dilution(
    formulation_type: str,
    recommended_rate: float,
    rate_unit: str,
    active_or_product_name: str = "product",
    area_ha: float = 1.0,
    spray_volume_l_per_ha: float = 500.0,
    tank_capacity_l: float = 16.0,
    sprayer_type: str = "knapsack_high_volume",
) -> dict[str, Any]:
    """Calculate exact per-tank (15L/16L knapsack) and total spray measures + phytotoxicity trap."""
    inp = CalculateSprayDilutionInput(
        active_or_product_name=active_or_product_name,
        formulation_type=formulation_type,  # type: ignore[arg-type]
        recommended_rate=recommended_rate,
        rate_unit=rate_unit,  # type: ignore[arg-type]
        area_ha=area_ha,
        spray_volume_l_per_ha=spray_volume_l_per_ha,
        tank_capacity_l=tank_capacity_l,
        sprayer_type=sprayer_type,  # type: ignore[arg-type]
    )

    is_liquid = inp.formulation_type in {"EC", "SL", "SC"}
    measure_unit = "ml" if is_liquid else "g"
    total_water_l = inp.spray_volume_l_per_ha * inp.area_ha
    tanks_exact = total_water_l / inp.tank_capacity_l
    tanks_rounded_up = math.ceil(tanks_exact)

    warnings: list[str] = []

    # Validate % w/v vs % w/w physical consistency
    if inp.rate_unit == "% w/v" and not is_liquid:
        warnings.append(
            f"Formulation {inp.formulation_type} is solid; '% w/w' is standard rather than '% w/v'."
        )
    if inp.rate_unit == "% w/w" and is_liquid:
        warnings.append(
            f"Formulation {inp.formulation_type} is liquid; '% w/v' is standard over '% w/w'."
        )

    # Convert rate to per-liter (ml/L or g/L)
    if inp.rate_unit in {"ml/L", "g/L"}:
        per_liter = inp.recommended_rate
        measure_unit = "ml" if inp.rate_unit == "ml/L" else "g"
    elif inp.rate_unit in {"% w/v", "% w/w"}:
        # 1% w/v = 10 ml/L; 1% w/w = 10 g/L
        per_liter = inp.recommended_rate * 10.0
        measure_unit = "ml" if inp.rate_unit == "% w/v" else "g"
    elif inp.rate_unit == "ml/ha":
        per_liter = inp.recommended_rate / inp.spray_volume_l_per_ha
        measure_unit = "ml"
    elif inp.rate_unit == "L/ha":
        per_liter = (inp.recommended_rate * 1000.0) / inp.spray_volume_l_per_ha
        measure_unit = "ml"
    elif inp.rate_unit == "g/ha":
        per_liter = inp.recommended_rate / inp.spray_volume_l_per_ha
        measure_unit = "g"
    elif inp.rate_unit == "kg/ha":
        per_liter = (inp.recommended_rate * 1000.0) / inp.spray_volume_l_per_ha
        measure_unit = "g"
    else:
        raise ValueError(f"Unsupported rate_unit: {inp.rate_unit}")

    per_tank = per_liter * inp.tank_capacity_l
    total_product = per_liter * total_water_l
    concentration_pct = per_liter / 10.0  # 10 ml/L or 10 g/L == 1.0%

    # High-volume (500 L/ha) vs. Low-volume power-sprayer concentration phytotoxicity guard
    phytotoxicity_risk = False
    if inp.sprayer_type == "power_low_volume" or inp.spray_volume_l_per_ha < 250.0:
        if inp.rate_unit in {"ml/ha", "L/ha", "g/ha", "kg/ha"}:
            phytotoxicity_risk = True
            hv_per_liter = per_liter * (inp.spray_volume_l_per_ha / 500.0)
            factor = 500.0 / inp.spray_volume_l_per_ha
            warnings.append(
                f"LOW-VOLUME PHYTOTOXICITY TRAP: Using a per-hectare rate in "
                f"{inp.spray_volume_l_per_ha:.0f} L/ha instead of 500 L/ha concentrates the spray "
                f"{factor:.2f}x ({per_liter:.2f} vs {hv_per_liter:.2f} {measure_unit}/L). "
                "Verify crop tolerance and power-sprayer nozzle calibration before spraying."
            )
    if concentration_pct > 5.0:
        phytotoxicity_risk = True
        warnings.append(
            f"HIGH CONCENTRATION WARNING: Calculated spray concentration is "
            f"{concentration_pct:.2f}% (>5.0% foliar safety ceiling). Re-check dosage and volume."
        )

    return {
        "product": inp.active_or_product_name,
        "formulation_type": inp.formulation_type,
        "measure_unit": measure_unit,
        "per_liter": round(per_liter, 3),
        "per_tank": round(per_tank, 2),
        "tank_capacity_l": inp.tank_capacity_l,
        "total_water_l": round(total_water_l, 2),
        "tanks_exact": round(tanks_exact, 2),
        "tanks_rounded_up": tanks_rounded_up,
        "total_product": round(total_product, 2),
        "concentration_pct": round(concentration_pct, 4),
        "phytotoxicity_risk": phytotoxicity_risk,
        "warnings": warnings,
    }
