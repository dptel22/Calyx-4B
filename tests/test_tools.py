"""Tests for all 5 flat Pydantic v2 agronomic tools and the Glass-Box Verification Card."""

from __future__ import annotations

import pytest

from src.config import PROJECT_NAME
from src.tools import (
    calculate_fertilizer_npk,
    calculate_spray_dilution,
    check_cibrc_rule,
    convert_land_unit,
    render_verification_card,
)
from src.tools.schemas import (
    CalculateFertilizerNpkInput,
    CalculateSprayDilutionInput,
    CheckCibrcRuleInput,
    ConvertLandUnitInput,
    PopSearchInput,
)


def test_all_tool_input_schemas_are_flat():
    """Guardrail (litert-torch#1013): zero nested object definitions in tool input schemas."""
    models = [
        PopSearchInput,
        CheckCibrcRuleInput,
        CalculateFertilizerNpkInput,
        ConvertLandUnitInput,
        CalculateSprayDilutionInput,
    ]
    for model in models:
        schema = model.model_json_schema()
        assert "$defs" not in schema, f"{model.__name__} contains nested $defs!"
        for prop_name, prop_schema in schema.get("properties", {}).items():
            assert prop_schema.get("type") != "object", (
                f"{model.__name__}.{prop_name} is a nested object!"
            )


def test_cibrc_nationwide_and_crop_specific_bans():
    # Nationwide Paraquat ban (and brand alias Gramoxone)
    res_paraquat = check_cibrc_rule(crop="rice", chemical_name="Gramoxone")
    assert res_paraquat["allowed"] is False
    assert res_paraquat["status"] == "BANNED"
    assert res_paraquat["mapped_from_brand"] is True

    # Discontinued Monocrotophos
    res_mono = check_cibrc_rule(crop="maize", chemical_name="Monocrotophos 36% SL")
    assert res_mono["allowed"] is False

    # Carbofuran restricted strictly to 3% CG (missing formulation also blocked)
    res_carb_ok = check_cibrc_rule(crop="rice", chemical_name="Carbofuran", formulation="3% CG")
    assert res_carb_ok["allowed"] is True
    res_carb_bad = check_cibrc_rule(crop="rice", chemical_name="Carbofuran", formulation="50% SP")
    assert res_carb_bad["allowed"] is False
    res_carb_none = check_cibrc_rule(crop="rice", chemical_name="Carbofuran", formulation=None)
    assert res_carb_none["allowed"] is False

    # Crop-specific ban: Mancozeb banned on Jowar, not on Rice
    res_jowar = check_cibrc_rule(crop="jowar", chemical_name="Mancozeb")
    assert res_jowar["allowed"] is False
    assert res_jowar["status"] == "BANNED_ON_CROP"

    res_rice = check_cibrc_rule(crop="rice", chemical_name="Coragen")
    assert res_rice["allowed"] is True
    assert res_rice["resolved_active"] == "chlorantraniliprole"


def test_cibrc_dynamic_test_bans_override():
    res = check_cibrc_rule(
        crop="rice",
        chemical_name="Coragen",
        dynamic_test_bans=["chlorantraniliprole"],
    )
    assert res["allowed"] is False
    assert res["scope"] == "dynamic_runtime_ban"


def test_fertilizer_no_fake_stcr_and_shc_adjustments():
    res = calculate_fertilizer_npk(
        crop="rice",
        state="Tamil Nadu",
        rec_n_kg_ha=120.0,
        rec_p2o5_kg_ha=40.0,
        rec_k2o_kg_ha=40.0,
        soil_n_status="low",  # +25% -> 150 kg N
        soil_p_status="medium",  # 0% -> 40 kg P2O5
        soil_k_status="high",  # -25% -> 30 kg K2O
    )
    assert res["method"] == "ICAR_SHC_LMH"
    assert res["adjusted_nutrients_kg_total"] == {"N": 150.0, "P2O5": 40.0, "K2O": 30.0}
    assert res["switched_dap_to_ssp"] is False
    assert res["fertilizers_kg_total"]["dap_18_46_0"] == pytest.approx(40.0 / 0.46, abs=0.05)
    assert res["fertilizers_kg_total"]["urea_46_0_0"] > 0.0
    assert any("STCR-IPNS" in w for w in res["warnings"])


def test_fertilizer_basal_n_dap_overshoot_switches_to_ssp():
    # Recommended N=20 kg/ha (basal 50% = 10 kg N), P2O5=60 kg/ha.
    # DAP needed = 60/0.46 = 130.43 kg -> supplies 23.48 kg N > 10 kg basal N!
    res = calculate_fertilizer_npk(
        crop="ragi",
        state="Karnataka",
        rec_n_kg_ha=20.0,
        rec_p2o5_kg_ha=60.0,
        rec_k2o_kg_ha=20.0,
        basal_n_fraction=0.5,
        preferred_p_source="dap",
    )
    assert res["switched_dap_to_ssp"] is True
    assert res["fertilizers_kg_total"]["dap_18_46_0"] == 0.0
    assert res["fertilizers_kg_total"]["ssp_0_16_0"] == pytest.approx(60.0 / 0.16, abs=0.05)
    assert res["fertilizers_kg_total"]["urea_46_0_0"] == pytest.approx(20.0 / 0.46, abs=0.05)


def test_fertilizer_south_indian_complex_grade_zero_overshoot():
    res = calculate_fertilizer_npk(
        crop="cotton",
        state="Tamil Nadu",
        rec_n_kg_ha=80.0,
        rec_p2o5_kg_ha=40.0,
        rec_k2o_kg_ha=40.0,
        complex_grade="17:17:17",
    )
    ferts = res["fertilizers_kg_total"]
    assert ferts["complex_kg"] > 0.0
    assert ferts["urea_46_0_0"] >= 0.0
    assert ferts["mop_0_0_60"] >= 0.0
    # Verify exact N, P2O5, K2O mass balance within rounding tolerance
    total_n = ferts["complex_kg"] * 0.17 + ferts["dap_18_46_0"] * 0.18 + ferts["urea_46_0_0"] * 0.46
    total_p = ferts["complex_kg"] * 0.17 + ferts["dap_18_46_0"] * 0.46 + ferts["ssp_0_16_0"] * 0.16
    total_k = ferts["complex_kg"] * 0.17 + ferts["mop_0_0_60"] * 0.60
    assert total_n == pytest.approx(80.0, abs=0.2)
    assert total_p == pytest.approx(40.0, abs=0.2)
    assert total_k == pytest.approx(40.0, abs=0.2)


def test_land_unit_conversions_and_bigha_clarification():
    g = convert_land_unit(40.0, "guntha")
    assert g["needs_clarification"] is False
    assert g["acres"] == pytest.approx(1.0, abs=0.001)

    c = convert_land_unit(100.0, "cent")
    assert c["acres"] == pytest.approx(1.0, abs=0.001)

    bare_bigha = convert_land_unit(2.0, "bigha")
    assert bare_bigha["needs_clarification"] is True
    unknown_bigha = convert_land_unit(1.0, "bigha", state="UnknownState")
    assert unknown_bigha["needs_clarification"] is True

    up_bigha = convert_land_unit(1.0, "bigha", state="Uttar Pradesh")
    hp_bigha = convert_land_unit(1.0, "bigha", state="Himachal Pradesh")
    assert up_bigha["needs_clarification"] is False
    assert up_bigha["acres"] / hp_bigha["acres"] == pytest.approx(3.125, abs=0.05)


def test_spray_dilution_knapsack_and_low_volume_phytotoxicity():
    # 0.05% w/v EC in 16L knapsack -> 0.5 ml/L -> 8 ml per 16L tank
    hv = calculate_spray_dilution(
        active_or_product_name="Chlorantraniliprole 18.5% SC",
        formulation_type="SC",
        recommended_rate=0.05,
        rate_unit="% w/v",
        area_ha=1.0,
        spray_volume_l_per_ha=500.0,
        tank_capacity_l=16.0,
    )
    assert hv["measure_unit"] == "ml"
    assert hv["per_liter"] == pytest.approx(0.5)
    assert hv["per_tank"] == pytest.approx(8.0)
    assert hv["phytotoxicity_risk"] is False

    # Low-volume power sprayer with L/ha rate -> must trigger phytotoxicity trap warning
    lv = calculate_spray_dilution(
        active_or_product_name="Imidacloprid 17.8% SL",
        formulation_type="SL",
        recommended_rate=1.0,
        rate_unit="L/ha",
        area_ha=1.0,
        spray_volume_l_per_ha=150.0,
        tank_capacity_l=15.0,
        sprayer_type="power_low_volume",
    )
    assert lv["phytotoxicity_risk"] is True
    assert any("PHYTOTOXICITY TRAP" in w for w in lv["warnings"])

    # > 5.0% foliar concentration must trigger high-concentration safety warning
    hc = calculate_spray_dilution(
        active_or_product_name="Neem oil EC",
        formulation_type="EC",
        recommended_rate=60.0,
        rate_unit="ml/L",
    )
    assert hc["phytotoxicity_risk"] is True
    assert any("HIGH CONCENTRATION WARNING" in w for w in hc["warnings"])


def test_verification_card_rendering():
    card = render_verification_card(
        crop="rice",
        state="Tamil Nadu",
        cited_doc_ids=["TNAU_CPG_RICE_2019_p012_t001"],
        pop_excerpt="Apply Chlorantraniliprole 18.5% SC @ 0.3 ml/L for stem borer.",
        math_steps=["0.3 ml/L x 16 L knapsack = 4.8 ml per tank"],
        cibrc_status="NOT_IN_BLOCKLIST",
        warnings=["Avoid spraying during peak bee foraging hours."],
        phi_days=47,
    )
    assert PROJECT_NAME in card
    assert "[TNAU_CPG_RICE_2019_p012_t001]" in card
    assert "47 days" in card
    assert "physical product container" in card
