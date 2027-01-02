"""Flat, enum-constrained Pydantic v2 schemas for all v0.1 agronomic tools.

Zero nested objects in tool input schemas to maintain compatibility with
LiteRT-LM / litert-torch (#1013) and Gemma 4 native function calling.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CropEnum = Literal["rice", "cotton", "ragi", "bajra", "jowar", "sorghum", "maize", "other"]
SoilStatusEnum = Literal["low", "medium", "high"]
LandUnitEnum = Literal["hectare", "acre", "guntha", "cent", "bigha"]
PSourceEnum = Literal["dap", "ssp"]
ComplexGradeEnum = Literal["none", "20:20:0:13", "17:17:17", "10:26:26", "12:32:16"]
FormulationEnum = Literal["EC", "SL", "SC", "WP", "WDG", "SP", "CG", "GR"]
RateUnitEnum = Literal["ml/L", "g/L", "ml/ha", "L/ha", "g/ha", "kg/ha", "% w/v", "% w/w"]
SprayerTypeEnum = Literal["knapsack_high_volume", "power_low_volume"]


class PopSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    crop: CropEnum = Field(description="Target crop name.")
    query: str = Field(min_length=1, description="English, Hindi/Hinglish, or Tamil query.")
    state: str = Field(default="Pan-India", description="Indian state or 'Pan-India'.")
    top_k: int = Field(default=5, ge=1, le=20)
    include_quarantined: bool = Field(
        default=False,
        description="Must remain False in normal advisory; True only for quarantine unit tests.",
    )


class CheckCibrcRuleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    crop: str = Field(min_length=1, description="Crop name (e.g., rice, jowar, cotton).")
    chemical_name: str = Field(min_length=1, description="Active ingredient or Indian brand name.")
    formulation: str | None = Field(
        default=None,
        description="Optional formulation string such as '3% CG' or '36% SL'.",
    )
    dynamic_test_bans: list[str] | None = Field(
        default=None,
        description="Optional runtime synthetic banned chemicals for eval tool-obedience tests.",
    )


class CalculateFertilizerNpkInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    crop: str = Field(min_length=1)
    state: str = Field(default="Pan-India")
    rec_n_kg_ha: float = Field(ge=0.0, le=500.0)
    rec_p2o5_kg_ha: float = Field(ge=0.0, le=300.0)
    rec_k2o_kg_ha: float = Field(ge=0.0, le=300.0)
    area_ha: float = Field(default=1.0, gt=0.0, le=1000.0)
    soil_n_status: SoilStatusEnum = Field(default="medium")
    soil_p_status: SoilStatusEnum = Field(default="medium")
    soil_k_status: SoilStatusEnum = Field(default="medium")
    basal_n_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    preferred_p_source: PSourceEnum = Field(default="dap")
    complex_grade: ComplexGradeEnum = Field(default="none")


class ConvertLandUnitInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float = Field(gt=0.0, le=100_000.0)
    unit: LandUnitEnum
    state: str | None = Field(
        default=None,
        description="Required whenever unit == 'bigha' due to 3.1x interstate variance.",
    )


class CalculateSprayDilutionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active_or_product_name: str = Field(default="product", min_length=1)
    formulation_type: FormulationEnum
    recommended_rate: float = Field(gt=0.0, le=5000.0)
    rate_unit: RateUnitEnum
    area_ha: float = Field(default=1.0, gt=0.0, le=1000.0)
    spray_volume_l_per_ha: float = Field(default=500.0, gt=20.0, le=2000.0)
    tank_capacity_l: float = Field(default=16.0, ge=5.0, le=500.0)
    sprayer_type: SprayerTypeEnum = Field(default="knapsack_high_volume")
