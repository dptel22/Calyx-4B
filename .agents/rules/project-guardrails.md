---
trigger: always_on
description: Core engineering guardrails for Option C corpus copyright safety, flat Pydantic tools, no fake STCR math, and Gemma 4 BF16 compute routing.
---

# Project Engineering Guardrails

- **Zero raw PoP redistribution:** Keep all downloaded PDFs, parsed raw tables, and SQLite indexes strictly inside gitignored `data_local/`.
- **Quarantine discipline:** `02_%20Maize.pdf` (remote percent-encoded space → local `02_Maize.pdf`) contains banned Monocrotophos 36 WSC and must stay quarantined (`include_quarantined=False` by default).
- **No fake STCR-IPNS constants:** Use exact ICAR SHC Low/Medium/High (`+25% / 0% / -25%`) + Basal-N DAP→SSP overshoot switch + straight/South Indian complex grades unless real STCR regression equations are parsed directly from `01_Rice.pdf` or `06_Cotton.pdf`.
- **Bbox-cropped QA Gate 1:** Normalize Docling (`BOTTOMLEFT`/`TOPLEFT`) coordinates into `pdfplumber` top-left coordinates before checking numeric conservation inside each table's bounding box.
- **Flat, enum-constrained Pydantic v2 tools:** Zero nested objects in tool argument schemas (`litert-torch#1013` compatibility).
- **Working name isolation:** Keep `PROJECT_NAME` centralized in `src/config.py`.
- **Gemma 4 E4B hardware rule:** Never run Gemma 4 E4B on Kaggle T4 FP16 (NaNs); use Colab Pro L4/A100 BF16 only.
