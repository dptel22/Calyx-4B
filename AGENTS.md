# Repository Agent Invariants

These rules apply unconditionally to every agent and session working in this repository.

## 1. Strict PR-Only Git Workflow
- **NEVER push directly to `main`.**
- **NEVER run `gh pr merge` or merge a PR autonomously.** The human owner reviews and merges every PR manually in GitHub.
- Always create a feature/fix branch (`feat/*`, `fix/*`, `chore/*`) from `main`, run `.agents/skills/verify-pr/scripts/verify_pr.py`, run the independent `pr-auditor` review, and open a PR with `gh pr create`.

## 2. Copyright & Data Hygiene
- **NEVER commit raw PoP PDFs, verbatim extracted PoP tables, `.sqlite`/`.db` indexes, `.env` files, or anything under `data_local/`** to Git or Hugging Face.
- `TNAU_CPG_MAIZE_QUARANTINED` (`02_%20Maize.pdf` remotely → `02_Maize.pdf` locally) is **quarantined** for banned-pesticide refusal tests ONLY (`include_quarantined=False` by default).

## 3. Technical & Hardware Invariants
- **Working name isolation:** Keep `PROJECT_NAME` isolated in `src/config.py` so rebranding is a 1-line edit.
- **Python 3.12 only:** Pin `>=3.12,<3.13` via `uv` (local default Python 3.14 lacks binary wheels for ML/PDF libs).
- **No fake STCR constants:** Never fabricate or alias TNAU STCR-IPNS regression equations. Only enable `TNAU_STCR_IPNS` for crops whose equations are parsed directly from official TNAU PDFs; otherwise use ICAR SHC Low/Medium/High (`+25% / 0% / -25%`).
- **Flat tool contracts:** All Pydantic v2 tool schemas must be flat and enum-constrained (zero nested objects to avoid `litert-torch#1013`).
- **No Kaggle T4 FP16 for Gemma 4 E4B:** Gemma 4 E4B triggers FP16 overflow/NaNs on T4; run strictly in BF16 on Colab Pro L4 (24 GB) or A100.
