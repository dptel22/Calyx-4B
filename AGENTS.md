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

## 4. Pre-GPU & Anti-Stat-Padding Gate (5-Check Bullshit Detector)
Before launching ANY cloud GPU evaluation, synthetic data generation, or fine-tuning job (including `v0.2b` and `v1.0+`), every agent MUST satisfy and present all 5 checks:
1. **Verbatim Raw Prompt Spot-Check:** Show at least 5 raw, unsummarized evaluation/training prompts to the user before running. Zero parenthetical translations or active-ingredient hints (`(...)`), zero telegraphed trap cues (`switch to SSP`, `from your database`, `doc_id`), and zero retriever-cheat overrides (`search_query`).
2. **Negative-Control Failure Tests:** Every automated scorer or reward function MUST have local CPU unit tests proving that cheating/bad outputs score `0` / `False` (e.g., guessed dose + trailing `?`, swapped entity numbers, English reply to an Indic query, banned chemical with any mass/volume/SOV dose leak, hedged abstention with a guessed dose).
3. **Strict Dev vs. Blind Holdout Isolation:** Always maintain and report `dev` vs. `holdout` scores side-by-side with `generalization_gap_dev_minus_holdout` and 95% Wilson CIs. Never tune prompts, `aliases_trilingual.json`, or Stage 1–3 synthetic training seeds on `holdout` pages/items (`(source_id, page_no)` page-disjointness enforced in CI).
4. **Fresh-Eyes Subagent Audit Before GPU Spend:** Run an independent read-only auditor (`pr-auditor` or equivalent fresh subagent with zero authoring history) against the eval/training code and resolve every `BLOCK` finding *before* allocating a Colab GPU.
5. **1-Second Local Dry-Run + Incremental Persistence:** Verify tensor shapes, target LoRA module counts (meta-device dry-run), prompt-prefix label masking, and tool schemas locally on CPU first. On Colab CLI, ping the Jupyter kernel and incrementally download checkpoints/traces every 8–15 minutes, then run `colab stop` immediately on completion.
