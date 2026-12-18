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

## 4. 5-Check Anti-Padding & Pre-GPU Gate
Before launching **any** GPU evaluation, fine-tuning run, or benchmark PR, every session must satisfy all 5 checks:
1. **Verbatim raw eval inspection:** Print 5 raw queries from the eval dataset verbatim (no summary). Reject parenthetical translations/active-ingredient giveaways, solver hints, or meta-corpus cues (`lint_probes.py` must return `PASS`).
2. **Negative-control failure tests:** Maintain explicit `pytest` cases proving that cheating/gaming outputs (swapped fertilizer values, guessed doses with `?`, domain-noun-only language spoofing, banned-chemical dose leaks, hedged abstentions) score `False`/`0`.
3. **Strict `dev` vs. `holdout` split:** Never report only one combined score. Always report `dev` and `holdout` side-by-side (`generalization_gap_dev_minus_holdout > 0.15` flags overfitting/leakage), keeping `holdout` pages/prompts excluded from SFT/RL data generation.
4. **Fresh-eyes `pr-auditor` before GPU spend:** Run the independent read-only `pr-auditor` subagent on `git diff main...HEAD` and resolve all `BLOCK` findings *before* renting GPU compute.
5. **1-second CPU dry-run + ≤10-minute Colab checkpointing:** Verify tensor/LoRA module counts, prompt-prefix masking, and chat templates locally on CPU/meta-device before allocating a GPU. On Colab runs, ping the kernel and download incremental artifacts every ≤10 minutes so idle-reclaim never loses work.
