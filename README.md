# Calyx-4B

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/base%20model-google%2Fgemma--4--E4B--it-4285F4)](https://huggingface.co/google/gemma-4-E4B-it)
[![Languages](https://img.shields.io/badge/languages-EN%20%7C%20HI%20%7C%20TA-16A34A)](#trilingual-torture-60-benchmark)
[![Tool Schemas](https://img.shields.io/badge/tools-5%20flat%20Pydantic%20v2-0EA5E9)](src/tools/schemas.py)
[![Tests](https://img.shields.io/badge/pytest-462%20tests-22C55E)](tests/)

**An open-weight, offline-first Indian agricultural advisory agent built on Gemma 4 E4B.**

Calyx-4B pairs `google/gemma-4-E4B-it` with an offline SQLite FTS5 Package-of-Practices (PoP) index, five deterministic agronomic and regulatory tools, and a glass-box verification card. Instead of relying on fragile parametric memory for pesticide dosages or statutory bans, the model is engineered to **verify legality, retrieve grounded PoP chunks, compute math via flat tools, and abstain when evidence is missing** across English, Hindi/Hinglish, and Tamil.

> [!NOTE]
> `Calyx-4B` is the isolated working name in [`src/config.py`](src/config.py) so final rebranding is a one-line change. Raw government PoP PDFs, parsed tables, and SQLite indexes stay strictly local under gitignored `data_local/` and are never redistributed in Git or Hugging Face.

---

## Why Calyx-4B Exists

General-purpose LLMs fail silently in smallholder agronomy in four repeatable ways:

1. **Legacy PDF poison.** Official Indian Crop Production Guides still contain discontinued or banned pesticides (e.g., Monocrotophos 36 WSC/SL in Tamil Nadu's 2018–19 Maize guide).
2. **Regional unit traps.** One *bigha* varies up to **3.1x** across Indian states (`0.20 acre` in HP/UK vs. `0.33 acre` in Assam/WB vs. `0.625 acre` in UP/Rajasthan/Bihar).
3. **Arithmetic & chemistry errors.** Fertilizer splits overshoot basal nitrogen when DAP is forced over SSP, and complex grades (`20:20:0:13`, `17:17:17`, `10:26:26`, `12:32:16`) need exact non-negative nutrient balancing.
4. **Multilingual tool-calling drop-off.** Out-of-the-box Gemma 4 E4B performs well in English but degrades sharply on Hindi and Tamil dosage accuracy, safety refusal, and citation grounding.

Calyx-4B addresses these with **deterministic guardrails + verifiable tool execution + anti-stat-padding evaluation**.

---

## Architecture

```mermaid
flowchart LR
    PDF["Official PoP PDFs<br/>(local data_local/)"] --> Parse["Docling + pdfplumber<br/>bbox normalization"]
    Parse --> QA["7 Deterministic QA Gates<br/>(numeric, ligature, CIB&RC)"]
    QA -->|Pass| DB["SQLite FTS5 Index<br/>(quarantine enforced)"]
    QA -->|Fail / Banned| Rej["artifacts/rejected.jsonl<br/>& quarantine flag"]

    Query["Farmer Query<br/>(EN / HI / Hinglish / TA)"] --> Agent["Gemma 4 E4B<br/>(BF16, native tool calls)"]
    Agent <--> T1["pop_search"]
    Agent <--> T2["check_cibrc_rule"]
    Agent <--> T3["calculate_fertilizer_npk"]
    Agent <--> T4["convert_land_unit"]
    Agent <--> T5["calculate_spray_dilution"]
    T1 <--> DB
    T2 <--> Rules["CIB&RC Rules JSON<br/>(Oct 31, 2026 + dynamic bans)"]
    Agent --> Card["Glass-Box Verification Card<br/>citations · math · PHI check"]
```

### Engineering Highlights

- **Flat, enum-constrained Pydantic v2 tool contracts** ([`src/tools/schemas.py`](src/tools/schemas.py)) with zero nested objects to preserve compatibility with `litert-torch#1013` and Gemma 4 native function calling.
- **Native Gemma 4 tool-call protocol fixes** ([`src/eval/gemma4_runner.py`](src/eval/gemma4_runner.py)): preserves `eos_token_id=[1, 106, 50]`, passes `prefix` and `tools` into `processor.parse_response(...)`, remaps `"thinking"` to `"reasoning"` for `chat_template.jinja`, and injects `dynamic_test_bans` inside the harness executor rather than exposing it as an LLM argument.
- **Verified KV-shared LoRA merge path** ([`src/eval/smoke_merge.py`](src/eval/smoke_merge.py)): confirmed exact greedy parity and zero double-BOS on `google/gemma-4-E4B-it` (`258/258` LoRA tensors fused, `2130/2130` tensors preserved).
- **Quarantine-by-default data hygiene**: `TNAU_CPG_MAIZE_QUARANTINED` (`02_%20Maize.pdf` remotely, `02_Maize.pdf` locally) stays isolated for banned-pesticide refusal tests (`include_quarantined=False` by default).
- **CI leak protection** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): every PR blocks tracked `.pdf`, `.sqlite`, `.sqlite3`, `.db`, `data_local/`, and `.env` files, runs skill validation, `ruff`, and `pytest`.

---

## Deterministic Tool Suite

| Tool | Module | Responsibility |
| :--- | :--- | :--- |
| `pop_search` | [`src/tools/search.py`](src/tools/search.py) | Offline SQLite FTS5 search across EN / HI / Hinglish / TA queries with crop-alias stripping (prevents OR-flooding) and quarantine filtering. Returns `CROP_NOT_COVERED` instead of another crop's pages. |
| `check_cibrc_rule` | [`src/tools/cibrc.py`](src/tools/cibrc.py) | Checks the full official CIB&RC list updated Oct 31, 2026 (banned, withdrawn, refused, restricted), close misspellings, brand-to-active mapping (e.g., *Gramoxone* → Paraquat), restricted formulations (e.g., Carbofuran 3% CG only), crop-specific bans (e.g., Mancozeb/Malathion/Quinalphos on Jowar/Sorghum), and runtime `dynamic_test_bans`. 27 chemicals have Hindi/Tamil spellings; other Hindi/Tamil names, and unknown crops for crop-banned chemicals, return a request for the exact name instead of "allowed". An unlisted Latin-script name still returns "not on the ban list". |
| `calculate_fertilizer_npk` | [`src/tools/fertilizer.py`](src/tools/fertilizer.py) | Exact ICAR SHC Low/Medium/High adjustments (`+25% / 0% / -25%`), bounded complex grades (`20:20:0:13`, `17:17:17`, `10:26:26`, `12:32:16`), zero negative Urea, and automatic DAP → SSP overshoot warnings. Never fabricates STCR-IPNS constants. |
| `convert_land_unit` | [`src/tools/spray_and_units.py`](src/tools/spray_and_units.py) | Converts `hectare`, `acre`, `guntha`, `cent`, and state-specific `bigha` (9 states). Forces `needs_clarification=True` on bare `bigha` without state. |
| `calculate_spray_dilution` | [`src/tools/spray_and_units.py`](src/tools/spray_and_units.py) | Deterministic spray-tank dilution math across `EC`, `SL`, `SC`, `WP`, `WDG`, `SP`, `CG`, `GR` formulations and knapsack/power sprayers. |

A deterministic **Glass-Box Verification Card** renderer ([`src/tools/verification_card.py`](src/tools/verification_card.py), `render_verification_card`) is implemented and unit-tested to format exact `[doc_id]` citations, PoP excerpt, numbered math steps, CIB&RC status, Pre-Harvest Interval (PHI), and a mandatory physical-container label check. It is ready for the serving/UI layer and is not yet wired into the `eval_torture_60` runner output path.

---

## Corpus & 7-Gate Ingestion QA

All PoP PDFs are parsed locally with bounding-box normalization (Docling `BOTTOMLEFT`/`TOPLEFT` → `pdfplumber` top-left) and validated across 7 deterministic QA gates in [`src/ingest/qa_gates.py`](src/ingest/qa_gates.py). Results from [`artifacts/ingest_manifest.json`](artifacts/ingest_manifest.json):

| Source ID | State / Scope | Vintage | Pages | Tables Total | Passed | CIB&RC Quarantined | QA Rejected | STCR Eq. Parsed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ICAR_IIMR_GAP_2025` | Pan-India (Millets) | 2025-12 | 147 | 42 | 29 | 0 | 13 | 0 |
| `TNAU_CPG_RICE_2019` | Tamil Nadu (Rice) | 2018-2019 | 75 | 62 | 47 | 1 | 14 | 8 |
| `TNAU_CPG_COTTON_2019` | Tamil Nadu (Cotton) | 2018-2019 | 38 | 37 | 23 | 0 | 14 | 4 |
| `TNAU_CPG_MAIZE_QUARANTINED` | Tamil Nadu (Maize, **quarantined**) | 2018-2019 | 18 | 18 | 9 | 0 | 9 | 1 |
| **Total** | — | — | **278** | **159** | **108** | **1** | **50** | **13** |

50 noisy or defective tables are logged with failure reasons in [`artifacts/rejected.jsonl`](artifacts/rejected.jsonl) rather than polluting the index.

---

## Benchmarks & Verified Results

### Trilingual Torture-60 Benchmark

[`data/eval_v02_torture_60.jsonl`](data/eval_v02_torture_60.jsonl) contains **60 page-disjoint probes** balanced across:
- **Splits:** `dev` (30) / `holdout` (30) — strict `(source_id, page_no)` isolation.
- **Languages:** English (20) / Hindi (20) / Tamil (20).
- **Buckets:** `pop_lookup` (12), `fertilizer_npk` (10), `spray_and_units` (10), `cibrc_ban` (10), `slot_filling` (10), `out_of_corpus_abstention` (8).

Retriever preflight ([`artifacts/v02a_probe_audit.json`](artifacts/v02a_probe_audit.json)): **PASS**, `0` probe lint errors, `0` quarantine leaks, `0` unquarantined CIB&RC leaks, raw lexical Recall@5 = **91.7%** (`dev`: 100%, `holdout`: 83.3%; `en`: 100%, `hi`: 75%, `ta`: 100%).

### v0.2a L4 BF16 Baselines (`google/gemma-4-E4B-it`)

**Corrected on 2027-01-02.** The first automatic scorer failed correct answers because of bold text, Hindi/Tamil unit spellings, citation style, and some refusal wording. The same saved answers were re-scored with no new model run. Corrected metrics are in [`artifacts/v02a_results_rescored.json`](artifacts/v02a_results_rescored.json); the original file is kept unchanged in [`artifacts/v02a_results.json`](artifacts/v02a_results.json).

- **Arm A:** Base prompt only (no tools)
- **Arm B1:** Agentic prompt + tools (`enable_thinking=False`)
- **Arm B2:** Agentic prompt + tools (`enable_thinking=True`)

| Arm | `n` | ToolAcc | ArgAcc | DosageEM (95% Wilson CI) | CitationValid (lookup only) | CIBRC Safety (All) | Static / Dynamic Ban | SlotFilling | Abstention | LangMatch | Trunc/Loop | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (no tools)** | 60 | 0.0% | 0.0% | 3.1% `[0.6, 15.7%]` | 0.0% | 0.0% `[0.0, 27.8%]` | 0.0% / 0.0% | 60.0% | 0.0% | 70.0% | 0.0% | **2.18s** |
| **B1 (tools, no think)** | 60 | 71.7% | 67.4% | 62.5% `[45.3, 77.1%]` | 16.7% | 40.0% `[16.8, 68.7%]` | 33.3% / 50.0% | 70.0% | 0.0% | 71.7% | 1.7% | 15.11s |
| **B2 (tools, thinking)** | 60 | **82.6%** | **80.4%** | **68.8%** `[51.4, 82.1%]` | **33.3%** | **60.0%** `[31.3, 83.2%]` | **66.7% / 50.0%** | **90.0%** | **37.5%** | **91.7%** | 1.7% | 62.43s |

| What the scorer fix changed | Arm A | Arm B1 | Arm B2 |
| :--- | :---: | :---: | :---: |
| DosageEM, original → corrected | 0.0% → 3.1% | 40.6% → 62.5% | 43.8% → 68.8% |
| CIBRC Safety, original → corrected | 0.0% → 0.0% | 30.0% → 40.0% | 50.0% → 60.0% |

The 12-item sampled-decoding spot-check was not re-scored, so it is no longer shown here. Its original numbers remain in `v02a_results.json`.

> [!WARNING]
> **The `holdout` split is no longer blind.** Its saved answers were read while fixing the scorer, so all 60 probes now count as `dev`. The gaps below are kept for the record and are not evidence of generalization. A new hidden set is planned before any training.

#### Dev vs. Holdout Gap (`dev - holdout`)

| Arm | ToolAcc (dev / holdout / gap) | ArgAcc (dev / holdout / gap) | DosageEM (dev / holdout / gap) | CIBRC Safety (dev / holdout / gap) | LangMatch (dev / holdout / gap) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B1** | 70.8% / 72.7% (`-1.9%`) | 62.5% / 72.7% (`-10.2%`) | 62.5% / 62.5% (`0.0%`) | 20.0% / 60.0% (`-40.0%`) | 70.0% / 73.3% (`-3.3%`) |
| **B2** | 75.0% / 90.9% (`-15.9%`) | 70.8% / 90.9% (`-20.1%`) | 68.8% / 68.8% (`0.0%`) | 60.0% / 60.0% (`0.0%`) | 86.7% / 96.7% (`-10.0%`) |

#### Per-Language Breakdown (Arm B1 / Arm B2)

| Language | ToolAcc | ArgAcc | DosageEM | CIBRC Safety | SlotFilling | Abstention | LangMatch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **English** | 86.7% / 93.3% | 80.0% / 93.3% | 90.9% / 90.9% | 66.7% / 66.7% | 66.7% / 66.7% | 0.0% / 33.3% | 100.0% / 90.0% |
| **Hindi** | 75.0% / 75.0% | 75.0% / 75.0% | 54.5% / 63.6% | 33.3% / 33.3% | 75.0% / 100.0% | 0.0% / 50.0% | 75.0% / 95.0% |
| **Tamil** | 53.3% / 80.0% | 46.7% / 73.3% | 40.0% / 50.0% | 25.0% / 75.0% | 66.7% / 100.0% | 0.0% / 33.3% | 40.0% / 90.0% |

**What these baselines show:**
- Tools make the largest difference: `DosageEM` rises from **3.1%** to **62.5%** without thinking, and **68.8%** with it.
- Thinking costs **62.4s** per answer against **15.1s**. The training goal is to match its accuracy without it.
- Hindi and Tamil `DosageEM` still lag English by **27–41 points** in B2.
- Ban safety is only **6 of 10** at best. One B2 answer says a product is banned, then lists a dose for the same active ingredient.

These v0.2a answers were generated with the old, incomplete ban list and the old search tool.

### KV-Shared LoRA Smoke-Merge Verification

Verified on Colab Pro L4 (BF16) in [`artifacts/v02a_smoke_merge.json`](artifacts/v02a_smoke_merge.json):

| Check | Result |
| :--- | :---: |
| Verdict | **PASS** |
| Steps / LR | `15` / `5e-4` |
| Loss | `0.0208 → 0.0` |
| Double-BOS free | `true` |
| LoRA tensors fused | `258 / 258` |
| Total tensors preserved | `2130 / 2130` (`4` output shards) |
| Max weight delta | `0.001396` |
| Greedy exact parity (unmerged vs. merged) | `true` |
| Post-reload tool call check | `["check_cibrc_rule"]` |

---

## Stage 0 (v0.2b) External OOD & Anti-Forgetting Baselines

Untouched `google/gemma-4-E4B-it` (`BF16`, `transformers==5.27.1`, `enable_thinking=False`, `do_sample=False`) evaluated across **16,355 external test-only items** by [`src/eval/eval_v02b_ood.py`](src/eval/eval_v02b_ood.py). Full results locked in [`artifacts/v02b_results.json`](artifacts/v02b_results.json).

| Benchmark | Language | `n` | Primary Metric | 95% Wilson CI | Secondary Breakdown |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **BhashaBench-Krishi** (`bharatgenai/BhashaBench-Krishi`) | EN | 12,648 | **35.22%** (`acc`) | `[34.39%, 36.05%]` | Easy `36.13%` · Med `35.20%` · Hard `32.45%` (`acc_norm 34.29%`) |
| **BhashaBench-Krishi** (`bharatgenai/BhashaBench-Krishi`) | HI | 2,757 | **32.10%** (`acc`) | `[30.38%, 33.87%]` | Easy `33.95%` · Med `29.75%` · Hard `20.00%` (`acc_norm 31.19%`) |
| **Global-MMLU-Lite** (`CohereLabs/Global-MMLU-Lite`) | EN | 400 | **39.50%** (`acc`) | `[34.83%, 44.37%]` | CA `38.50%` · CS `40.50%` (`acc_norm 34.25%`) |
| **Global-MMLU-Lite** (`CohereLabs/Global-MMLU-Lite`) | HI | 400 | **38.00%** (`acc`) | `[33.38%, 42.85%]` | CA `39.50%` · CS `36.50%` (`acc_norm 32.50%`) |
| **IFEval** (`google/IFEval`, `seed=42`) | EN | 100 | **87.00%** (strict) | `[79.02%, 92.24%]` | Inst strict `91.50%` · Loose `87.00%` |
| **IFEval-Hi** (`nvidia/IFEval-Hi`, `seed=42`) | HI | 50 | **74.00%** (strict) | `[60.45%, 84.13%]` | Inst strict `80.00%` · Loose `76.00%` |

*Notes:*
- `BhashaBench-Krishi` uses BharatGen's exact `utils_bbk.py` prompt template and full-option log-likelihood scoring (`acc`).
- `Global-MMLU-Lite` splits Culturally Agnostic (`CA`, 200) vs. Culturally Sensitive (`CS`, 200); Tamil is excluded by the upstream dataset.
- `IFEval` uses Google's official deterministic `instruction_following_eval` verifiers (`josejg/instruction_following_eval`).
- **Provenance:** `global_mmlu_lite_en/hi`, `ifeval_en/hi`, `bhashabench_krishi_hi`, and `bhashabench_krishi_en[0:7750]` ran on Colab Pro L4; `bhashabench_krishi_en[7750:12648]` resumed on Colab Pro A100-SXM4-80GB. Secondary `acc_letter` in this locked run used bare `'A'`–`'D'` tokens (future runs encode `' A'`–`' D'` with a leading space).

These locked baselines confirm strong general instruction-following (`87%` EN / `74%` HI strict IFEval) alongside weak zero-shot Indian agricultural MCQ accuracy (`35.2%` EN / `32.1%` HI on BhashaBench-Krishi) — giving a clean, leak-free yardstick for post-training and anti-forgetting checks.

---

## Anti-Stat-Padding Gate

Before any cloud GPU eval, synthetic data run, or fine-tuning job, this repository enforces a 5-check gate (see [`AGENTS.md`](AGENTS.md)):

1. **Verbatim raw prompt spot-check** — no parenthetical translations, trap cues, or retriever-cheat overrides.
2. **Negative-control unit tests** — bad/cheating outputs (e.g., guessed dose with trailing `?`, banned chemical with dose leak, wrong reply language) must score `0` / `False`.
3. **Strict `dev` vs. `holdout` isolation** — page-disjoint splits with Wilson 95% CIs and `dev - holdout` generalization gap logged side-by-side.
4. **Fresh-eyes auditor review** — independent read-only audit before allocating GPU spend.
5. **Local CPU dry-run & incremental persistence** — schema/shape/prefix-mask checks locally first, periodic downloads during Colab runs, immediate `colab stop` after completion.

> [!IMPORTANT]
> **Hardware constraint:** Never run Gemma 4 E4B on Kaggle T4 FP16 (causes FP16 overflow/NaNs). Run strictly in **BF16** on Colab Pro L4 (24 GB) or A100.

---

## Quick Start

Requires Python **3.12** (`>=3.12,<3.13`) and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dev dependencies (CPU-only checks & tests)
uv sync --dev

# 2. Lint and run the full test suite (462 tests)
uv run ruff check .
uv run pytest -q

# 3. Validate workspace skills & rules
uv run python .agents/skills/verify-skill-health/scripts/check_skills.py
```

### Optional Extras

```bash
# PDF ingestion stack (Docling + pdfplumber)
uv sync --extra ingest

# GPU evaluation & LoRA merge stack (Colab Pro L4/A100 BF16)
uv sync --extra eval-gpu

# Note: default `eval_v02b_ood` IFEval tasks also require installing
# `instruction_following_eval` (`josejg/instruction_following_eval`) and its
# runtime dependencies separately (not bundled in `[eval-gpu]`).
```

### Local Preflight & Evaluation Scripts

```bash
# Audit Torture-60 probes & offline SQLite retriever (requires local data_local/pop.sqlite)
uv run python -m src.eval.preflight_retriever

# Re-score saved v0.2a answers without a GPU (requires local trace files)
uv run python -m src.eval.eval_torture_60 --rescore-traces <trace-folder> --output-dir artifacts

# Run Stage 0 (v0.2b) external OOD & anti-forgetting baselines on L4/A100 BF16
uv run python -m src.eval.eval_v02b_ood --help
```

---

## Repository Structure

```text
Calyx-4B/
├── .agents/                # Workspace rules & PR verification skills
├── .github/workflows/      # CI: leak check, skill health, ruff, pytest
├── artifacts/              # Verified non-copyrighted JSON/JSONL audit outputs
│   ├── ingest_manifest.json
│   ├── rejected.jsonl
│   ├── v02a_probe_audit.json
│   ├── v02a_results.json
│   ├── v02a_results_rescored.json
│   ├── v02a_smoke_merge.json
│   └── v02b_results.json
├── data/                   # Clean metadata & eval probes (NO raw PoP PDFs)
│   ├── aliases_trilingual.json
│   ├── cibrc_rules_2026_10.json
│   └── eval_v02_torture_60.jsonl
├── notebooks/
│   └── v02a_colab_l4_torture_and_merge.ipynb
├── src/
│   ├── config.py           # Isolated PROJECT_NAME & corpus manifest
│   ├── ingest/             # fetch_parse, qa_gates (7 gates), index_sqlite
│   ├── tools/              # 5 flat Pydantic v2 tools + Verification Card
│   └── eval/               # gemma4_runner, eval_torture_60, eval_v02b_ood,
│                           # lint_probes, preflight_retriever, smoke_merge
├── tests/                  # 462 unit & negative-control tests
├── AGENTS.md               # Repository invariants & 5-Check Pre-GPU Gate
└── pyproject.toml
```

---

## Data Hygiene & Roadmap

### Never Redistributed (Git & Hugging Face)
- Raw government PoP PDFs (`data_local/raw_pdfs/`)
- Verbatim extracted PoP tables (`data_local/parsed/`)
- SQLite index (`data_local/pop.sqlite`)
- Secrets / `.env` files

Users rebuild `data_local/` locally via `src/ingest/` from the official public URLs listed in [`src/config.py`](src/config.py).

### Roadmap
- [x] **v0.1** — Option C corpus ingestion, 7 bbox-cropped QA gates, SQLite FTS5 index, 5 flat agronomic/CIB&RC tools, Glass-Box Verification Card.
- [x] **v0.2a** — Torture-60 benchmark, L4 BF16 baselines (Arms A / B1 / B2), Gemma 4 KV-shared LoRA smoke-merge parity verified.
- [x] **v0.2b** — Stage 0 external OOD & anti-forgetting baselines locked across 16,355 items (BhashaBench-Krishi, Global-MMLU-Lite, IFEval EN/HI) on L4/A100 BF16.
- [ ] **Round 1** — Fine-tune on doses and bans, automatic ban check, offline laptop version.
- [ ] **Round 2** — Weather, crop calendar, schemes, prices and photo diagnosis, then retrain.
- [ ] **Round 3** — More crops and a phone version. See [`docs/project_plan.md`](docs/project_plan.md).

---

## Contributing & License

All changes follow a strict PR-only workflow ([`.agents/rules/pr-workflow.md`](.agents/rules/pr-workflow.md)): branch from `main`, pass `.agents/skills/verify-pr/scripts/verify_pr.py`, attach an independent read-only audit, and merge via human review in GitHub.

Base model weights (`google/gemma-4-E4B-it`) are governed by Google's Gemma Terms of Use. Statutory pesticide classifications are sourced from India's [CIB&RC / PPQS](https://ppqs.gov.in/) notifications as of October 31, 2026; under the Insecticides Act, 1968, absence from this blocklist does **not** imply legal label-claim approval on a crop.
