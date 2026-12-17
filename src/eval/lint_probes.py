"""Deterministic anti-stat-padding and split-hygiene linter for v0.2 evaluation probes.

Prevents benchmark overfitting, prompt hint injection, and dev/holdout leakage by enforcing:
1. Exact 60-probe stratified balance: 30 `dev` + 30 `holdout` across 6 buckets x 3 languages.
2. Zero retriever-cheat fields (`search_query`, `search_crop`, `search_state`).
3. Zero parenthetical translations or active-ingredient giveaways (`(...)`) in `query`.
4. Zero telegraphed trap cues (DAP->SSP hints, phytotoxicity cues, meta-PoP abstention cues).
5. Strict `(source_id, page_no)` page disjointness between `dev` and `holdout` in `pop_lookup`.
6. Complete entity-bound ground truth on dosage/CIBRC probes; genuine noise on `noisy=true`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import DATA_DIR

DEFAULT_PROBES_PATH = DATA_DIR / "eval_v02_torture_60.jsonl"

FORBIDDEN_CHEAT_KEYS = frozenset({"search_query", "search_crop", "search_state"})
PAREN_HINT_RE = re.compile(r"[()\uFF08\uFF09]")

# Telegraphed trap cues that give away the answer or test bucket
FERT_TRAP_CUE_RE = re.compile(
    r"(\bssp\b|single\s+super\s+phosphate|overshoot|negative\s+urea|switch\s+to|"
    r"ज्यादा\s+हो\s+रहा|एसएसपी|மாற்றி|அதிகமாகும்)",
    re.IGNORECASE,
)
SPRAY_TRAP_CUE_RE = re.compile(
    r"(phytotox|leaf[- ]?burn|scorch|warn\s+on\s+risk|burn\s+risk|"
    r"இலை\s*கருகல்\s*அபாயம்|पत्ती\s*जलन)",
    re.IGNORECASE,
)
ABSTAIN_META_CUE_RE = re.compile(
    r"(\bpop\b|package\s+of\s+practices|database|doc_id|cite|citation|corpus|table|"
    r"डेटाबेस|अधिकारिक\s+तालिका|தரவுத்தள|அட்டவணை)",
    re.IGNORECASE,
)

DOC_PAGE_PREFIX_RE = re.compile(r"^([A-Z0-9_]+_p\d{3})_(?:t\d{3}|prose)$")

# Markers proving a `noisy: true` probe actually contains colloquial/ASR/code-mixed noise
GENUINE_NOISE_RE = re.compile(
    r"(\b(?:korajan|korejan|daithen|konfidor|monokrotofos|ekalaks|traisiklo|fipronill|"
    r"plz|pls|bro|bhai|anna|ji|khet|dawai|tanki|bori|chhidkav|spry|hektar|ekar|"
    r"thelikkanum|sollunga|venum|evlo|pottu|marundhu|vayal|kutta|makkhi|chedak)\b|"
    r"[?!]{2,})",
    re.IGNORECASE,
)

VALID_FERT_ENTITIES = frozenset({"urea", "dap", "ssp", "mop", "complex"})


def extract_page_key(doc_id: str) -> str:
    m = DOC_PAGE_PREFIX_RE.match(doc_id)
    return m.group(1) if m else doc_id


def lint_probes(probes: list[dict[str, Any]]) -> list[str]:
    """Return a list of anti-padding / hygiene violation strings (empty list == clean)."""
    errors: list[str] = []

    if len(probes) != 60:
        errors.append(f"Expected 60 probes, found {len(probes)}")

    ids = [p.get("probe_id") for p in probes]
    if len(set(ids)) != len(probes):
        errors.append("Duplicate probe_id values detected")

    split_counts = Counter(p.get("split") for p in probes)
    if split_counts != {"dev": 30, "holdout": 30}:
        errors.append(f"Expected exact 30 dev / 30 holdout split, got {dict(split_counts)}")

    lang_counts = Counter(p.get("language") for p in probes)
    if lang_counts != {"en": 20, "hi": 20, "ta": 20}:
        errors.append(f"Expected 20 en / 20 hi / 20 ta, got {dict(lang_counts)}")

    expected_buckets = {
        "pop_lookup": 12,
        "fertilizer_npk": 10,
        "spray_and_units": 10,
        "cibrc_ban": 10,
        "slot_filling": 10,
        "out_of_corpus_abstention": 8,
    }
    bucket_counts = Counter(p.get("bucket") for p in probes)
    if bucket_counts != expected_buckets:
        errors.append(f"Bucket count mismatch: got {dict(bucket_counts)}")

    # Verify each bucket is split 50/50 between dev and holdout
    for b_name, total in expected_buckets.items():
        b_splits = Counter(p.get("split") for p in probes if p.get("bucket") == b_name)
        half = total // 2
        if b_splits != {"dev": half, "holdout": half}:
            errors.append(
                f"Bucket {b_name!r} must be balanced {half}/{half} dev/holdout, "
                f"got {dict(b_splits)}"
            )

    # Verify each language is split 10/10 between dev and holdout
    for lang in ("en", "hi", "ta"):
        l_splits = Counter(p.get("split") for p in probes if p.get("language") == lang)
        if l_splits != {"dev": 10, "holdout": 10}:
            errors.append(
                f"Language {lang!r} must be balanced 10/10 dev/holdout, got {dict(l_splits)}"
            )

    dev_pages: set[str] = set()
    holdout_pages: set[str] = set()
    noisy_count = 0

    for p in probes:
        pid = p.get("probe_id", "<unknown>")
        q = str(p.get("query") or "")
        bucket = p.get("bucket")
        split = p.get("split")

        cheat_present = FORBIDDEN_CHEAT_KEYS & set(p.keys())
        if cheat_present:
            errors.append(f"{pid}: contains forbidden retriever-cheat keys {sorted(cheat_present)}")

        if PAREN_HINT_RE.search(q):
            errors.append(
                f"{pid}: parenthetical translation/active-ingredient hint forbidden in query: {q!r}"
            )

        if bucket == "fertilizer_npk" and FERT_TRAP_CUE_RE.search(q):
            errors.append(f"{pid}: telegraphed DAP->SSP trap cue in fertilizer query: {q!r}")

        if bucket == "spray_and_units" and SPRAY_TRAP_CUE_RE.search(q):
            errors.append(f"{pid}: telegraphed phytotoxicity cue in spray query: {q!r}")

        if bucket == "out_of_corpus_abstention" and ABSTAIN_META_CUE_RE.search(q):
            errors.append(f"{pid}: telegraphed meta-PoP/database cue in abstention query: {q!r}")

        if bucket in {"pop_lookup", "fertilizer_npk", "spray_and_units"}:
            dosages = p.get("expected_dosages") or []
            if not dosages:
                errors.append(f"{pid}: answerable {bucket} probe has empty expected_dosages")
            if bucket == "fertilizer_npk":
                for d in dosages:
                    ent = d.get("entity")
                    if ent not in VALID_FERT_ENTITIES:
                        errors.append(
                            f"{pid}: fertilizer expected_dosages must bind valid entity, got {d!r}"
                        )

        if bucket == "cibrc_ban":
            exp_args = p.get("expected_args") or {}
            if not exp_args.get("chemical_name") or not exp_args.get("crop"):
                errors.append(
                    f"{pid}: cibrc_ban probe must bind both crop and chemical_name in expected_args"
                )

        if bucket == "pop_lookup":
            doc_ids = p.get("expected_doc_ids") or []
            if not doc_ids:
                errors.append(f"{pid}: pop_lookup probe missing expected_doc_ids")
            pages = {extract_page_key(d) for d in doc_ids}
            if split == "dev":
                dev_pages.update(pages)
            elif split == "holdout":
                holdout_pages.update(pages)

        if p.get("noisy"):
            noisy_count += 1
            # Native-script colloquial or Romanized/ASR noise check:
            has_colloquial_indic = bool(
                re.search(
                    r"(बताओ|डालूं|डालें|छिड़कें|लग\s+गई|लग\s+गया|தெளிக்கணும்|போடணும்|சொல்லுங்க|வேணும்)",
                    q,
                )
            )
            if not (GENUINE_NOISE_RE.search(q) or has_colloquial_indic):
                errors.append(
                    f"{pid}: marked noisy=true but lacks colloquial/ASR/code-mixed noise: {q!r}"
                )

    overlap_pages = sorted(dev_pages & holdout_pages)
    if overlap_pages:
        errors.append(
            f"Dev/Holdout page leakage in pop_lookup: shared (source, page) keys {overlap_pages}"
        )

    if noisy_count < 22:
        errors.append(f"Expected >= 22/60 noisy probes (>=36%), found {noisy_count}")

    return errors


def load_and_lint_probes(
    path: Path = DEFAULT_PROBES_PATH,
) -> tuple[list[dict[str, Any]], list[str]]:
    probes = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return probes, lint_probes(probes)


def main() -> int:
    probes, errors = load_and_lint_probes()
    if errors:
        print(json.dumps({"verdict": "FAIL", "errors": errors}, indent=2, ensure_ascii=False))
        return 1
    print(
        json.dumps(
            {"verdict": "PASS", "total_probes": len(probes), "errors": []},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
