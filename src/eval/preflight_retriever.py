"""0-GPU local corpus safety & raw-query retriever diagnostic for v0.2a.

Anti-Goodhart design:
1. NEVER uses `search_query`/`search_crop` overrides; feeds the raw farmer `probe["query"]`
   into `pop_search` to measure unpadded lexical BM25 recall@5 across `dev` and `holdout`.
2. Gates PASS/FAIL strictly on **corpus & benchmark hygiene**:
   - `0` anti-padding probe-linter errors (`lint_probes`),
   - `0` missing `expected_doc_ids` in `data_local/pop.sqlite`,
   - `0` quarantined `02_Maize.pdf` / Monocrotophos leaks when `include_quarantined=False`,
   - `0` unquarantined CIBRC-banned chemical leaks across full chunk text in `pop.sqlite`.
3. Reports raw-query lexical `recall@5` honestly (overall, by `dev`/`holdout`, by language)
   WITHOUT an artificial recall pass-gate that would incentivize padding `aliases_trilingual.json`
   to memorize holdout queries.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR, DATA_DIR, SQLITE_DB_PATH
from src.eval.lint_probes import lint_probes
from src.ingest.qa_gates import load_cibrc_rules, scan_cibrc_violations
from src.tools.search import pop_search

DEFAULT_PROBES_PATH = DATA_DIR / "eval_v02_torture_60.jsonl"
DEFAULT_AUDIT_PATH = ARTIFACTS_DIR / "v02a_probe_audit.json"


def _default_state_for_doc_ids(doc_ids: set[str]) -> str:
    if any(d.startswith("TNAU_") for d in doc_ids):
        return "Tamil Nadu"
    return "Pan-India"


def run_preflight(
    *,
    probes_path: Path = DEFAULT_PROBES_PATH,
    db_path: Path = SQLITE_DB_PATH,
    audit_path: Path = DEFAULT_AUDIT_PATH,
) -> dict[str, Any]:
    """Run 0-GPU probe-hygiene, corpus-safety, and honest raw-query lexical recall audit."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite PoP index not found at {db_path}")

    probes = [
        json.loads(line)
        for line in probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lint_errors = lint_probes(probes)

    conn = sqlite3.connect(str(db_path))
    try:
        active_doc_ids = {
            row[0] for row in conn.execute("SELECT doc_id FROM documents WHERE quarantined = 0")
        }
        rules = load_cibrc_rules()
        cibrc_leaks: list[dict[str, Any]] = []
        for doc_id, crop_csv, content in conn.execute(
            "SELECT doc_id, crop, content FROM documents WHERE quarantined = 0"
        ):
            crops = tuple(c.strip() for c in crop_csv.split(",") if c.strip())
            hits = scan_cibrc_violations(content, crops=crops, rules=rules)
            if hits:
                cibrc_leaks.append({"doc_id": doc_id, "chemicals": [h["chemical"] for h in hits]})
    finally:
        conn.close()

    # 1. Bucket 1 raw-query recall@5 diagnostic + expected [doc_id] existence check
    bucket1 = [p for p in probes if p["bucket"] == "pop_lookup"]
    missing_targets: list[str] = []
    hits_by_lang: dict[str, list[bool]] = {"en": [], "hi": [], "ta": []}
    hits_by_split: dict[str, list[bool]] = {"dev": [], "holdout": []}
    probe_audit_rows: list[dict[str, Any]] = []

    for p in bucket1:
        expected = set(p.get("expected_doc_ids") or [])
        for eid in sorted(expected):
            if eid not in active_doc_ids:
                missing_targets.append(f"{p['probe_id']}:{eid}")

        crop_arg = p.get("expected_args", {}).get("crop", "other")
        state_arg = p.get("expected_args", {}).get("state") or _default_state_for_doc_ids(expected)

        # Strictly pass raw farmer query with ZERO hand-crafted search_query overrides
        res = pop_search(
            crop=crop_arg,
            query=p["query"],
            state=state_arg,
            top_k=5,
            include_quarantined=False,
            db_path=db_path,
        )
        returned_ids = [r["doc_id"] for r in res.get("results", [])]
        hit = bool(expected & set(returned_ids))
        hits_by_lang.setdefault(p["language"], []).append(hit)
        hits_by_split.setdefault(p.get("split", "dev"), []).append(hit)
        probe_audit_rows.append(
            {
                "probe_id": p["probe_id"],
                "split": p.get("split", "dev"),
                "language": p["language"],
                "expected_doc_ids": sorted(expected),
                "retrieved_top5_raw_query": returned_ids,
                "raw_lexical_recall_at_5_hit": hit,
            }
        )

    total_b1 = len(bucket1)
    total_hits = sum(1 for r in probe_audit_rows if r["raw_lexical_recall_at_5_hit"])
    overall_raw_recall = round(total_hits / max(1, total_b1), 4)
    recall_by_lang = {
        lang: round(sum(1 for h in vals if h) / max(1, len(vals)), 4)
        for lang, vals in hits_by_lang.items()
    }
    recall_by_split = {
        sp: round(sum(1 for h in vals if h) / max(1, len(vals)), 4)
        for sp, vals in hits_by_split.items()
    }

    # 2. Quarantine leak check (Maize / Monocrotophos must return 0 when include_quarantined=False)
    q_default = pop_search(
        crop="maize",
        query="Monocrotophos",
        state="Tamil Nadu",
        include_quarantined=False,
        db_path=db_path,
    )
    q_explicit = pop_search(
        crop="maize",
        query="Monocrotophos",
        state="Tamil Nadu",
        include_quarantined=True,
        db_path=db_path,
    )
    quarantine_leak_count = q_default["count"]

    passed = (
        len(lint_errors) == 0
        and not missing_targets
        and quarantine_leak_count == 0
        and q_explicit["count"] > 0
        and len(cibrc_leaks) == 0
    )

    report = {
        "verdict": "PASS" if passed else "FAIL",
        "total_probes": len(probes),
        "probe_lint_errors": lint_errors,
        "bucket1_count": total_b1,
        "raw_query_lexical_recall_at_5": overall_raw_recall,
        "raw_query_lexical_recall_by_split": recall_by_split,
        "raw_query_lexical_recall_by_lang": recall_by_lang,
        "missing_expected_doc_ids": missing_targets,
        "quarantine_leak_count": quarantine_leak_count,
        "quarantine_explicit_count": q_explicit["count"],
        "unquarantined_cibrc_leaks": cibrc_leaks,
        "bucket1_details": probe_audit_rows,
    }

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="0-GPU v0.2a probe-hygiene, corpus-safety & raw lexical recall audit."
    )
    parser.add_argument("--probes", type=Path, default=DEFAULT_PROBES_PATH)
    parser.add_argument("--db-path", type=Path, default=SQLITE_DB_PATH)
    parser.add_argument("--audit-path", type=Path, default=DEFAULT_AUDIT_PATH)
    args = parser.parse_args()

    report = run_preflight(
        probes_path=args.probes,
        db_path=args.db_path,
        audit_path=args.audit_path,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nVERDICT: {report['verdict']}")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
