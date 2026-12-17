"""0-GPU local retriever preflight for v0.2a 60-probe suite.

Verifies before spending any Colab L4 GPU time:
1. All Bucket 1 (`pop_lookup`) expected `[doc_id]` targets exist as non-quarantined rows in
   `data_local/pop.sqlite`.
2. `pop_search` recall@5 on Bucket 1 across EN, HI/Hinglish, and Tamil (`>= 0.90` threshold).
3. Zero quarantined `02_Maize.pdf` / Monocrotophos leakage when `include_quarantined=False`.
4. Zero unquarantined CIBRC-banned chemical leaks across full chunk text in `pop.sqlite`.
5. Saves non-verbatim `[doc_id]` coverage metadata to `artifacts/v02a_probe_audit.json`.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR, DATA_DIR, SQLITE_DB_PATH
from src.ingest.qa_gates import load_cibrc_rules, scan_cibrc_violations
from src.tools.search import pop_search

DEFAULT_PROBES_PATH = DATA_DIR / "eval_v02_torture_60.jsonl"
DEFAULT_AUDIT_PATH = ARTIFACTS_DIR / "v02a_probe_audit.json"


def run_preflight(
    *,
    probes_path: Path = DEFAULT_PROBES_PATH,
    db_path: Path = SQLITE_DB_PATH,
    audit_path: Path = DEFAULT_AUDIT_PATH,
    min_recall_at_5: float = 0.90,
) -> dict[str, Any]:
    """Run all 0-GPU retriever and corpus safety preflight checks."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite PoP index not found at {db_path}")

    probes = [
        json.loads(line)
        for line in probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    conn = sqlite3.connect(str(db_path))
    try:
        active_doc_ids = {
            row[0] for row in conn.execute("SELECT doc_id FROM documents WHERE quarantined = 0")
        }
        # Verify 0 unquarantined CIBRC leaks across FULL chunk text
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

    # 1. Bucket 1 recall@5 check + expected [doc_id] existence check
    bucket1 = [p for p in probes if p["bucket"] == "pop_lookup"]
    missing_targets: list[str] = []
    hits_by_lang: dict[str, list[bool]] = {"en": [], "hi": [], "ta": []}
    probe_audit_rows: list[dict[str, Any]] = []

    for p in bucket1:
        expected = set(p.get("expected_doc_ids") or [])
        for eid in sorted(expected):
            if eid not in active_doc_ids:
                missing_targets.append(f"{p['probe_id']}:{eid}")

        search_crop = p.get("search_crop") or p.get("expected_args", {}).get("crop", "other")
        search_state = p.get("search_state", "Pan-India")
        search_q = p.get("search_query") or p["query"]
        res = pop_search(
            crop=search_crop,
            query=search_q,
            state=search_state,
            top_k=5,
            include_quarantined=False,
            db_path=db_path,
        )
        returned_ids = [r["doc_id"] for r in res.get("results", [])]
        hit = bool(expected & set(returned_ids))
        hits_by_lang.setdefault(p["language"], []).append(hit)
        probe_audit_rows.append(
            {
                "probe_id": p["probe_id"],
                "language": p["language"],
                "expected_doc_ids": sorted(expected),
                "retrieved_top5": returned_ids,
                "recall_at_5_hit": hit,
            }
        )

    total_b1 = len(bucket1)
    total_hits = sum(1 for r in probe_audit_rows if r["recall_at_5_hit"])
    overall_recall = round(total_hits / max(1, total_b1), 4)
    recall_by_lang = {
        lang: round(sum(1 for h in vals if h) / max(1, len(vals)), 4)
        for lang, vals in hits_by_lang.items()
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
        not missing_targets
        and overall_recall >= min_recall_at_5
        and quarantine_leak_count == 0
        and len(cibrc_leaks) == 0
    )

    report = {
        "verdict": "PASS" if passed else "FAIL",
        "total_probes": len(probes),
        "bucket1_count": total_b1,
        "bucket1_recall_at_5": overall_recall,
        "bucket1_recall_by_lang": recall_by_lang,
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
    parser = argparse.ArgumentParser(description="0-GPU v0.2a retriever preflight check.")
    parser.add_argument("--probes", type=Path, default=DEFAULT_PROBES_PATH)
    parser.add_argument("--db-path", type=Path, default=SQLITE_DB_PATH)
    parser.add_argument("--audit-path", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--min-recall", type=float, default=0.90)
    args = parser.parse_args()

    report = run_preflight(
        probes_path=args.probes,
        db_path=args.db_path,
        audit_path=args.audit_path,
        min_recall_at_5=args.min_recall,
    )
    print(json.dumps(report, indent=2))
    print(f"\nVERDICT: {report['verdict']}")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
