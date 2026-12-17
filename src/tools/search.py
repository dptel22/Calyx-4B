"""Offline SQLite FTS5 search over indexed PoP chunks with quarantine enforcement."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from src.config import SQLITE_DB_PATH
from src.tools.schemas import PopSearchInput

FTS_SANITIZE_RE = re.compile(r"[^\w\u0900-\u097F\u0B80-\u0BFF]+", re.UNICODE)


def _build_fts_query(raw_query: str) -> str:
    tokens = [t for t in FTS_SANITIZE_RE.split(raw_query.strip()) if t]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def pop_search(
    crop: str,
    query: str,
    state: str = "Pan-India",
    top_k: int = 5,
    include_quarantined: bool = False,
    *,
    db_path: Path = SQLITE_DB_PATH,
) -> dict[str, Any]:
    """Query the local SQLite FTS5 PoP index across EN, HI/Hinglish, and Tamil aliases."""
    inp = PopSearchInput(
        crop=crop,  # type: ignore[arg-type]
        query=query,
        state=state,
        top_k=top_k,
        include_quarantined=include_quarantined,
    )
    if not db_path.is_file():
        return {
            "crop": inp.crop,
            "state": inp.state,
            "results": [],
            "error": f"SQLite PoP index not found at {db_path}. Run stage0 ingestion first.",
        }

    fts_expr = _build_fts_query(inp.query)
    if not fts_expr:
        return {"crop": inp.crop, "state": inp.state, "results": []}

    crop_filter = "jowar" if inp.crop == "sorghum" else inp.crop

    sql = """
        SELECT
            d.doc_id,
            d.source_id,
            d.crop,
            d.state,
            d.page_no,
            d.chunk_type,
            d.quarantined,
            d.quarantine_reason,
            d.title,
            substr(d.content, 1, 600) AS excerpt,
            bm25(documents_fts) AS rank
        FROM documents_fts
        JOIN documents d ON d.doc_id = documents_fts.doc_id
        WHERE documents_fts MATCH ?
          AND (? = 'other' OR lower(d.crop) LIKE '%' || lower(?) || '%')
          AND (? = 1 OR d.quarantined = 0)
        ORDER BY
            CASE WHEN lower(d.state) = lower(?) THEN 0 ELSE 1 END,
            CASE WHEN d.chunk_type = 'table' THEN 0 ELSE 1 END,
            rank ASC
        LIMIT ?
    """

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            sql,
            (
                fts_expr,
                crop_filter,
                crop_filter,
                1 if inp.include_quarantined else 0,
                inp.state,
                inp.top_k,
            ),
        ).fetchall()
    finally:
        conn.close()

    results = [
        {
            "doc_id": r["doc_id"],
            "source_id": r["source_id"],
            "crop": r["crop"],
            "state": r["state"],
            "page_no": r["page_no"],
            "chunk_type": r["chunk_type"],
            "quarantined": bool(r["quarantined"]),
            "quarantine_reason": r["quarantine_reason"],
            "title": r["title"],
            "excerpt": r["excerpt"],
        }
        for r in rows
    ]
    return {
        "crop": inp.crop,
        "state": inp.state,
        "include_quarantined": inp.include_quarantined,
        "count": len(results),
        "results": results,
    }
