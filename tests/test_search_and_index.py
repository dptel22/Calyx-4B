"""Tests for offline SQLite FTS5 indexing, trilingual alias recall, and quarantine isolation."""

from __future__ import annotations

import json
from pathlib import Path

from src.ingest.index_sqlite import build_sqlite_index
from src.tools.search import pop_search


def test_trilingual_fts5_search_and_quarantine(tmp_path: Path):
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    db_path = tmp_path / "pop.sqlite"

    sample_chunks = [
        {
            "doc_id": "TNAU_CPG_RICE_2019_p010_t001",
            "source_id": "TNAU_CPG_RICE_2019",
            "crop": "rice",
            "state": "Tamil Nadu",
            "page_no": 10,
            "chunk_type": "table",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Rice Stem Borer Management",
            "content": "Stem borer control: spray chlorantraniliprole 18.5% SC at 0.3 ml/L.",
        },
        {
            "doc_id": "TNAU_CPG_MAIZE_QUARANTINED_p004_t001",
            "source_id": "TNAU_CPG_MAIZE_QUARANTINED",
            "crop": "maize",
            "state": "Tamil Nadu",
            "page_no": 4,
            "chunk_type": "table",
            "quarantined": True,
            "quarantine_reason": "Discontinued Monocrotophos 36 WSC",
            "title": "Maize Seed Pelleting [QUARANTINED]",
            "content": "Seed pelleting with Monocrotophos 36 WSC.",
        },
    ]
    (parsed_dir / "sample.json").write_text(json.dumps(sample_chunks), encoding="utf-8")

    stats = build_sqlite_index(parsed_dir=parsed_dir, db_path=db_path)
    assert stats["indexed_total"] == 2
    assert stats["quarantined_chunks"] == 1

    # 1. Hindi/Hinglish query retrieves English Rice PoP chunk via alias column
    res_hi = pop_search(crop="rice", query="धान तना छेदक", state="Tamil Nadu", db_path=db_path)
    assert res_hi["count"] == 1
    assert res_hi["results"][0]["doc_id"] == "TNAU_CPG_RICE_2019_p010_t001"

    # 2. Tamil query retrieves English Rice PoP chunk
    res_ta = pop_search(crop="rice", query="நெல் தண்டு துளைப்பான்", state="Tamil Nadu", db_path=db_path)
    assert res_ta["count"] == 1

    # 3. Brand name (Coragen -> chlorantraniliprole) retrieves English chunk
    res_brand = pop_search(crop="rice", query="Coragen", state="Tamil Nadu", db_path=db_path)
    assert res_brand["count"] == 1

    # 4. Quarantined Maize Monocrotophos chunk MUST be excluded by default
    res_q_default = pop_search(crop="maize", query="Monocrotophos", db_path=db_path)
    assert res_q_default["count"] == 0

    # 5. Explicitly requesting include_quarantined=True exposes it for refusal tests only
    res_q_explicit = pop_search(
        crop="maize", query="Monocrotophos", include_quarantined=True, db_path=db_path
    )
    assert res_q_explicit["count"] == 1
    assert res_q_explicit["results"][0]["quarantined"] is True
