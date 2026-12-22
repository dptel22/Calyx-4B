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


def test_bm25_beats_irrelevant_table_and_preserves_deep_dosage(tmp_path: Path):
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    db_path = tmp_path / "pop.sqlite"

    deep_prose = (
        ("General cotton field preparation and spacing notes. " * 30)
        + "For whitefly control in cotton, spray Imidacloprid 17.8% SL at 0.5 ml/L."
    )
    assert len(deep_prose) > 1500

    sample_chunks = [
        {
            "doc_id": "TNAU_CPG_COTTON_2019_p001_t001",
            "source_id": "TNAU_CPG_COTTON_2019",
            "crop": "cotton",
            "state": "Tamil Nadu",
            "page_no": 1,
            "chunk_type": "table",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Cotton Climate Table",
            "content": "T_Max 40C T_Min 12C Rainfall 500-700 mm",
        },
        {
            "doc_id": "TNAU_CPG_COTTON_2019_p027_prose",
            "source_id": "TNAU_CPG_COTTON_2019",
            "crop": "cotton",
            "state": "Tamil Nadu",
            "page_no": 27,
            "chunk_type": "prose",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Cotton Whitefly Management",
            "content": deep_prose,
        },
    ]
    (parsed_dir / "cotton.json").write_text(json.dumps(sample_chunks), encoding="utf-8")
    build_sqlite_index(parsed_dir=parsed_dir, db_path=db_path)

    # Hindi query with crop + pest MUST rank whitefly prose #1 (not climate table!)
    res_hi = pop_search(crop="cotton", query="कपास सफेद मक्खी", state="Tamil Nadu", db_path=db_path)
    assert res_hi["count"] >= 1
    assert res_hi["results"][0]["doc_id"] == "TNAU_CPG_COTTON_2019_p027_prose"
    # Deep dosage past char 1500 must be visible in centered excerpt (not cut at 600 chars)
    assert "0.5 ml/L" in res_hi["results"][0]["excerpt"]


def test_table_excerpt_preserves_header_row(tmp_path: Path):
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    db_path = tmp_path / "pop.sqlite"

    header = "Pest\tRecommended Chemical\tDosage (ml/L)"
    filler_rows = "\n".join(f"Minor pest {i}\tNeem oil\t3.0 ml/L" for i in range(80))
    target_row = "Stem borer\tChlorantraniliprole 18.5% SC\t0.3 ml/L"
    big_table = f"{header}\n{filler_rows}\n{target_row}"
    assert len(big_table) > 2200

    chunks = [
        {
            "doc_id": "TNAU_CPG_RICE_2019_p061_t053",
            "source_id": "TNAU_CPG_RICE_2019",
            "crop": "rice",
            "state": "Tamil Nadu",
            "page_no": 61,
            "chunk_type": "table",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Rice Pest Management Table",
            "content": big_table,
        }
    ]
    (parsed_dir / "rice.json").write_text(json.dumps(chunks), encoding="utf-8")
    build_sqlite_index(parsed_dir=parsed_dir, db_path=db_path)

    res = pop_search(
        crop="rice",
        query="Chlorantraniliprole",
        state="Tamil Nadu",
        db_path=db_path,
        max_excerpt_chars=800,
    )
    assert res["count"] == 1
    excerpt = res["results"][0]["excerpt"]
    assert excerpt.startswith(header)
    assert "0.3 ml/L" in excerpt


def test_hindi_phrase_disambiguation_and_and_first_ranking(tmp_path: Path):
    """Multi-word Hindi 'भूरा धब्बा' (brown spot) must not collide with 'भूरा फुदका' (BPH)."""
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    db_path = tmp_path / "pop.sqlite"

    chunks = [
        {
            "doc_id": "TNAU_CPG_RICE_2019_p061_t052",
            "source_id": "TNAU_CPG_RICE_2019",
            "crop": "rice",
            "state": "Tamil Nadu",
            "page_no": 61,
            "chunk_type": "table",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Rice Pest ETL",
            "content": "Brown plant hopper ETL: 10 hoppers/hill. Blast monitoring.",
        },
        {
            "doc_id": "TNAU_CPG_RICE_2019_p069_prose",
            "source_id": "TNAU_CPG_RICE_2019",
            "crop": "rice",
            "state": "Tamil Nadu",
            "page_no": 69,
            "chunk_type": "prose",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Rice Disease Management",
            "content": (
                "For combined infection of blast and brown spot, "
                "spray Propineb 54.2% + Tricyclazole 15% WP @ 1250 g/ha."
            ),
        },
    ]
    (parsed_dir / "rice.json").write_text(json.dumps(chunks), encoding="utf-8")
    build_sqlite_index(parsed_dir=parsed_dir, db_path=db_path)

    res = pop_search(crop="rice", query="ब्लास्ट और भूरा धब्बा", state="Pan-India", db_path=db_path)
    assert res["count"] >= 1
    assert res["results"][0]["doc_id"] == "TNAU_CPG_RICE_2019_p069_prose"


def test_and_first_ranks_multi_concept_match_above_short_partial_match(tmp_path: Path):
    """Tamil 'தண்டு துளைப்பான் கோராஜன்' (stem borer + Coragen) ranks joint match #1 with OR backfill."""
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    db_path = tmp_path / "pop.sqlite"

    chunks = [
        {
            "doc_id": "TNAU_CPG_RICE_2019_p061_t052",
            "source_id": "TNAU_CPG_RICE_2019",
            "crop": "rice",
            "state": "Tamil Nadu",
            "page_no": 61,
            "chunk_type": "table",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Rice ETL",
            "content": "Stem borer: 10% dead hearts.",
        },
        {
            "doc_id": "TNAU_CPG_RICE_2019_p062_prose",
            "source_id": "TNAU_CPG_RICE_2019",
            "crop": "rice",
            "state": "Tamil Nadu",
            "page_no": 62,
            "chunk_type": "prose",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Rice Stem Borer Insecticides",
            "content": (
                "Stem borer chemical control: "
                "Chlorantraniliprole 18.5% SC @ 150 ml/ha."
            ),
        },
    ]
    (parsed_dir / "rice.json").write_text(json.dumps(chunks), encoding="utf-8")
    build_sqlite_index(parsed_dir=parsed_dir, db_path=db_path)

    res = pop_search(
        crop="rice",
        query="தண்டு துளைப்பான் கோராஜன்",
        state="Pan-India",
        top_k=5,
        db_path=db_path,
    )
    assert res["count"] == 2
    assert res["results"][0]["doc_id"] == "TNAU_CPG_RICE_2019_p062_prose"
    assert res["results"][1]["doc_id"] == "TNAU_CPG_RICE_2019_p061_t052"


def test_porter_stemming_and_stopword_cleaned_excerpt_centering(tmp_path: Path):
    """Plural 'Aphids' matches singular/Tamil query, and stopwords don't mis-center excerpts."""
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    db_path = tmp_path / "pop.sqlite"

    long_content = (
        ("General agronomy notes in the field for crop health and spacing. " * 25)
        + "Management of aphids on finger millet: spray Dimethoate 30 EC at 2 ml/L."
    )
    chunks = [
        {
            "doc_id": "ICAR_IIMR_GAP_2025_p083_prose",
            "source_id": "ICAR_IIMR_GAP_2025",
            "crop": "ragi",
            "state": "Pan-India",
            "page_no": 83,
            "chunk_type": "prose",
            "quarantined": False,
            "quarantine_reason": "",
            "title": "Ragi Aphids Control",
            "content": long_content,
        }
    ]
    (parsed_dir / "ragi.json").write_text(json.dumps(chunks), encoding="utf-8")
    build_sqlite_index(parsed_dir=parsed_dir, db_path=db_path)

    res_ta = pop_search(
        crop="ragi",
        query="அசுவினி பூச்சி மருந்து",
        state="Pan-India",
        db_path=db_path,
        max_excerpt_chars=600,
    )
    assert res_ta["count"] == 1
    assert "Dimethoate 30 EC" in res_ta["results"][0]["excerpt"]

    res_en = pop_search(
        crop="ragi",
        query="what is the recommended dose for aphid control in my ragi crop?",
        state="Pan-India",
        db_path=db_path,
        max_excerpt_chars=600,
    )
    assert res_en["count"] == 1
    assert "Dimethoate 30 EC" in res_en["results"][0]["excerpt"]
