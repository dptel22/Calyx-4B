"""Tests for the 7 deterministic PoP QA gates and Docling -> pdfplumber bbox conversion."""

from __future__ import annotations

import pdfplumber
import pytest

from src.config import RAW_PDF_DIR
from src.ingest.qa_gates import (
    docling_bbox_to_pdfplumber,
    expand_docling_table_to_grid,
    run_7_qa_gates,
)


def test_docling_bbox_bottomleft_to_pdfplumber():
    # Page 595 x 842 (A4). In BOTTOMLEFT, t=742 (100pt from top), b=542 (300pt from top)
    bbox = {"l": 50.0, "t": 742.0, "r": 545.0, "b": 542.0, "coord_origin": "BOTTOMLEFT"}
    x0, top, x1, bottom = docling_bbox_to_pdfplumber(
        bbox, page_width=595.0, page_height=842.0, pad=0
    )
    assert x0 == pytest.approx(50.0)
    assert x1 == pytest.approx(545.0)
    assert top == pytest.approx(100.0)
    assert bottom == pytest.approx(300.0)


def test_docling_bbox_topleft_to_pdfplumber():
    bbox = {"l": 40.0, "t": 120.0, "r": 500.0, "b": 320.0, "coord_origin": "TOPLEFT"}
    x0, top, x1, bottom = docling_bbox_to_pdfplumber(
        bbox, page_width=595.0, page_height=842.0, pad=2
    )
    assert x0 == pytest.approx(38.0)
    assert top == pytest.approx(118.0)
    assert x1 == pytest.approx(502.0)
    assert bottom == pytest.approx(322.0)


def test_docling_bbox_real_page_alignment():
    """Verify Docling BOTTOMLEFT -> pdfplumber crop aligns with real text on 01_Rice.pdf."""
    rice_pdf = RAW_PDF_DIR / "01_Rice.pdf"
    if not rice_pdf.is_file():
        pytest.skip("Local data_local/raw_pdfs/01_Rice.pdf not present in CI")

    with pdfplumber.open(str(rice_pdf)) as pdf:
        page = pdf.pages[0]
        words = page.extract_words()
        assert words, "Expected born-digital words on page 1 of 01_Rice.pdf"
        # Pick the first word, convert its pdfplumber TOPLEFT coords into Docling BOTTOMLEFT,
        # then convert back and verify cropping recovers the exact word.
        w = words[0]
        docling_bl = {
            "l": w["x0"],
            "r": w["x1"],
            "t": float(page.height) - float(w["top"]),
            "b": float(page.height) - float(w["bottom"]),
            "coord_origin": "BOTTOMLEFT",
        }
        crop_box = docling_bbox_to_pdfplumber(
            docling_bl,
            page_width=float(page.width),
            page_height=float(page.height),
            pad=2.0,
        )
        extracted = (page.crop(crop_box).extract_text() or "").strip()
        assert w["text"] in extracted


def test_expand_docling_table_propagates_spans():
    table_dict = {
        "data": {
            "num_rows": 3,
            "num_cols": 3,
            "table_cells": [
                {"text": "Pest", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
                 "start_col_offset_idx": 0, "end_col_offset_idx": 1, "column_header": True},
                {"text": "Chemical", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
                 "start_col_offset_idx": 1, "end_col_offset_idx": 2, "column_header": True},
                {"text": "Dose", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
                 "start_col_offset_idx": 2, "end_col_offset_idx": 3, "column_header": True},
                {"text": "Stem borer", "start_row_offset_idx": 1, "end_row_offset_idx": 3,
                 "start_col_offset_idx": 0, "end_col_offset_idx": 1},
                {"text": "Chlorantraniliprole", "start_row_offset_idx": 1, "end_row_offset_idx": 2,
                 "start_col_offset_idx": 1, "end_col_offset_idx": 2},
                {"text": "0.3 ml/L", "start_row_offset_idx": 1, "end_row_offset_idx": 2,
                 "start_col_offset_idx": 2, "end_col_offset_idx": 3},
                {"text": "Cartap hydrochloride", "start_row_offset_idx": 2, "end_row_offset_idx": 3,
                 "start_col_offset_idx": 1, "end_col_offset_idx": 2},
                {"text": "2 g/L", "start_row_offset_idx": 2, "end_row_offset_idx": 3,
                 "start_col_offset_idx": 2, "end_col_offset_idx": 3},
            ],
        }
    }
    grid, has_hdr = expand_docling_table_to_grid(table_dict)
    assert has_hdr is True
    assert len(grid) == 3
    assert grid[2][0] == "Stem borer"


def test_qa_gates_pass_clean_table():
    grid = [
        ["Pest", "Chemical", "Dose"],
        ["Stem borer", "Chlorantraniliprole 18.5% SC", "0.3 ml/L"],
        ["Leaf blast", "Tricyclazole 75% WP", "0.6 g/L"],
    ]
    raw = (
        "Pest Chemical Dose Stem borer Chlorantraniliprole 18.5% SC 0.3 ml/L "
        "Leaf blast 75% 0.6 g/L"
    )
    res = run_7_qa_gates(grid, raw, has_header=True, crops=("rice",))
    assert res.passed is True
    assert res.gate_failures == []


def test_qa_gate1_catches_dosage_loss():
    grid = [["Pest", "Dose"], ["Stem borer", "3 ml/L"]]
    raw = "Pest Dose Stem borer 0.3 ml/L"
    res = run_7_qa_gates(grid, raw, crops=("rice",))
    assert not res.passed
    assert any("GATE1_DOSAGE_LOSS" in f for f in res.gate_failures)


def test_qa_gate1_catches_multiset_dosage_drop():
    # Raw bbox has '2 ml/L' twice, Docling dropped the second occurrence
    grid = [["Pest", "Dose"], ["Pest A", "2 ml/L"], ["Pest B", ""]]
    raw = "Pest Dose Pest A 2 ml/L Pest B 2 ml/L"
    res = run_7_qa_gates(grid, raw, crops=("rice",))
    assert not res.passed
    assert any("GATE1_DOSAGE_LOSS" in f for f in res.gate_failures)


def test_qa_gate2_catches_non_rectangular_and_empty_header():
    grid = [["", ""], ["Row1", "10 kg/ha", "extra"]]
    res = run_7_qa_gates(grid, "10 kg/ha", crops=("rice",))
    assert not res.passed
    assert any("GATE2_NON_RECTANGULAR" in f for f in res.gate_failures)
    assert any("GATE2_EMPTY_HEADER" in f for f in res.gate_failures)


def test_qa_gate3_catches_ligature_and_operator_collapse():
    grid = [["Pest", "Chemical", "Threshold"], ["BPH", "fpronil 5% SC", "= 10 hoppers"]]
    raw = "Pest Chemical Threshold BPH fipronil 5% SC >= 10 hoppers"
    res = run_7_qa_gates(grid, raw, crops=("rice",))
    assert not res.passed
    assert any("GATE3_LIGATURE_CORRUPTION" in f for f in res.gate_failures)
    assert any("GATE3_OPERATOR_COLLAPSE" in f for f in res.gate_failures)


def test_qa_gate4_and_gate5_catch_dangling_unit_and_bounds():
    grid = [["Crop", "Seed rate", "Spray"], ["Bajra", "17kg/", "120 ml/L"]]
    raw = "Crop Seed rate Spray Bajra 17kg/ 120 ml/L"
    res = run_7_qa_gates(grid, raw, crops=("bajra",))
    assert not res.passed
    assert any("GATE4_DANGLING_UNIT" in f for f in res.gate_failures)
    assert any("GATE5_BOUNDS" in f for f in res.gate_failures)


def test_qa_gate6_catches_dot_leader_repetition_and_headerless_top():
    grid = [["A", "." * 60 + " 10 kg/ha"]]
    res = run_7_qa_gates(grid, "10 kg/ha", has_header=False, is_page_top=True)
    assert not res.passed
    assert any("GATE6_REPETITION_LOOP" in f for f in res.gate_failures)
    assert any("GATE6_CONTINUATION_NO_HEADER" in f for f in res.gate_failures)


def test_qa_gate6_allows_normal_repeated_agronomic_phrases():
    # Normal agronomic table cells (~0.35 3-gram repetition) must NOT be false-rejected
    cell = "Apply 2 ml/L at 30 days or 2 ml/L at 45 days after sowing"
    grid = [["Pest", "Recommendation"], ["Leaf folder", cell]]
    res = run_7_qa_gates(grid, cell, has_header=True, crops=("rice",))
    assert res.passed is True


def test_resolve_page_crops_and_full_text_cibrc_scan():
    from src.config import OPTION_C_CORPUS
    from src.ingest.fetch_parse import resolve_page_crops
    from src.ingest.qa_gates import scan_cibrc_violations

    icar = OPTION_C_CORPUS[0]
    assert resolve_page_crops(icar, 31) == ("bajra",)
    assert resolve_page_crops(icar, 65) == ("jowar",)
    assert resolve_page_crops(icar, 80) == ("ragi",)
    assert resolve_page_crops(icar, 100) == ("other",)

    # Mancozeb past char 450 must be caught on Jowar, NOT falsely flagged on Ragi
    long_text = ("Clean agronomy notes. " * 40) + "Spray Mancozeb 75% WP at 2 g/L."
    assert len(long_text) > 600
    assert scan_cibrc_violations(long_text, crops=("jowar",)) != []
    assert scan_cibrc_violations(long_text, crops=("ragi",)) == []


def test_qa_gate7_catches_cibrc_bans():
    grid = [["Pest", "Chemical", "Dose"], ["Shoot fly", "Mancozeb 75% WP", "2 g/L"]]
    res = run_7_qa_gates(grid, "75% 2 g/L", crops=("jowar",))
    assert not res.passed
    assert any("GATE7_CIBRC_BLOCKLIST" in f for f in res.gate_failures)
    assert any(h["chemical"] == "Mancozeb" for h in res.cibrc_hits)
