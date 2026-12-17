"""Stage 0 (v0.1) copyright-safe PDF fetcher, Docling JSON parser, and 7-QA-gate runner.

- Downloads Option C PDFs into gitignored `data_local/raw_pdfs/` (cache-first + `%PDF-` check).
- Parses tables via Docling `export_to_dict()` (never Markdown tabulate), cross-checked
  against bbox-cropped `pdfplumber`.
- Logs failing tables to `artifacts/rejected.jsonl` (metadata + failure reasons only, no raw PoP).
- Detects whether TNAU STCR-IPNS regression equations appear in `01_Rice.pdf` / `06_Cotton.pdf`.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pdfplumber

from src.config import (
    ARTIFACTS_DIR,
    INGEST_MANIFEST_PATH,
    OPTION_C_CORPUS,
    PARSED_DIR,
    RAW_PDF_DIR,
    REJECTED_JSONL_PATH,
    CorpusSource,
)
from src.ingest.qa_gates import (
    docling_bbox_to_pdfplumber,
    expand_docling_table_to_grid,
    load_cibrc_rules,
    run_7_qa_gates,
    scan_cibrc_violations,
)

# Verified 1-indexed PDF page ranges for ICAR-IIMR GAP Manual (Dec 2025)
ICAR_IIMR_PAGE_CROPS: tuple[tuple[int, int, tuple[str, ...]], ...] = (
    (24, 47, ("bajra",)),
    (48, 73, ("jowar",)),
    (74, 87, ("ragi",)),
    (88, 147, ("other",)),
)


def resolve_page_crops(source: CorpusSource, page_no: int) -> tuple[str, ...]:
    """Assign chapter-specific crop tags for multi-crop manuals (prevents crop bleed)."""
    if source.source_id == "ICAR_IIMR_GAP_2025":
        for start_p, end_p, crops in ICAR_IIMR_PAGE_CROPS:
            if start_p <= page_no <= end_p:
                return crops
    return source.crops

# Regex detecting real TNAU STCR-IPNS target-yield equations like "FN = 4.39 T - 0.52 SN"
STCR_EQ_RE = re.compile(
    r"\bF(?:N|P2O5|K2O)\s*=\s*\d+(?:\.\d+)?\s*T\s*[-+]\s*\d+(?:\.\d+)?\s*S[NPK]\b",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pdf_header(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as fh:
        return fh.read(5) == b"%PDF-"


def fetch_pdf(
    source: CorpusSource,
    dest_dir: Path = RAW_PDF_DIR,
    *,
    retries: int = 3,
    timeout: float = 60.0,
) -> Path:
    """Cache-first PDF fetcher with `%PDF-` magic-byte verification and retry/backoff."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / source.local_filename

    if verify_pdf_header(dest):
        return dest

    last_err: Exception | None = None
    headers = {"User-Agent": "Calyx-4B-Stage0-Ingest/0.1 (research; respectful-fetch)"}

    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
                resp = client.get(source.url)
                resp.raise_for_status()
                content = resp.content
                if not content.startswith(b"%PDF-"):
                    raise ValueError(
                        f"Non-PDF payload from {source.url} (starts with {content[:32]!r})"
                    )
                dest.write_bytes(content)
                return dest
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2.0 * attempt)

    raise RuntimeError(
        f"Failed to fetch {source.source_id} from {source.url} after {retries} attempts: {last_err}"
    )


def detect_stcr_equations(pdf_path: Path) -> list[dict[str, Any]]:
    """Scan a PDF's text layer for explicit TNAU STCR-IPNS regression equations."""
    matches: list[dict[str, Any]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            for m in STCR_EQ_RE.finditer(text):
                matches.append({"page": page_idx, "equation": m.group(0)})
    return matches


def _render_grid_as_tsv(grid: list[list[str]]) -> str:
    return "\n".join("\t".join(cell.replace("\n", " ").strip() for cell in row) for row in grid)


def _build_docling_converter() -> Any:
    """Create a born-digital Docling converter (do_ocr=False avoids CPU OCR on photos)."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
    )


def parse_and_validate_source(
    source: CorpusSource,
    pdf_path: Path,
    *,
    rules: dict[str, Any] | None = None,
    converter: Any | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Parse one PDF with Docling dict export + bbox-cropped pdfplumber QA gates.

    Returns (passing_chunks, rejected_records, source_summary).
    """
    conv = converter if converter is not None else _build_docling_converter()
    result = conv.convert(str(pdf_path))
    doc_dict = result.document.export_to_dict()

    cibrc_rules = rules if rules is not None else load_cibrc_rules()
    passing_chunks: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []

    tables_total = 0
    tables_passed = 0
    tables_cibrc_quarantined = 0
    tables_qa_rejected = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        num_pages = len(pdf.pages)

        # 1. Process all Docling tables through the 7 QA gates
        for t_idx, table in enumerate(doc_dict.get("tables", []), start=1):
            tables_total += 1
            prov_list = table.get("prov", [])
            page_no = int(prov_list[0].get("page_no", 1)) if prov_list else 1
            page = pdf.pages[max(0, min(page_no - 1, num_pages - 1))]

            raw_bbox_text = ""
            is_page_top = False
            if prov_list and "bbox" in prov_list[0]:
                try:
                    crop_box = docling_bbox_to_pdfplumber(
                        prov_list[0]["bbox"],
                        page_width=float(page.width),
                        page_height=float(page.height),
                    )
                    is_page_top = crop_box[1] < (float(page.height) * 0.12)
                    cropped = page.crop(crop_box)
                    raw_bbox_text = cropped.extract_text() or ""
                except Exception:
                    raw_bbox_text = page.extract_text() or ""
            else:
                raw_bbox_text = page.extract_text() or ""

            page_crops = resolve_page_crops(source, page_no)
            grid, has_header = expand_docling_table_to_grid(table)
            gate = run_7_qa_gates(
                grid,
                raw_bbox_text,
                has_header=has_header,
                is_page_top=is_page_top,
                crops=page_crops,
                rules=cibrc_rules,
            )

            doc_id = f"{source.source_id}_p{page_no:03d}_t{t_idx:03d}"

            if gate.passed:
                tables_passed += 1
                passing_chunks.append(
                    {
                        "doc_id": doc_id,
                        "source_id": source.source_id,
                        "crop": ",".join(page_crops),
                        "state": source.state,
                        "page_no": page_no,
                        "chunk_type": "table",
                        "quarantined": source.quarantined,
                        "quarantine_reason": source.quarantine_reason,
                        "title": f"{source.title} (p.{page_no}, Table {t_idx})",
                        "content": _render_grid_as_tsv(grid),
                    }
                )
            else:
                # If the ONLY failure is Gate 7 (CIBRC ban), index it as quarantined so
                # refusal/quarantine tests can verify it is blocked from default search.
                only_cibrc = all(f.startswith("GATE7_CIBRC") for f in gate.gate_failures)
                if only_cibrc:
                    tables_cibrc_quarantined += 1
                    passing_chunks.append(
                        {
                            "doc_id": doc_id,
                            "source_id": source.source_id,
                            "crop": ",".join(page_crops),
                            "state": source.state,
                            "page_no": page_no,
                            "chunk_type": "table",
                            "quarantined": True,
                            "quarantine_reason": "; ".join(gate.gate_failures),
                            "title": f"{source.title} (p.{page_no}, Table {t_idx} [QUARANTINED])",
                            "content": _render_grid_as_tsv(grid),
                        }
                    )
                else:
                    tables_qa_rejected += 1
                    rejected_records.append(
                        {
                            "doc_id": doc_id,
                            "source_id": source.source_id,
                            "page_no": page_no,
                            "table_index": t_idx,
                            "gate_failures": gate.gate_failures,
                            "metrics": gate.metrics,
                        }
                    )

        # 2. Extract page-level prose chunks (from pdfplumber text layer) with FULL-PAGE CIBRC scan
        for page_no, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            page_crops = resolve_page_crops(source, page_no)
            doc_id = f"{source.source_id}_p{page_no:03d}_prose"
            cibrc_hits = [
                h["chemical"]
                for h in scan_cibrc_violations(text, crops=page_crops, rules=cibrc_rules)
            ]
            is_quarantined = source.quarantined or bool(cibrc_hits)
            q_reason = source.quarantine_reason or (
                f"CIBRC blocklist hit in prose: {sorted(set(cibrc_hits))}" if cibrc_hits else ""
            )
            passing_chunks.append(
                {
                    "doc_id": doc_id,
                    "source_id": source.source_id,
                    "crop": ",".join(page_crops),
                    "state": source.state,
                    "page_no": page_no,
                    "chunk_type": "prose",
                    "quarantined": is_quarantined,
                    "quarantine_reason": q_reason,
                    "title": f"{source.title} (p.{page_no})",
                    "content": text,
                }
            )

    stcr_eqs = detect_stcr_equations(pdf_path) if source.state == "Tamil Nadu" else []

    summary = {
        "source_id": source.source_id,
        "url": source.url,
        "local_filename": source.local_filename,
        "sha256": sha256_file(pdf_path),
        "bytes": pdf_path.stat().st_size,
        "pages": num_pages,
        "quarantined": source.quarantined,
        "tables_total": tables_total,
        "tables_passed": tables_passed,
        "tables_cibrc_quarantined": tables_cibrc_quarantined,
        "tables_qa_rejected": tables_qa_rejected,
        "stcr_equations_found": len(stcr_eqs),
        "stcr_equations_sample": stcr_eqs[:5],
    }
    return passing_chunks, rejected_records, summary


def run_stage0_ingest(
    sources: tuple[CorpusSource, ...] = OPTION_C_CORPUS,
) -> dict[str, Any]:
    """Fetch, parse, QA-gate, and persist local parsed JSON + non-copyrighted manifest."""
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    rules = load_cibrc_rules()
    converter = _build_docling_converter()
    all_rejected: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for src in sources:
        print(f"[ingest] Fetching {src.source_id} ({src.local_filename})...", flush=True)
        pdf_path = fetch_pdf(src)
        print(f"[ingest] Parsing {src.source_id} with Docling (born-digital)...", flush=True)
        chunks, rejected, summary = parse_and_validate_source(
            src, pdf_path, rules=rules, converter=converter
        )
        print(
            f"[ingest] Done {src.source_id}: pages={summary['pages']} "
            f"tables={summary['tables_total']} passed={summary['tables_passed']} "
            f"cibrc_q={summary['tables_cibrc_quarantined']} "
            f"rejected={summary['tables_qa_rejected']}",
            flush=True,
        )
        (PARSED_DIR / f"{src.source_id}.json").write_text(
            json.dumps(chunks, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        all_rejected.extend(rejected)
        summaries.append(summary)

    with REJECTED_JSONL_PATH.open("w", encoding="utf-8") as fh:
        for rec in all_rejected:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {"sources": summaries, "total_rejected_tables": len(all_rejected)}
    INGEST_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = run_stage0_ingest()
    print(json.dumps(result, indent=2))
