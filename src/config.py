"""Central configuration and Option C corpus manifest.

Working name is isolated here (`PROJECT_NAME`) so final rebranding is a 1-line edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_NAME = "Calyx-4B"
PROJECT_VERSION = "0.1.0"

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATA_LOCAL_DIR = REPO_ROOT / "data_local"
RAW_PDF_DIR = DATA_LOCAL_DIR / "raw_pdfs"
PARSED_DIR = DATA_LOCAL_DIR / "parsed"
SQLITE_DB_PATH = DATA_LOCAL_DIR / "pop.sqlite"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
REJECTED_JSONL_PATH = ARTIFACTS_DIR / "rejected.jsonl"
INGEST_MANIFEST_PATH = ARTIFACTS_DIR / "ingest_manifest.json"

CIBRC_RULES_PATH = DATA_DIR / "cibrc_rules_2026_10.json"
ALIASES_PATH = DATA_DIR / "aliases_trilingual.json"


@dataclass(frozen=True)
class CorpusSource:
    source_id: str
    title: str
    url: str
    local_filename: str
    crops: tuple[str, ...]
    state: str
    vintage: str
    quarantined: bool = False
    quarantine_reason: str = ""


OPTION_C_CORPUS: tuple[CorpusSource, ...] = (
    CorpusSource(
        source_id="ICAR_IIMR_GAP_2025",
        title="ICAR-IIMR Good Agricultural Practices Manual (Millets, Dec 2025)",
        url="https://www.millets.res.in/pub/2026/GAP-English.pdf",
        local_filename="GAP-English.pdf",
        crops=("ragi", "bajra", "jowar"),
        state="Pan-India",
        vintage="2025-12",
    ),
    CorpusSource(
        source_id="TNAU_CPG_RICE_2019",
        title="TNAU / TN Dept. of Agriculture Crop Production Guide — Rice",
        url="https://tnagriculture.in/dashboard/CPG/01_Rice.pdf",
        local_filename="01_Rice.pdf",
        crops=("rice",),
        state="Tamil Nadu",
        vintage="2018-2019",
    ),
    CorpusSource(
        source_id="TNAU_CPG_COTTON_2019",
        title="TNAU / TN Dept. of Agriculture Crop Production Guide — Cotton",
        url="https://tnagriculture.in/dashboard/CPG/06_Cotton.pdf",
        local_filename="06_Cotton.pdf",
        crops=("cotton",),
        state="Tamil Nadu",
        vintage="2018-2019",
    ),
    CorpusSource(
        source_id="TNAU_CPG_MAIZE_QUARANTINED",
        title="TNAU / TN Dept. of Agriculture Crop Production Guide — Maize (QUARANTINED)",
        url="https://tnagriculture.in/dashboard/CPG/02_%20Maize.pdf",
        local_filename="02_Maize.pdf",
        crops=("maize",),
        state="Tamil Nadu",
        vintage="2018-2019",
        quarantined=True,
        quarantine_reason=(
            "Contains discontinued Monocrotophos 36 WSC/SL seed-pelleting recommendation "
            "(S.O. 4294(E)). Quarantined for banned-pesticide refusal tests ONLY."
        ),
    ),
)
