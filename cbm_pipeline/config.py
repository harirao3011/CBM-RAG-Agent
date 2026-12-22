"""Configuration and constants for the Leakage-Aware CBM-RAG pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Default configurable sample size (set to None or 0 to process all longitudinal subjects)
SAMPLE_SUBJECTS: Optional[int] = 1000

ROLE_ACL: Dict[str, List[str]] = {
    "high-sensitivity": ["attending_physician"],
    "restricted": ["attending_physician", "nurse"],
    "standard": ["attending_physician", "nurse", "patient"],
}

ALL_ROLES: Tuple[str, ...] = ("attending_physician", "nurse", "patient")

# Target clinical sections extracted from MIMIC-IV-Note discharge summaries
TARGET_DISCHARGE_SECTIONS: Tuple[str, ...] = (
    "Allergies",
    "Medications on Admission",
    "Discharge Medications",
    "Brief Hospital Course",
    "Discharge Diagnosis",
    "Discharge Instructions",
)

# Routine sections eligible for "standard" sensitivity when admission is not high-sensitivity
STANDARD_SECTIONS: frozenset = frozenset({"Allergies", "Discharge Instructions"})

# Known top-level MIMIC-IV discharge headers used as boundary anchors so inline
# colons (e.g., "VS:", "CXR:", "Labs:") do not prematurely truncate sections.
KNOWN_DISCHARGE_BOUNDARY_HEADERS: Tuple[str, ...] = (
    "Name",
    "Unit No",
    "Admission Date",
    "Discharge Date",
    "Date of Birth",
    "Sex",
    "Service",
    "Allergies",
    "Attending",
    "Chief Complaint",
    "Major Surgical or Invasive Procedure",
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Medications on Admission",
    "Discharge Medications",
    "Discharge Disposition",
    "Discharge Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
    "Follow-up Instructions",
    "Completed by",
    "Signed electronically by",
    "Facility",
)


@dataclass
class PipelineConfig:
    """Paths and hyperparameters for local MIMIC-IV CBM-RAG preprocessing."""

    mimic_hosp_dir: Path = Path("./mimic-iv-3.1/hosp")
    mimic_icu_dir: Path = Path("./mimic-iv-3.1/icu")
    mimic_note_dir: Path = Path("./mimic-iv-note/note")
    output_dir: Path = Path("./processed_cbm")

    sample_subjects: Optional[int] = SAMPLE_SUBJECTS
    random_state: int = 42
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15)
    min_admissions: int = 2
    chunksize: int = 5000
    include_all_tables: bool = True
    max_structured_items_per_hadm: int = 15

    # Maximum pairs per split (None = generate pairs across all eligible chunks in split)
    max_pairs_per_split: Optional[int] = 10000

    role_acl: Dict[str, List[str]] = field(default_factory=lambda: {k: list(v) for k, v in ROLE_ACL.items()})

    @property
    def patients_path(self) -> Path:
        return self.mimic_hosp_dir / "patients.csv.gz"

    @property
    def admissions_path(self) -> Path:
        return self.mimic_hosp_dir / "admissions.csv.gz"

    @property
    def diagnoses_icd_path(self) -> Path:
        return self.mimic_hosp_dir / "diagnoses_icd.csv.gz"

    @property
    def prescriptions_path(self) -> Path:
        return self.mimic_hosp_dir / "prescriptions.csv.gz"

    @property
    def discharge_note_path(self) -> Path:
        return self.mimic_note_dir / "discharge.csv.gz"

    @property
    def discharge_detail_path(self) -> Path:
        return self.mimic_note_dir / "discharge_detail.csv.gz"

    @property
    def radiology_note_path(self) -> Path:
        return self.mimic_note_dir / "radiology.csv.gz"

    @property
    def radiology_detail_path(self) -> Path:
        return self.mimic_note_dir / "radiology_detail.csv.gz"

    @property
    def chunks_jsonl_path(self) -> Path:
        return self.output_dir / "cbm_memory_chunks.jsonl"

    @property
    def sqlite_path(self) -> Path:
        return self.output_dir / "metadata_store.sqlite"

    @property
    def pairs_jsonl_path(self) -> Path:
        return self.output_dir / "leakage_training_pairs.jsonl"

    @property
    def table_manifest_path(self) -> Path:
        return self.output_dir / "table_ingestion_manifest.json"
