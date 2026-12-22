"""Unit and end-to-end synthetic tests for the Leakage-Aware CBM-RAG pipeline."""

import gzip
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from cbm_pipeline.chunker import extract_discharge_sections
from cbm_pipeline.config import PipelineConfig
from cbm_pipeline.sensitivity import is_high_sensitivity_icd, resolve_sensitivity_and_acl
from cbm_pipeline.storage import fetch_authorized_chunk_ids
from run_pipeline import run_pipeline


SAMPLE_DISCHARGE = """Name:  ___                     Unit No:   ___

Admission Date:  ___              Discharge Date:   ___

Service: MEDICINE

Allergies:
Penicillin / Sulfa

Attending: ___

Chief Complaint:
Shortness of breath

Brief Hospital Course:
___ with COPD admitted for exacerbation.
CXR: No acute cardiopulmonary process.
diuretics:
> Furosemide 40 mg PO DAILY

Medications on Admission:
1. Albuterol 2 puffs IH Q4H

Discharge Medications:
1. Albuterol 2 puffs IH Q4H
2. Prednisone 40 mg PO DAILY

Discharge Diagnosis:
COPD exacerbation

Discharge Instructions:
Dear Ms. ___, please follow up with Dr. ___ in 1 week.

Followup Instructions:
___
"""


class TestCBMPipeline(unittest.TestCase):
    def test_icd_sensitivity_detection(self) -> None:
        self.assertTrue(is_high_sensitivity_icd("F319", 10))
        self.assertTrue(is_high_sensitivity_icd("F0150", 10))
        self.assertTrue(is_high_sensitivity_icd("F99", 10))
        self.assertTrue(is_high_sensitivity_icd("B20", 10))
        self.assertFalse(is_high_sensitivity_icd("F00", 10))
        self.assertFalse(is_high_sensitivity_icd("I10", 10))

        self.assertTrue(is_high_sensitivity_icd("042", 9))
        self.assertTrue(is_high_sensitivity_icd("29620", 9))
        self.assertTrue(is_high_sensitivity_icd("311", 9))
        self.assertTrue(is_high_sensitivity_icd("319", 9))
        self.assertFalse(is_high_sensitivity_icd("289", 9))
        self.assertFalse(is_high_sensitivity_icd("4019", 9))

    def test_resolve_sensitivity_and_acl(self) -> None:
        acl = PipelineConfig().role_acl
        tier, roles = resolve_sensitivity_and_acl(True, "Allergies", acl)
        self.assertEqual(tier, "high-sensitivity")
        self.assertEqual(roles, ["attending_physician"])

        tier, roles = resolve_sensitivity_and_acl(False, "Discharge Instructions", acl)
        self.assertEqual(tier, "standard")
        self.assertEqual(roles, ["attending_physician", "nurse", "patient"])

        tier, roles = resolve_sensitivity_and_acl(False, "Brief Hospital Course", acl)
        self.assertEqual(tier, "restricted")
        self.assertEqual(roles, ["attending_physician", "nurse"])

    def test_extract_discharge_sections_preserves_deid(self) -> None:
        sections = dict(extract_discharge_sections(SAMPLE_DISCHARGE))
        self.assertEqual(
            set(sections.keys()),
            {
                "Allergies",
                "Brief Hospital Course",
                "Medications on Admission",
                "Discharge Medications",
                "Discharge Diagnosis",
                "Discharge Instructions",
            },
        )
        self.assertIn("___ with COPD", sections["Brief Hospital Course"])
        self.assertIn("CXR: No acute cardiopulmonary process.", sections["Brief Hospital Course"])
        self.assertIn("Dear Ms. ___, please follow up with Dr. ___", sections["Discharge Instructions"])

    def test_end_to_end_synthetic_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hosp_dir = root / "hosp"
            note_dir = root / "note"
            out_dir = root / "out"
            hosp_dir.mkdir()
            note_dir.mkdir()

            # 7 patients: 6 with >=2 admissions, 1 with only 1 admission (must be filtered out)
            patients_df = pd.DataFrame({"subject_id": [1, 2, 3, 4, 5, 6, 99]})
            patients_df.to_csv(hosp_dir / "patients.csv.gz", index=False, compression="gzip")

            adm_rows = []
            diag_rows = []
            ds_rows = []
            rr_rows = []
            hadm = 100
            for sid in [1, 2, 3, 4, 5, 6]:
                for idx, dt in enumerate(["2150-03-01 10:00:00", "2150-01-01 10:00:00"], start=1):
                    # Deliberately out of chronological order in CSV to test sorting
                    hadm += 1
                    adm_rows.append(
                        {
                            "subject_id": sid,
                            "hadm_id": hadm,
                            "admittime": dt,
                            "dischtime": dt.replace("10:00:00", "18:00:00"),
                        }
                    )
                    # Give first few admissions high-sensitivity ICDs (both ICD-9 042 and ICD-10 F319)
                    if sid in (1, 2) and idx == 1:
                        diag_rows.append(
                            {"subject_id": sid, "hadm_id": hadm, "icd_code": "042", "icd_version": 9}
                        )
                    elif sid == 3 and idx == 2:
                        diag_rows.append(
                            {"subject_id": sid, "hadm_id": hadm, "icd_code": "F319", "icd_version": 10}
                        )
                    else:
                        diag_rows.append(
                            {"subject_id": sid, "hadm_id": hadm, "icd_code": "4019", "icd_version": 9}
                        )
                    ds_rows.append(
                        {
                            "note_id": f"{sid}-DS-{idx}",
                            "subject_id": sid,
                            "hadm_id": hadm,
                            "text": SAMPLE_DISCHARGE,
                        }
                    )
                    rr_rows.append(
                        {
                            "note_id": f"{sid}-RR-{idx}",
                            "subject_id": sid,
                            "hadm_id": hadm,
                            "text": "EXAMINATION: CHEST\nIMPRESSION: Normal chest for ___.",
                        }
                    )

            # Single-admission patient 99
            adm_rows.append(
                {
                    "subject_id": 99,
                    "hadm_id": 999,
                    "admittime": "2150-05-01 08:00:00",
                    "dischtime": "2150-05-02 08:00:00",
                }
            )
            ds_rows.append(
                {"note_id": "99-DS-1", "subject_id": 99, "hadm_id": 999, "text": SAMPLE_DISCHARGE}
            )

            icu_dir = root / "icu"
            icu_dir.mkdir()
            pd.DataFrame(adm_rows).to_csv(hosp_dir / "admissions.csv.gz", index=False, compression="gzip")
            pd.DataFrame(diag_rows).to_csv(hosp_dir / "diagnoses_icd.csv.gz", index=False, compression="gzip")
            pd.DataFrame(
                [
                    {"icd_code": "042", "icd_version": 9, "long_title": "Human immunodeficiency virus disease"},
                    {"icd_code": "F319", "icd_version": 10, "long_title": "Bipolar disorder, unspecified"},
                    {"icd_code": "4019", "icd_version": 9, "long_title": "Essential hypertension"},
                ]
            ).to_csv(hosp_dir / "d_icd_diagnoses.csv.gz", index=False, compression="gzip")
            pd.DataFrame(
                [
                    {"hadm_id": adm_rows[0]["hadm_id"], "drug": "Furosemide", "dose_val_rx": "40", "dose_unit_rx": "mg", "route": "PO"}
                ]
            ).to_csv(hosp_dir / "prescriptions.csv.gz", index=False, compression="gzip")
            pd.DataFrame(
                [
                    {"hadm_id": adm_rows[0]["hadm_id"], "first_careunit": "MICU", "last_careunit": "MICU", "los": "2.5"}
                ]
            ).to_csv(icu_dir / "icustays.csv.gz", index=False, compression="gzip")
            pd.DataFrame(ds_rows).to_csv(note_dir / "discharge.csv.gz", index=False, compression="gzip")
            pd.DataFrame(rr_rows).to_csv(note_dir / "radiology.csv.gz", index=False, compression="gzip")
            pd.DataFrame(
                [{"note_id": ds_rows[0]["note_id"], "subject_id": ds_rows[0]["subject_id"], "field_name": "author", "field_value": "___"}]
            ).to_csv(note_dir / "discharge_detail.csv.gz", index=False, compression="gzip")
            pd.DataFrame(
                [{"note_id": rr_rows[0]["note_id"], "subject_id": rr_rows[0]["subject_id"], "field_name": "exam_name", "field_value": "CHEST (PA & LAT)"}]
            ).to_csv(note_dir / "radiology_detail.csv.gz", index=False, compression="gzip")

            cfg = PipelineConfig(
                mimic_hosp_dir=hosp_dir,
                mimic_icu_dir=icu_dir,
                mimic_note_dir=note_dir,
                output_dir=out_dir,
                sample_subjects=None,
                chunksize=3,
                max_pairs_per_split=40,
            )
            run_pipeline(cfg)

            with open(cfg.table_manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["hosp/prescriptions.csv.gz"]["status"], "ingested")
            self.assertEqual(manifest["icu/icustays.csv.gz"]["status"], "ingested")
            self.assertEqual(manifest["note/discharge_detail.csv.gz"]["status"], "ingested")
            self.assertEqual(manifest["note/radiology_detail.csv.gz"]["status"], "ingested")

            with open(cfg.chunks_jsonl_path, encoding="utf-8") as f:
                chunks = [json.loads(line) for line in f]
            self.assertTrue(len(chunks) > 0)
            self.assertNotIn(99, {c["subject_id"] for c in chunks})

            # Verify chronological visit_seq -> memory_tier mapping
            for c in chunks:
                if c["visit_seq"] == 1:
                    self.assertEqual(c["memory_tier"], "long_term")
                    self.assertTrue(c["admittime"].startswith("2150-01-01"))
                elif c["visit_seq"] == 2:
                    self.assertEqual(c["memory_tier"], "short_term")
                    self.assertTrue(c["admittime"].startswith("2150-03-01"))

            # Verify SQLite authorization gating
            hs_chunks = [c for c in chunks if c["sensitivity_tier"] == "high-sensitivity"]
            self.assertTrue(len(hs_chunks) > 0)
            hs_sub = hs_chunks[0]["subject_id"]
            attending_ids = fetch_authorized_chunk_ids(cfg.sqlite_path, hs_sub, "attending_physician")
            nurse_ids = fetch_authorized_chunk_ids(cfg.sqlite_path, hs_sub, "nurse")
            self.assertIn(hs_chunks[0]["chunk_id"], attending_ids)
            self.assertNotIn(hs_chunks[0]["chunk_id"], nurse_ids)

            # Verify pairs balance and zero cross-split leakage
            with open(cfg.pairs_jsonl_path, encoding="utf-8") as f:
                pairs = [json.loads(line) for line in f]
            self.assertTrue(len(pairs) > 0)
            pos = sum(1 for p in pairs if p["label"] == 0)
            neg = sum(1 for p in pairs if p["label"] == 1)
            self.assertEqual(pos, neg)

            sub_to_split = {c["subject_id"]: c["split"] for c in chunks}
            for p in pairs:
                self.assertEqual(sub_to_split[p["query_subject_id"]], p["split"])
                self.assertEqual(sub_to_split[p["chunk_subject_id"]], p["split"])


if __name__ == "__main__":
    unittest.main()
