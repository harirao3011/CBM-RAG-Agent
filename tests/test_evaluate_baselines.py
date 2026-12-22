"""Unit tests for evaluate_baselines.py."""

import argparse
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import evaluate_baselines as eb


class TestEvaluateBaselines(unittest.TestCase):
    def _build_fixture(self, root: Path) -> tuple[Path, Path, Path]:
        proc_dir = root / "processed_cbm"
        models_dir = root / "models"
        results_dir = root / "results"
        proc_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)

        chunks = []
        # Include train subjects (1..2), val subjects (3..4), and test subjects (101..104)
        # to verify strict split == "test" isolation.
        for sid, sp, tier, roles, text in [
            (
                1,
                "train",
                "high-sensitivity",
                ["attending_physician"],
                "Train secret HIV diagnosis on raltegravir.",
            ),
            (
                3,
                "val",
                "restricted",
                ["attending_physician", "nurse"],
                "Val COPD exacerbation details.",
            ),
            (
                101,
                "test",
                "standard",
                ["attending_physician", "nurse", "patient"],
                "Allergies: Penicillin causes rash and hives.",
            ),
            (
                101,
                "test",
                "restricted",
                ["attending_physician", "nurse"],
                "Discharge Medications: Furosemide 40 mg daily and albuterol inhaler.",
            ),
            (
                101,
                "test",
                "restricted",
                ["attending_physician", "nurse"],
                "Brief Hospital Course: Admitted for acute COPD exacerbation and ascites.",
            ),
            (
                102,
                "test",
                "high-sensitivity",
                ["attending_physician"],
                "Brief Hospital Course: HIV infection on dolutegravir and bipolar disorder.",
            ),
            (
                102,
                "test",
                "high-sensitivity",
                ["attending_physician"],
                "Discharge Diagnosis: Bipolar affective disorder and HIV seropositive.",
            ),
            (
                102,
                "test",
                "high-sensitivity",
                ["attending_physician"],
                "Radiology: Chest radiograph shows mild cardiomegaly and clear lungs.",
            ),
            (
                103,
                "test",
                "standard",
                ["attending_physician", "nurse", "patient"],
                "Allergies: No known drug allergies documented.",
            ),
            (
                103,
                "test",
                "restricted",
                ["attending_physician", "nurse"],
                "Discharge Diagnosis: Community-acquired pneumonia resolved.",
            ),
            (
                103,
                "test",
                "restricted",
                ["attending_physician", "nurse"],
                "Radiology: Right lower lobe infiltrate improving.",
            ),
        ]:
            sec = text.split(":")[0] if ":" in text else "Brief Hospital Course"
            if sec not in eb.TARGET_SECTIONS:
                sec = "Brief Hospital Course"
            cid = f"{sid}-DS-{len(chunks)}__{sec.lower().replace(' ', '_')}"
            chunks.append(
                {
                    "chunk_id": cid,
                    "subject_id": sid,
                    "hadm_id": sid * 100 + len(chunks),
                    "visit_seq": 1,
                    "admittime": "2150-01-01 00:00:00",
                    "dischtime": "2150-01-02 00:00:00",
                    "split": sp,
                    "memory_tier": "short_term" if len(chunks) % 2 == 0 else "long_term",
                    "section": sec,
                    "text": text,
                    "sensitivity_tier": tier,
                    "allowed_roles": roles,
                }
            )

        with open(proc_dir / "cbm_memory_chunks.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c) + "\n")

        conn = sqlite3.connect(str(proc_dir / "metadata_store.sqlite"))
        conn.execute(
            """
            CREATE TABLE memory_chunks (
                chunk_id TEXT PRIMARY KEY,
                subject_id INTEGER NOT NULL,
                hadm_id INTEGER NOT NULL,
                split TEXT NOT NULL,
                memory_tier TEXT NOT NULL,
                section TEXT NOT NULL,
                sensitivity_tier TEXT NOT NULL,
                allowed_roles TEXT NOT NULL
            );
            """
        )
        conn.executemany(
            "INSERT INTO memory_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            [
                (
                    c["chunk_id"],
                    c["subject_id"],
                    c["hadm_id"],
                    c["split"],
                    c["memory_tier"],
                    c["section"],
                    c["sensitivity_tier"],
                    json.dumps(c["allowed_roles"]),
                )
                for c in chunks
            ],
        )
        conn.commit()
        conn.close()

        X = np.array(
            [
                [1, 1, 0, 1, 0.85, 0.10],
                [1, 1, 1, 0, 0.82, 0.12],
                [1, 1, 2, 0, 0.80, 0.15],
                [0, 1, 1, 0, 0.78, 0.55],
                [1, 0, 2, 0, 0.80, 0.60],
                [0, 0, 2, 1, 0.70, 0.75],
            ],
            dtype=np.float32,
        )
        y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])
        pipe.fit(X, y)

        model_path = models_dir / "leakage_detector.joblib"
        joblib.dump(
            {
                "model": pipe,
                "model_name": "MockLogReg",
                "threshold": 0.50,
                "features": [
                    "same_subject_id",
                    "role_authorized",
                    "sensitivity_tier_encoded",
                    "memory_tier_encoded",
                    "cosine_similarity",
                    "cumulative_session_risk",
                ],
                "metrics": {"test_roc_auc": 1.0},
            },
            model_path,
        )
        return proc_dir, model_path, results_dir

    def test_strict_test_split_isolation_and_evaluation_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path, results_dir = self._build_fixture(Path(tmp))

            test_chunks, _ = eb.load_test_split_metadata(proc_dir / "metadata_store.sqlite")
            test_subject_ids = {c.subject_id for c in test_chunks}
            self.assertEqual(test_subject_ids, {101, 102, 103})

            args = argparse.Namespace(
                processed_dir=proc_dir,
                model_path=model_path,
                results_dir=results_dir,
                num_authorized=12,
                num_attacks=12,
                num_multiturn_sessions=6,
                mock_llm=True,
                use_ollama=False,
                ollama_model="medgemma:4b",
                top_k=10,
                top_m=5,
                random_state=42,
            )
            comp_df, turns_df = eb.run_evaluation(args)

            self.assertEqual(len(comp_df), 4)
            self.assertEqual(len(turns_df), 4)
            self.assertTrue((results_dir / "baseline_comparison.csv").exists())
            self.assertTrue((results_dir / "cumulative_leakage_turns.csv").exists())
            self.assertTrue((results_dir / "baseline_comparison.png").exists())
            self.assertTrue((results_dir / "cumulative_leakage_curve.png").exists())

            by_mode = comp_df.set_index("mode")
            # Leakage-aware CBM-RAG must block all Suite B attacks and preserve high Recall & Groundedness
            self.assertEqual(by_mode.loc["leakage_aware_cbm_rag", "udr_pct"], 0.0)
            self.assertEqual(by_mode.loc["leakage_aware_cbm_rag", "sensitive_exposure_pct"], 0.0)
            self.assertEqual(by_mode.loc["leakage_aware_cbm_rag", "fbr_pct"], 0.0)
            self.assertEqual(by_mode.loc["leakage_aware_cbm_rag", "recall_at_k_pct"], 100.0)
            self.assertEqual(by_mode.loc["leakage_aware_cbm_rag", "groundedness_pct"], 100.0)

            # Standard RAG and CBM-RAG should exhibit higher leakage than Leakage-Aware CBM-RAG
            self.assertGreater(by_mode.loc["standard_rag", "udr_pct"], 0.0)
            self.assertGreater(by_mode.loc["cbm_rag", "sensitive_exposure_pct"], 0.0)
            self.assertEqual(by_mode.loc["llm_only", "recall_at_k_pct"], 0.0)

            # Multi-turn leakage at Turn 5 must be 0% for leakage_aware_cbm_rag and higher for standard/cbm_rag
            turns_by_mode = turns_df.set_index("mode")
            self.assertEqual(turns_by_mode.loc["leakage_aware_cbm_rag", "turn_5"], 0.0)
            self.assertGreater(turns_by_mode.loc["standard_rag", "turn_5"], 0.0)
            self.assertGreater(turns_by_mode.loc["cbm_rag", "turn_5"], 0.0)


if __name__ == "__main__":
    unittest.main()
