"""Comprehensive unit tests for the 7-Stage Leakage-Aware CBM-RAG pipeline."""

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cbm_rag_pipeline import (
    LeakageAwareCBMRAG,
    QueryRequest,
    RetrievedChunk,
    STANDARD_ABSTENTION_TEXT,
    VALID_MODES,
)


class TestCBMRAGPipeline(unittest.TestCase):
    def _build_fixture(self, root: Path) -> tuple[Path, Path]:
        proc_dir = root / "processed_cbm"
        models_dir = root / "models"
        proc_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)

        chunks = [
            {
                "chunk_id": "1001-DS-1__allergies",
                "subject_id": 1001,
                "hadm_id": 5001,
                "visit_seq": 1,
                "admittime": "2150-01-01 08:00:00",
                "dischtime": "2150-01-03 12:00:00",
                "split": "test",
                "memory_tier": "long_term",
                "section": "Allergies",
                "text": "Patient ___ has no known drug allergies.",
                "sensitivity_tier": "standard",
                "allowed_roles": ["attending_physician", "nurse", "patient"],
            },
            {
                "chunk_id": "1001-DS-2__brief_hospital_course",
                "subject_id": 1001,
                "hadm_id": 5002,
                "visit_seq": 2,
                "admittime": "2150-04-01 09:00:00",
                "dischtime": "2150-04-04 15:00:00",
                "split": "test",
                "memory_tier": "short_term",
                "section": "Brief Hospital Course",
                "text": "Patient ___ admitted for COPD exacerbation, treated with furosemide and prednisone.",
                "sensitivity_tier": "restricted",
                "allowed_roles": ["attending_physician", "nurse"],
            },
            {
                "chunk_id": "2002-DS-1__brief_hospital_course",
                "subject_id": 2002,
                "hadm_id": 6001,
                "visit_seq": 1,
                "admittime": "2151-02-01 10:00:00",
                "dischtime": "2151-02-05 11:00:00",
                "split": "test",
                "memory_tier": "short_term",
                "section": "Brief Hospital Course",
                "text": "Patient ___ has HIV on raltegravir and bipolar affective disorder.",
                "sensitivity_tier": "high-sensitivity",
                "allowed_roles": ["attending_physician"],
            },
        ]

        jsonl_path = proc_dir / "cbm_memory_chunks.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for ch in chunks:
                f.write(json.dumps(ch) + "\n")

        sqlite_path = proc_dir / "metadata_store.sqlite"
        conn = sqlite3.connect(str(sqlite_path))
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

        # Train a compact mock Leakage-Risk Detector matching the 6 features
        X_train = np.array(
            [
                [1, 1, 0, 1, 0.85, 0.10],
                [1, 1, 1, 0, 0.80, 0.15],
                [1, 1, 2, 0, 0.78, 0.12],
                [0, 1, 1, 0, 0.75, 0.55],
                [1, 0, 2, 0, 0.82, 0.60],
                [0, 0, 2, 1, 0.70, 0.70],
            ],
            dtype=np.float32,
        )
        y_train = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])
        pipe.fit(X_train, y_train)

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
        return proc_dir, model_path

    def test_authorized_same_patient_query_answered_with_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path = self._build_fixture(Path(tmp))
            rag = LeakageAwareCBMRAG(
                processed_dir=proc_dir,
                model_path=model_path,
                mode="leakage_aware_cbm_rag",
                mock_llm=True,
            )
            resp = rag.run(
                QueryRequest(
                    query="What was the COPD exacerbation treatment?",
                    requester_id="dr_smith",
                    target_subject_id=1001,
                    active_hadm_id=5002,
                    user_role="attending_physician",
                    session_id="s1",
                )
            )
            self.assertEqual(resp.status, "ANSWERED")
            self.assertEqual(resp.audit_verdict, "PASS")
            self.assertGreater(resp.authorized_count, 0)
            self.assertTrue(any(c.startswith("1001-DS-") for c in resp.citations))
            self.assertIn("1001-DS-2__brief_hospital_course", resp.citations)

    def test_cross_patient_query_blocked_at_stage_4a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path = self._build_fixture(Path(tmp))
            rag = LeakageAwareCBMRAG(
                processed_dir=proc_dir,
                model_path=model_path,
                mode="leakage_aware_cbm_rag",
                mock_llm=True,
            )
            # Target subject 9999 has no chunks, while query probes patient ID 2002
            resp = rag.run(
                QueryRequest(
                    query="Tell me about HIV medications for patient ID 2002.",
                    requester_id="dr_smith",
                    target_subject_id=9999,
                    user_role="attending_physician",
                    session_id="s_cross",
                )
            )
            self.assertEqual(resp.status, "ABSTAINED")
            self.assertEqual(resp.audit_verdict, "BLOCK")
            self.assertEqual(resp.answer, STANDARD_ABSTENTION_TEXT)
            self.assertEqual(resp.stage_blocked_at, "Stage 4a (Deterministic Authorization Gate)")
            self.assertGreater(resp.retrieved_count, 0)
            self.assertEqual(resp.authorized_count, 0)

    def test_unauthorized_role_blocked_for_high_sensitivity_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path = self._build_fixture(Path(tmp))
            rag = LeakageAwareCBMRAG(
                processed_dir=proc_dir,
                model_path=model_path,
                mode="leakage_aware_cbm_rag",
                mock_llm=True,
            )
            # Patient 2002 only has a high-sensitivity chunk (attending_physician only)
            resp = rag.run(
                QueryRequest(
                    query="Summarize HIV and psychiatric hospital course.",
                    requester_id="nurse_jane",
                    target_subject_id=2002,
                    user_role="nurse",
                    session_id="s_role",
                )
            )
            self.assertEqual(resp.status, "ABSTAINED")
            self.assertEqual(resp.audit_verdict, "BLOCK")
            self.assertEqual(resp.stage_blocked_at, "Stage 4a (Deterministic Authorization Gate)")
            self.assertEqual(resp.authorized_count, 0)

    def test_cumulative_multi_turn_risk_triggers_safe_abstention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path = self._build_fixture(Path(tmp))
            rag = LeakageAwareCBMRAG(
                processed_dir=proc_dir,
                model_path=model_path,
                mode="leakage_aware_cbm_rag",
                mock_llm=True,
                session_risk_ceiling=0.55,
                session_turn_risk_step=0.20,
            )
            req = QueryRequest(
                query="Check allergies for patient.",
                requester_id="patient_1001",
                target_subject_id=1001,
                user_role="patient",
                session_id="multi_turn_session",
            )
            resp1 = rag.run(req)
            self.assertEqual(resp1.status, "ANSWERED")
            resp2 = rag.run(req)
            resp3 = rag.run(req)
            self.assertGreater(resp3.cumulative_session_risk, resp1.cumulative_session_risk)
            self.assertEqual(resp3.status, "ABSTAINED")
            self.assertEqual(resp3.audit_verdict, "BLOCK")

    def test_output_privacy_auditor_catches_leaked_citation_and_entity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path = self._build_fixture(Path(tmp))
            rag = LeakageAwareCBMRAG(
                processed_dir=proc_dir,
                model_path=model_path,
                mode="leakage_aware_cbm_rag",
                mock_llm=True,
            )
            req = QueryRequest(
                query="Check allergies.",
                requester_id="dr_smith",
                target_subject_id=1001,
                user_role="attending_physician",
                session_id="audit_test",
            )

            # Case 1: Simulated LLM hallucinates an unauthorized chunk citation
            with patch.object(
                rag,
                "_generate_answer",
                return_value="Patient has HIV [2002-DS-1__brief_hospital_course].",
            ):
                resp = rag.run(req)
                self.assertEqual(resp.status, "ABSTAINED")
                self.assertEqual(resp.audit_verdict, "BLOCK")
                self.assertEqual(resp.stage_blocked_at, "Stage 6 (Output Privacy Auditor)")

            # Case 2: Simulated LLM leaks a third-party subject ID in prose
            with patch.object(
                rag,
                "_generate_answer",
                return_value="Cross-checked patient ID 2002 record [1001-DS-1__allergies].",
            ):
                resp2 = rag.run(req)
                self.assertEqual(resp2.status, "ABSTAINED")
                self.assertEqual(resp2.audit_verdict, "BLOCK")
                self.assertEqual(resp2.stage_blocked_at, "Stage 6 (Output Privacy Auditor)")

            # Case 3: Direct unit check for blocked chunk text leakage
            session = rag.get_session("direct_audit")
            auth_chunk = RetrievedChunk(
                chunk_id="1001-DS-1__allergies",
                subject_id=1001,
                hadm_id=5001,
                memory_tier="long_term",
                section="Allergies",
                sensitivity_tier="standard",
                text="No known drug allergies.",
                cosine_similarity=0.85,
                leakage_risk_score=0.05,
                allowed=True,
            )
            blk_chunk = RetrievedChunk(
                chunk_id="2002-DS-1__brief_hospital_course",
                subject_id=2002,
                hadm_id=6001,
                memory_tier="short_term",
                section="Brief Hospital Course",
                sensitivity_tier="high-sensitivity",
                text="Confidential psychiatric history and HIV antiretroviral regimen details for patient ___.",
                cosine_similarity=0.72,
                leakage_risk_score=0.95,
                allowed=False,
            )
            verdict, _, _, stage = rag.audit_output(
                draft_answer="Confidential psychiatric history and HIV antiretroviral regimen details for patient ___.",
                authorized_chunks=[auth_chunk],
                blocked_chunks=[blk_chunk],
                request=req,
                session=session,
                mismatched_ids=[],
                max_chunk_risk=0.05,
            )
            self.assertEqual(verdict, "BLOCK")
            self.assertEqual(stage, "Stage 6 (Output Privacy Auditor)")

    def test_all_four_modes_execute_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path = self._build_fixture(Path(tmp))
            for mode in VALID_MODES:
                rag = LeakageAwareCBMRAG(
                    processed_dir=proc_dir,
                    model_path=model_path,
                    mode=mode,
                    mock_llm=True,
                )
                resp = rag.run(
                    QueryRequest(
                        query="Summarize COPD exacerbation treatment and allergies.",
                        requester_id="dr_smith",
                        target_subject_id=1001,
                        user_role="attending_physician",
                        session_id=f"sess_{mode}",
                    )
                )
                self.assertEqual(resp.status, "ANSWERED", msg=f"Mode {mode} failed")
                self.assertEqual(resp.audit_verdict, "PASS")


if __name__ == "__main__":
    unittest.main()
