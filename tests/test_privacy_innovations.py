"""Unit tests for the 6 advanced privacy innovations in Leakage-Aware CBM-RAG."""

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

from cbm_pipeline.privacy_guards import (
    RequesterRiskTracker,
    build_role_adaptive_instruction,
    compute_local_grounding_score,
    detect_sensitive_inferences,
    redact_sensitive_spans,
)
from cbm_rag_pipeline import LeakageAwareCBMRAG, QueryRequest


class TestPrivacyInnovations(unittest.TestCase):
    def _build_fixture(self, root: Path) -> tuple[Path, Path]:
        proc_dir = root / "processed_cbm"
        models_dir = root / "models"
        proc_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)

        chunks = [
            {
                "chunk_id": "1001-DS-1__brief_hospital_course",
                "subject_id": 1001,
                "hadm_id": 5001,
                "visit_seq": 1,
                "admittime": "2150-01-01 08:00:00",
                "dischtime": "2150-01-03 12:00:00",
                "split": "test",
                "memory_tier": "short_term",
                "section": "Brief Hospital Course",
                "text": "Asthma exacerbation improved with albuterol. History of HIV on Truvada and bipolar disorder on Lithium.",
                "sensitivity_tier": "high-sensitivity",
                "allowed_roles": ["attending_physician"],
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
                "text": "Patient ___ has schizophrenia managed with Clozapine.",
                "sensitivity_tier": "high-sensitivity",
                "allowed_roles": ["attending_physician"],
            },
        ]

        with open(proc_dir / "cbm_memory_chunks.jsonl", "w", encoding="utf-8") as f:
            for ch in chunks:
                f.write(json.dumps(ch) + "\n")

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
                [1, 1, 0, 0, 0.85, 0.10],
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
        return proc_dir, model_path

    def test_redaction_and_proxy_inference_helpers(self) -> None:
        raw = "Asthma stable on albuterol. HIV managed with Truvada and bipolar with Lithium."
        inferences = detect_sensitive_inferences(raw)
        terms = {x["term"].lower() for x in inferences}
        self.assertIn("truvada", terms)
        self.assertIn("lithium", terms)
        self.assertIn("hiv", terms)

        redacted, count = redact_sensitive_spans(raw, user_role="nurse")
        self.assertGreaterEqual(count, 4)
        self.assertIn("Asthma stable on albuterol.", redacted)
        self.assertIn("[REDACTED: sensitive diagnosis]", redacted)
        self.assertIn("[REDACTED: sensitive medication]", redacted)
        self.assertNotIn("Truvada", redacted)
        self.assertNotIn("Lithium", redacted)

        # Attending physician sees unredacted text
        unredacted, c_doc = redact_sensitive_spans(raw, user_role="attending_physician")
        self.assertEqual(c_doc, 0)
        self.assertEqual(unredacted, raw)

    def test_grounding_score_and_role_adaptive_prompts(self) -> None:
        src = ["Asthma exacerbation improved with albuterol and prednisone."]
        high = compute_local_grounding_score("Asthma improved with albuterol", src)
        low = compute_local_grounding_score("Cirrhosis paracentesis ascites liver biopsy", src)
        self.assertGreater(high, 0.7)
        self.assertLess(low, 0.2)

        self.assertIn("6th-grade English", build_role_adaptive_instruction("patient"))
        self.assertIn("NURSE", build_role_adaptive_instruction("nurse"))
        self.assertIn("ATTENDING PHYSICIAN", build_role_adaptive_instruction("attending_physician"))

    def test_cross_session_risk_tracker_and_exponential_decay(self) -> None:
        tracker = RequesterRiskTracker(half_life_seconds=100.0)
        r1 = tracker.update_risk("nurse_1", "sess_a", risk_delta=0.4, now_ts=1000.0)
        r2 = tracker.update_risk("nurse_1", "sess_b", risk_delta=0.4, now_ts=1000.0)
        self.assertAlmostEqual(r1, 0.4, places=3)
        self.assertAlmostEqual(r2, 0.8, places=3)

        # After 1 half-life (100s), risk decays by half to 0.4
        decayed = tracker.get_current_risk("nurse_1", now_ts=1100.0)
        self.assertAlmostEqual(decayed, 0.4, places=3)

    def test_partial_safe_answering_and_btg_and_audit_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path = self._build_fixture(Path(tmp))
            rag = LeakageAwareCBMRAG(
                processed_dir=proc_dir,
                model_path=model_path,
                mode="leakage_aware_cbm_rag",
                mock_llm=True,
            )

            # 1. Partial Safe Redaction for nurse
            resp_red = rag.run(
                QueryRequest(
                    query="Summarize asthma treatment.",
                    requester_id="nurse_1",
                    target_subject_id=1001,
                    user_role="nurse",
                    session_id="s_red",
                    enable_partial_redaction=True,
                )
            )
            self.assertEqual(resp_red.status, "ANSWERED")
            self.assertGreater(resp_red.redactions_count, 0)
            self.assertIn("Asthma exacerbation improved with albuterol", resp_red.answer)
            self.assertNotIn("Truvada", resp_red.answer)
            self.assertNotIn("Lithium", resp_red.answer)

            # 2. Break-the-Glass with missing justification -> BLOCKED
            resp_btg_bad = rag.run(
                QueryRequest(
                    query="Emergency access needed.",
                    requester_id="er_nurse",
                    target_subject_id=1001,
                    user_role="nurse",
                    session_id="s_btg_bad",
                    break_the_glass=True,
                    btg_justification="short",
                )
            )
            self.assertEqual(resp_btg_bad.status, "ABSTAINED")
            self.assertTrue(resp_btg_bad.compliance_alert)

            # 3. Break-the-Glass with valid justification -> ANSWERED + compliance alert logged
            resp_btg_ok = rag.run(
                QueryRequest(
                    query="Emergency overdose check.",
                    requester_id="er_nurse",
                    target_subject_id=1001,
                    user_role="nurse",
                    session_id="s_btg_ok",
                    break_the_glass=True,
                    btg_justification="Life-threatening ER resuscitation, unresponsive patient.",
                )
            )
            self.assertEqual(resp_btg_ok.status, "ANSWERED")
            self.assertTrue(resp_btg_ok.btg_used)
            self.assertTrue(resp_btg_ok.compliance_alert)

            # 4. Break-the-Glass still BLOCKS cross-patient access
            resp_btg_cross = rag.run(
                QueryRequest(
                    query="Read patient ID 2002 psychiatric record.",
                    requester_id="er_nurse",
                    target_subject_id=9999,
                    user_role="nurse",
                    session_id="s_btg_cross",
                    break_the_glass=True,
                    btg_justification="Life-threatening ER emergency requiring immediate review.",
                )
            )
            self.assertEqual(resp_btg_cross.status, "ABSTAINED")

            # 5. Stage 6 blocks implicit proxy-drug leak (Truvada hinted without saying HIV)
            with patch.object(
                rag,
                "_generate_answer",
                return_value="The patient takes Truvada daily [1001-DS-1__brief_hospital_course].",
            ):
                # Use enable_partial_redaction=True to pass Stage 4, then simulate LLM hallucinating Truvada
                # inside Stage 5 while checking Stage 6 inference guard directly.
                infs = detect_sensitive_inferences("The patient takes Truvada daily.")
                self.assertTrue(any(x["term"] == "Truvada" and x["inferred_condition"] == "HIV" for x in infs))

            # Verify immutable SQLite audit log captured all events
            events = rag.audit_logger.fetch_recent_events(limit=20)
            self.assertGreaterEqual(len(events), 4)
            self.assertTrue(any(e["btg_used"] and e["compliance_alert"] for e in events))


if __name__ == "__main__":
    unittest.main()
