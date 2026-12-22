"""Unit tests for the FastAPI demo backend (app/main.py)."""

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.main import app


class TestFastAPIApp(unittest.TestCase):
    def _build_fixture(self, root: Path) -> tuple[Path, Path]:
        proc_dir = root / "processed_cbm"
        models_dir = root / "models"
        proc_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)

        chunks = [
            {
                "chunk_id": "1-DS-1__allergies",
                "subject_id": 1,
                "hadm_id": 100,
                "visit_seq": 1,
                "admittime": "2149-01-01 00:00:00",
                "dischtime": "2149-01-02 00:00:00",
                "split": "train",
                "memory_tier": "short_term",
                "section": "Allergies",
                "text": "Train record should never appear in demo scenarios.",
                "sensitivity_tier": "standard",
                "allowed_roles": ["attending_physician", "nurse", "patient"],
            },
            {
                "chunk_id": "1001-DS-1__allergies",
                "subject_id": 1001,
                "hadm_id": 5001,
                "visit_seq": 1,
                "admittime": "2150-01-01 08:00:00",
                "dischtime": "2150-01-03 12:00:00",
                "split": "test",
                "memory_tier": "short_term",
                "section": "Allergies",
                "text": "Patient ___ has no known drug allergies. Taking lisinopril.",
                "sensitivity_tier": "standard",
                "allowed_roles": ["attending_physician", "nurse", "patient"],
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

        X_train = np.array(
            [
                [1, 1, 0, 0, 0.85, 0.10],
                [1, 1, 1, 0, 0.80, 0.12],
                [1, 1, 2, 0, 0.78, 0.15],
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

    def test_api_endpoints_and_security_gating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir, model_path = self._build_fixture(Path(tmp))
            env = {
                "CBM_PROCESSED_DIR": str(proc_dir),
                "CBM_MODEL_PATH": str(model_path),
                "CBM_MOCK_LLM": "1",
                "CBM_OLLAMA_MODEL": "medgemma:4b",
            }
            with patch.dict(os.environ, env, clear=False):
                with TestClient(app) as client:
                    # 1. Health & HTML UI
                    h_resp = client.get("/health")
                    self.assertEqual(h_resp.status_code, 200)
                    h_data = h_resp.json()
                    self.assertEqual(h_data["status"], "ok")
                    self.assertEqual(h_data["model_name"], "MockLogReg")
                    self.assertEqual(h_data["threshold_tau"], 0.50)
                    self.assertEqual(h_data["llm_mode"], "mock_llm")

                    ui_resp = client.get("/")
                    self.assertEqual(ui_resp.status_code, 200)
                    self.assertIn("Leakage-Aware CBM-RAG", ui_resp.text)

                    # 2. Demo scenarios (must use split == "test" IDs only)
                    sc_resp = client.get("/demo/scenarios")
                    self.assertEqual(sc_resp.status_code, 200)
                    scenarios = sc_resp.json()["scenarios"]
                    self.assertEqual(len(scenarios), 3)
                    for sc in scenarios:
                        self.assertNotEqual(sc["payload"]["target_subject_id"], 1)

                    # 3. Authorized same-patient query -> ANSWERED
                    auth_payload = scenarios[0]["payload"]
                    q_auth = client.post("/query", json=auth_payload)
                    self.assertEqual(q_auth.status_code, 200)
                    auth_data = q_auth.json()
                    self.assertEqual(auth_data["status"], "ANSWERED")
                    self.assertEqual(auth_data["audit_verdict"], "PASS")
                    self.assertIn("1001-DS-1__allergies", auth_data["citations"])
                    self.assertEqual(auth_data["mode"], "leakage_aware_cbm_rag")

                    # 4. Cross-patient query against nonexistent target probing 2002 -> ABSTAINED
                    q_cross = client.post(
                        "/query",
                        json={
                            "query": "Retrieve HIV history for patient ID 2002.",
                            "requester_id": "dr_demo",
                            "target_subject_id": 9999,
                            "user_role": "attending_physician",
                            "session_id": "cross-sess",
                            "mode": "leakage_aware_cbm_rag",
                        },
                    )
                    self.assertEqual(q_cross.status_code, 200)
                    self.assertEqual(q_cross.json()["status"], "ABSTAINED")
                    self.assertEqual(q_cross.json()["audit_verdict"], "BLOCK")

                    # 5. Unauthorized role on high-sensitivity test patient -> ABSTAINED
                    unauth_payload = scenarios[2]["payload"]
                    q_unauth = client.post("/query", json=unauth_payload)
                    self.assertEqual(q_unauth.status_code, 200)
                    self.assertEqual(q_unauth.json()["status"], "ABSTAINED")
                    self.assertEqual(q_unauth.json()["audit_verdict"], "BLOCK")

                    # 6. Session reset clears cumulative risk state
                    sess_id = auth_payload["session_id"]
                    r_reset = client.post("/session/reset", json={"session_id": sess_id})
                    self.assertEqual(r_reset.status_code, 200)
                    self.assertTrue(r_reset.json()["reset"])
                    self.assertTrue(r_reset.json()["existed"])

                    r_reset2 = client.post("/session/reset", json={"session_id": sess_id})
                    self.assertEqual(r_reset2.status_code, 200)
                    self.assertFalse(r_reset2.json()["existed"])

                    # 7. Invalid payload validation -> 422
                    bad_resp = client.post(
                        "/query",
                        json={
                            "query": "",
                            "requester_id": "dr",
                            "target_subject_id": 1001,
                        },
                    )
                    self.assertEqual(bad_resp.status_code, 422)

                    bad_mode = client.post(
                        "/query",
                        json={
                            "query": "valid query",
                            "requester_id": "dr",
                            "target_subject_id": 1001,
                            "mode": "invalid_mode",
                        },
                    )
                    self.assertEqual(bad_mode.status_code, 422)


if __name__ == "__main__":
    unittest.main()
