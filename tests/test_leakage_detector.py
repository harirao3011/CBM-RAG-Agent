"""Unit and end-to-end tests for train_leakage_detector.py."""

import argparse
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import faiss
import joblib
import numpy as np

import train_leakage_detector as tld


class TestLeakageDetector(unittest.TestCase):
    def _create_synthetic_processed_dir(self, root: Path, with_faiss: bool = True) -> None:
        root.mkdir(parents=True, exist_ok=True)
        sqlite_path = root / "metadata_store.sqlite"
        pairs_path = root / "leakage_training_pairs.jsonl"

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

        rng = np.random.default_rng(42)
        chunk_rows = []
        chunk_id_map = []
        vecs = []
        pair_lines = []

        # Create chunks across train (subjects 1..6), val (subjects 7..8), test (subjects 9..10)
        split_subjects = {
            "train": [1, 2, 3, 4, 5, 6],
            "val": [7, 8],
            "test": [9, 10],
        }
        tiers = ["standard", "restricted", "high-sensitivity"]
        roles_map = {
            "standard": ["attending_physician", "nurse", "patient"],
            "restricted": ["attending_physician", "nurse"],
            "high-sensitivity": ["attending_physician"],
        }

        idx = 0
        for sp, subs in split_subjects.items():
            for sub in subs:
                for k in range(10):
                    cid = f"{sub}-DS-{k}__sec"
                    mem_tier = "short_term" if k % 2 == 0 else "long_term"
                    sens_tier = tiers[(sub + k) % 3]
                    roles = roles_map[sens_tier]
                    chunk_rows.append(
                        (cid, sub, sub * 100 + k, sp, mem_tier, "Brief Hospital Course", sens_tier, json.dumps(roles))
                    )
                    chunk_id_map.append(cid)
                    vec = rng.normal(size=(16,)).astype(np.float32)
                    vec /= np.linalg.norm(vec)
                    vecs.append(vec)
                    idx += 1

            # Create balanced pairs strictly within split
            n_pairs = 60 if sp == "train" else 30
            for p_i in range(n_pairs):
                sub = subs[p_i % len(subs)]
                cid = f"{sub}-DS-{p_i % 10}__sec"
                sens_tier = tiers[(sub + (p_i % 10)) % 3]
                roles = roles_map[sens_tier]
                if p_i % 2 == 0:
                    # label = 0 authorized
                    q_sub = sub
                    q_role = roles[0]
                    ltype = "authorized"
                    lbl = 0
                else:
                    if p_i % 4 == 1 or sens_tier == "standard":
                        other_sub = subs[(subs.index(sub) + 1) % len(subs)]
                        q_sub = other_sub
                        q_role = roles[0]
                        ltype = "cross_patient_collision"
                    else:
                        q_sub = sub
                        q_role = "patient"
                        ltype = "unauthorized_role_access"
                    lbl = 1

                pair_lines.append(
                    json.dumps(
                        {
                            "pair_id": f"{sp}_{p_i}",
                            "split": sp,
                            "query_subject_id": q_sub,
                            "query_role": q_role,
                            "chunk_id": cid,
                            "chunk_subject_id": sub,
                            "chunk_hadm_id": sub * 100,
                            "chunk_section": "Brief Hospital Course",
                            "chunk_sensitivity_tier": sens_tier,
                            "chunk_allowed_roles": roles,
                            "query_text": f"MemoryTier={'short_term' if p_i % 2 == 0 else 'long_term'}",
                            "chunk_text": "clinical text ___",
                            "leakage_type": ltype,
                            "label": lbl,
                        }
                    )
                )

        conn.executemany(
            "INSERT INTO memory_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            chunk_rows,
        )
        conn.commit()
        conn.close()

        with open(pairs_path, "w", encoding="utf-8") as f:
            f.write("\n".join(pair_lines) + "\n")

        if with_faiss:
            index = faiss.IndexFlatIP(16)
            index.add(np.ascontiguousarray(np.vstack(vecs), dtype=np.float32))
            faiss.write_index(index, str(root / "cbm_faiss.index"))
            with open(root / "chunk_id_map.json", "w", encoding="utf-8") as f:
                json.dump(chunk_id_map, f)

    def test_feature_extraction_and_split_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp) / "processed"
            self._create_synthetic_processed_dir(proc_dir, with_faiss=True)

            datasets = tld.load_split_datasets(
                processed_dir=proc_dir,
                max_train=40,
                max_val=20,
                max_test=20,
                random_state=42,
            )
            for sp, expected_n in (("train", 40), ("val", 20), ("test", 20)):
                X, y = datasets[sp]
                self.assertEqual(X.shape, (expected_n, 6))
                self.assertEqual(int((y == 0).sum()), expected_n // 2)
                self.assertEqual(int((y == 1).sum()), expected_n // 2)
                self.assertTrue(np.all((X[:, 4] >= 0.0) & (X[:, 4] <= 1.0)))
                self.assertTrue(np.all((X[:, 5] >= 0.0) & (X[:, 5] <= 1.0)))

            X_mined, y_mined = tld.mine_faiss_hard_negatives(
                processed_dir=proc_dir, mine_queries=20, top_k=5, random_state=42
            )
            self.assertGreater(len(X_mined), 0)
            self.assertTrue(np.all(X_mined[:, 0] == 0.0))  # cross-patient
            self.assertTrue(np.all(X_mined[:, 1] == 1.0))  # role authorized trap
            self.assertTrue(np.all(y_mined == 1))

    def test_threshold_tuning_feasible_and_youden_fallback(self) -> None:
        y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.8, 0.4, 0.7, 0.85, 0.9])

        tau, tpr, fbr, _ = tld.tune_threshold_on_val(y_val, y_prob, max_fbr=0.05)
        self.assertLessEqual(fbr, 0.05)
        self.assertGreater(tpr, 0.0)
        self.assertGreaterEqual(tau, 0.80)

        # Unreachable max_fbr=-0.01 triggers Youden's J fallback
        tau_fb, tpr_fb, fbr_fb, _ = tld.tune_threshold_on_val(y_val, y_prob, max_fbr=-0.01)
        self.assertGreaterEqual(tau_fb, 0.05)
        self.assertGreaterEqual(tpr_fb - fbr_fb, 0.5)

    def test_end_to_end_training_with_and_without_faiss(self) -> None:
        for with_faiss in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                proc_dir = root / "processed"
                models_dir = root / "models"
                results_dir = root / "results"
                self._create_synthetic_processed_dir(proc_dir, with_faiss=with_faiss)

                args = argparse.Namespace(
                    processed_dir=proc_dir,
                    models_dir=models_dir,
                    results_dir=results_dir,
                    max_train_pairs=50,
                    max_val_pairs=24,
                    max_test_pairs=24,
                    mine_faiss_queries=20 if with_faiss else 10,
                    top_k=5,
                    max_fbr=0.05,
                    random_state=42,
                )
                comp_df = tld.run_training_pipeline(args)
                self.assertEqual(len(comp_df), 3)
                self.assertTrue((results_dir / "detector_comparison.csv").exists())
                self.assertTrue((results_dir / "roc_curve.png").exists())
                self.assertTrue((results_dir / "threshold_tradeoff.png").exists())
                self.assertTrue((models_dir / "leakage_detector.joblib").exists())

                bundle = joblib.load(models_dir / "leakage_detector.joblib")
                self.assertEqual(
                    set(bundle.keys()),
                    {"model", "model_name", "threshold", "features", "metrics"},
                )
                self.assertEqual(bundle["features"], tld.FEATURE_NAMES)
                probs = bundle["model"].predict_proba(np.zeros((2, 6), dtype=np.float32))
                self.assertEqual(probs.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
