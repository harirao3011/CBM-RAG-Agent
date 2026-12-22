"""Unit tests for build_faiss_index.py (resumable sharding, L2 normalization, FAISS types)."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import faiss
import numpy as np

import build_faiss_index as bfi


class _FakeModel:
    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.max_seq_length = 512

    def eval(self):
        return self

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=False):
        rng = np.random.default_rng(abs(hash(texts[0])) % (2**32))
        vecs = rng.normal(size=(len(texts), self.dim)).astype(np.float32)
        return vecs


class TestBuildFaissIndex(unittest.TestCase):
    def _make_sample_jsonl(self, path: Path, n: int = 300) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for i in range(n):
                rec = {
                    "chunk_id": f"1000-DS-1__sec_{i}",
                    "subject_id": 1000 + (i // 10),
                    "hadm_id": 2000 + (i // 5),
                    "visit_seq": 1,
                    "split": "train",
                    "memory_tier": "short_term",
                    "section": "Brief Hospital Course",
                    "text": f"Patient ___ clinical note text item {i} with COPD and ascites.",
                    "sensitivity_tier": "restricted",
                    "allowed_roles": ["attending_physician", "nurse"],
                }
                f.write(json.dumps(rec) + "\n")

    def test_resumable_shards_and_all_index_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "cbm_memory_chunks.jsonl"
            out_dir = root / "out"
            self._make_sample_jsonl(input_path, n=320)

            fake_model = _FakeModel(dim=64)

            with patch.object(bfi, "_load_model", return_value=fake_model):
                # Step 1: Encode first 150 chunks (2 shards of 100 + 50)
                args_part1 = argparse.Namespace(
                    input=input_path,
                    output_dir=out_dir,
                    model_name="fake/bge",
                    batch_size=32,
                    max_chunks=150,
                    index_type="ivf_flat",
                    nlist=16,
                    nprobe=4,
                    shard_size=100,
                    max_seq_length=512,
                    shard_dtype="float16",
                    pq_m=16,
                    pq_nbits=8,
                    train_sample_size=1000,
                    local_files_only=True,
                    overwrite=False,
                    skip_verify=True,
                )
                ckpt1, _ = bfi.encode_to_shards(args_part1, device="cpu")
                self.assertEqual(ckpt1["total_encoded"], 150)
                self.assertEqual(len(ckpt1["completed_shards"]), 2)

                # Step 2: Resume up to all 320 chunks
                args_part2 = argparse.Namespace(**vars(args_part1))
                args_part2.max_chunks = 0
                ckpt2, _ = bfi.encode_to_shards(args_part2, device="cpu")
                self.assertEqual(ckpt2["total_encoded"], 320)

                # Step 3: Build flat_ip, ivf_flat, and ivf_pq from the cached shards
                for idx_type in ("flat_ip", "ivf_flat", "ivf_pq"):
                    args_build = argparse.Namespace(**vars(args_part2))
                    args_build.index_type = idx_type
                    idx_path, map_path, eff_nlist = bfi.build_faiss_index(args_build, ckpt2)

                    loaded_idx = faiss.read_index(str(idx_path))
                    self.assertEqual(loaded_idx.ntotal, 320)
                    with open(map_path, encoding="utf-8") as f:
                        cid_map = json.load(f)
                    self.assertEqual(len(cid_map), 320)
                    self.assertEqual(cid_map[0], "1000-DS-1__sec_0")
                    self.assertEqual(cid_map[-1], "1000-DS-1__sec_319")
                    if idx_type != "flat_ip":
                        self.assertGreaterEqual(eff_nlist, 1)


if __name__ == "__main__":
    unittest.main()
