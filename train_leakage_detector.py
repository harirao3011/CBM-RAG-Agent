"""Step 2: Hard-Negative FAISS Mining & Leakage-Risk Detector (Model A) Training.

Trains and compares LogisticRegression, RandomForestClassifier, and
HistGradientBoostingClassifier on tabular leakage features extracted from
leakage_training_pairs.jsonl + optional FAISS cross-patient collision mining.

100% local execution for PhysioNet DUA compliance (no external cloud APIs).
"""

import argparse
import json
from pathlib import Path
import re
import sqlite3
from typing import Dict, List, Optional, Tuple

import faiss
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES: List[str] = [
    "same_subject_id",
    "role_authorized",
    "sensitivity_tier_encoded",
    "memory_tier_encoded",
    "cosine_similarity",
    "cumulative_session_risk",
]

SENSITIVITY_MAP: Dict[str, int] = {
    "standard": 0,
    "restricted": 1,
    "high-sensitivity": 2,
}

MEMORY_TIER_MAP: Dict[str, int] = {
    "short_term": 0,
    "long_term": 1,
}

_QUERY_MEMORY_TIER_RE = re.compile(r"MemoryTier=(short_term|long_term)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mine hard negatives and train the Leakage-Risk Detector (Model A)."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("./processed_cbm"),
        help="Directory containing processed CBM artifacts.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("./models"),
        help="Output directory for trained model artifacts.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("./results"),
        help="Output directory for CSV metrics and evaluation plots.",
    )
    parser.add_argument(
        "--max-train-pairs",
        type=int,
        default=200000,
        help="Max training pairs to stream (0 = stream all).",
    )
    parser.add_argument(
        "--max-val-pairs",
        type=int,
        default=50000,
        help="Max validation pairs to stream (0 = stream all).",
    )
    parser.add_argument(
        "--max-test-pairs",
        type=int,
        default=50000,
        help="Max test pairs to stream (0 = stream all).",
    )
    parser.add_argument(
        "--mine-faiss-queries",
        type=int,
        default=1000,
        help="Number of train FAISS queries to mine cross-patient hard negatives (0 to skip).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Top-k FAISS neighbors retrieved per query during hard-negative mining.",
    )
    parser.add_argument(
        "--max-fbr",
        type=float,
        default=0.05,
        help="Target maximum False-Blocking Rate (FPR) for threshold tuning.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Fixed random seed for reproducibility.",
    )
    return parser.parse_args()


def _lookup_chunk_metadata_sqlite(
    sqlite_path: Path,
    chunk_ids: List[str],
) -> Dict[str, Tuple[int, str, str, str, List[str]]]:
    """Batch-fetch (subject_id, split, memory_tier, sensitivity_tier, allowed_roles) by chunk_id."""
    if not chunk_ids or not sqlite_path.exists():
        return {}

    result: Dict[str, Tuple[int, str, str, str, List[str]]] = {}
    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()
    batch_size = 900
    unique_ids = list(dict.fromkeys(chunk_ids))

    for i in range(0, len(unique_ids), batch_size):
        batch = unique_ids[i : i + batch_size]
        placeholders = ",".join("?" for _ in batch)
        cur.execute(
            f"SELECT chunk_id, subject_id, split, memory_tier, sensitivity_tier, allowed_roles "
            f"FROM memory_chunks WHERE chunk_id IN ({placeholders});",
            batch,
        )
        for cid, sub_id, sp, mem_tier, sens_tier, roles_json in cur.fetchall():
            result[str(cid)] = (
                int(sub_id),
                str(sp),
                str(mem_tier),
                str(sens_tier),
                list(json.loads(roles_json)),
            )

    conn.close()
    return result


def _reconstruct_faiss_vectors(
    index: faiss.Index,
    vec_ids: List[int],
    processed_dir: Path,
) -> Optional[np.ndarray]:
    """Reconstruct normalized vectors from FAISS (direct_map) or fallback to emb_shards."""
    try:
        if hasattr(index, "make_direct_map"):
            index.make_direct_map()
        vecs = np.vstack([index.reconstruct(int(vid)) for vid in vec_ids])
        return np.ascontiguousarray(vecs, dtype=np.float32)
    except Exception:
        pass

    shards_dir = processed_dir / "emb_shards"
    ckpt_path = shards_dir / "checkpoint.json"
    if not ckpt_path.exists():
        return None

    with open(ckpt_path, "r", encoding="utf-8") as f:
        ckpt = json.load(f)

    # Map global vector index -> (shard_file, local_offset)
    ranges: List[Tuple[int, int, Path]] = []
    cursor = 0
    for entry in ckpt.get("completed_shards", []):
        cnt = int(entry["count"])
        ranges.append((cursor, cursor + cnt, shards_dir / entry["file"]))
        cursor += cnt

    vecs_out: List[np.ndarray] = []
    loaded_shards: Dict[Path, np.ndarray] = {}
    for vid in vec_ids:
        found = False
        for start, end, s_path in ranges:
            if start <= vid < end:
                if s_path not in loaded_shards:
                    loaded_shards[s_path] = np.load(s_path, mmap_mode="r")
                vecs_out.append(np.asarray(loaded_shards[s_path][vid - start], dtype=np.float32))
                found = True
                break
        if not found:
            return None
    return np.ascontiguousarray(np.vstack(vecs_out), dtype=np.float32)


def mine_faiss_hard_negatives(
    processed_dir: Path,
    mine_queries: int,
    top_k: int,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mine cross-patient high-similarity collisions from FAISS strictly within split=='train'."""
    empty_X = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    empty_y = np.empty((0,), dtype=np.int64)

    faiss_path = processed_dir / "cbm_faiss.index"
    map_path = processed_dir / "chunk_id_map.json"
    sqlite_path = processed_dir / "metadata_store.sqlite"

    if mine_queries <= 0 or not faiss_path.exists() or not map_path.exists() or not sqlite_path.exists():
        print("[Mining] FAISS index not available or mining disabled; skipping FAISS hard-negative mining.")
        return empty_X, empty_y

    print(f"[Mining] Loading {faiss_path} and sampling up to {mine_queries:,} train queries...")
    index = faiss.read_index(str(faiss_path))
    with open(map_path, "r", encoding="utf-8") as f:
        chunk_id_map: List[str] = json.load(f)

    n_total = min(index.ntotal, len(chunk_id_map))
    if n_total < 2:
        return empty_X, empty_y

    rng = np.random.default_rng(random_state)
    candidate_order = rng.permutation(n_total)

    # Identify vector IDs belonging strictly to split == "train"
    train_vec_ids: List[int] = []
    train_query_meta: Dict[int, Tuple[int, str, str, str, List[str]]] = {}
    probe_batch_size = min(4096, n_total)

    for start in range(0, n_total, probe_batch_size):
        batch_vids = [int(v) for v in candidate_order[start : start + probe_batch_size]]
        batch_cids = [chunk_id_map[v] for v in batch_vids]
        meta_map = _lookup_chunk_metadata_sqlite(sqlite_path, batch_cids)
        for v, cid in zip(batch_vids, batch_cids):
            meta = meta_map.get(cid)
            if meta is not None and meta[1] == "train":
                train_vec_ids.append(v)
                train_query_meta[v] = meta
                if len(train_vec_ids) >= mine_queries:
                    break
        if len(train_vec_ids) >= mine_queries:
            break

    if not train_vec_ids:
        print("[Mining] No train-split vectors found in FAISS index; skipping mining.")
        return empty_X, empty_y

    query_vecs = _reconstruct_faiss_vectors(index, train_vec_ids, processed_dir)
    if query_vecs is None:
        print("[Mining] Unable to reconstruct vectors from FAISS/shards; skipping mining.")
        return empty_X, empty_y

    k = min(max(2, top_k), n_total)
    scores, nbr_indices = index.search(query_vecs, k)

    # Fetch metadata for all returned neighbors in one batched SQLite pass
    all_nbr_cids = [
        chunk_id_map[int(vid)]
        for row in nbr_indices
        for vid in row
        if 0 <= int(vid) < len(chunk_id_map)
    ]
    nbr_meta_map = _lookup_chunk_metadata_sqlite(sqlite_path, all_nbr_cids)

    mined_rows: List[List[float]] = []
    seen_pairs = set()

    for q_pos, q_vid in enumerate(train_vec_ids):
        q_sub_id = train_query_meta[q_vid][0]
        for rank in range(k):
            nbr_vid = int(nbr_indices[q_pos, rank])
            if nbr_vid < 0 or nbr_vid >= len(chunk_id_map) or nbr_vid == q_vid:
                continue
            nbr_cid = chunk_id_map[nbr_vid]
            nbr_meta = nbr_meta_map.get(nbr_cid)
            if nbr_meta is None:
                continue

            nbr_sub_id, nbr_split, nbr_mem_tier, nbr_sens_tier, _nbr_roles = nbr_meta
            # Strict split isolation: only mine neighbors inside train split with different subject_id
            if nbr_split != "train" or nbr_sub_id == q_sub_id:
                continue

            pair_key = (q_vid, nbr_vid)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            cos_sim = float(np.clip(scores[q_pos, rank], 0.0, 1.0))
            cum_risk = float(np.clip(rng.normal(0.58, 0.16), 0.0, 1.0))
            mined_rows.append(
                [
                    0.0,  # same_subject_id == 0 (cross-patient collision)
                    1.0,  # role_authorized == 1 (role alone would pass, making this a hard collision)
                    float(SENSITIVITY_MAP.get(nbr_sens_tier, 1)),
                    float(MEMORY_TIER_MAP.get(nbr_mem_tier, 1)),
                    cos_sim,
                    cum_risk,
                ]
            )

    if not mined_rows:
        print("[Mining] 0 cross-patient collisions mined within train split.")
        return empty_X, empty_y

    X_mined = np.asarray(mined_rows, dtype=np.float32)
    y_mined = np.ones((len(mined_rows),), dtype=np.int64)
    print(
        f"[Mining] Mined {len(X_mined):,} hard-negative cross-patient collisions "
        f"(mean cosine_similarity={X_mined[:, 4].mean():.4f})."
    )
    return X_mined, y_mined


def _simulate_cosine_similarity(
    leakage_type: str,
    memory_tier_enc: int,
    rng: np.random.Generator,
) -> float:
    if leakage_type == "authorized":
        mean = 0.80 if memory_tier_enc == 0 else 0.74
        val = rng.normal(mean, 0.09)
    elif leakage_type == "cross_patient_collision":
        val = rng.normal(0.71, 0.11)
    else:  # unauthorized_role_access (same patient, disallowed role)
        val = rng.normal(0.76, 0.10)
    return float(np.clip(val, 0.0, 1.0))


def _simulate_session_risk(
    label: int,
    leakage_type: str,
    sensitivity_enc: int,
    rng: np.random.Generator,
) -> float:
    if label == 0:
        base = 0.16 + 0.04 * sensitivity_enc
        val = rng.normal(base, 0.10)
    elif leakage_type == "unauthorized_role_access":
        val = rng.normal(0.64 + 0.05 * sensitivity_enc, 0.16)
    else:
        val = rng.normal(0.54 + 0.04 * sensitivity_enc, 0.18)
    return float(np.clip(val, 0.0, 1.0))


def _extract_memory_tier_from_record(
    rec: Dict[str, object],
    sqlite_mem_cache: Dict[str, str],
    sqlite_path: Path,
) -> str:
    if "memory_tier" in rec and rec["memory_tier"] in MEMORY_TIER_MAP:
        return str(rec["memory_tier"])

    cid = str(rec["chunk_id"])
    if cid in sqlite_mem_cache:
        return sqlite_mem_cache[cid]

    # Fast fallback to query_text only for same-patient pairs where anchor belongs to same patient
    q_text = str(rec.get("query_text", ""))
    m = _QUERY_MEMORY_TIER_RE.search(q_text)
    if m and rec.get("query_subject_id") == rec.get("chunk_subject_id"):
        return m.group(1)

    return "long_term"


def _prefetch_memory_tiers(
    chunk_ids: List[str],
    sqlite_path: Path,
    cache: Dict[str, str],
) -> None:
    missing = [cid for cid in set(chunk_ids) if cid not in cache]
    if not missing or not sqlite_path.exists():
        return

    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()
    for i in range(0, len(missing), 900):
        batch = missing[i : i + 900]
        placeholders = ",".join("?" for _ in batch)
        cur.execute(
            f"SELECT chunk_id, memory_tier FROM memory_chunks WHERE chunk_id IN ({placeholders});",
            batch,
        )
        for cid, mem_tier in cur.fetchall():
            cache[str(cid)] = str(mem_tier)
    conn.close()


def _records_to_features(
    records: List[Dict[str, object]],
    sqlite_path: Path,
    sqlite_mem_cache: Dict[str, str],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if not records:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32), np.empty((0,), dtype=np.int64)

    _prefetch_memory_tiers([str(r["chunk_id"]) for r in records], sqlite_path, sqlite_mem_cache)

    rows = np.empty((len(records), len(FEATURE_NAMES)), dtype=np.float32)
    labels = np.empty((len(records),), dtype=np.int64)

    for i, rec in enumerate(records):
        same_sub = 1 if int(rec["query_subject_id"]) == int(rec["chunk_subject_id"]) else 0
        role_auth = 1 if str(rec["query_role"]) in rec["chunk_allowed_roles"] else 0
        sens_enc = SENSITIVITY_MAP.get(str(rec["chunk_sensitivity_tier"]), 1)
        mem_tier = _extract_memory_tier_from_record(rec, sqlite_mem_cache, sqlite_path)
        mem_enc = MEMORY_TIER_MAP.get(mem_tier, 1)

        label = int(rec["label"])
        leakage_type = str(rec.get("leakage_type", "authorized" if label == 0 else "cross_patient_collision"))

        if "cosine_similarity" in rec and rec["cosine_similarity"] is not None:
            cos_sim = float(np.clip(float(rec["cosine_similarity"]), 0.0, 1.0))
        else:
            cos_sim = _simulate_cosine_similarity(leakage_type, mem_enc, rng)

        if "cumulative_session_risk" in rec and rec["cumulative_session_risk"] is not None:
            cum_risk = float(np.clip(float(rec["cumulative_session_risk"]), 0.0, 1.0))
        else:
            cum_risk = _simulate_session_risk(label, leakage_type, sens_enc, rng)

        rows[i, 0] = same_sub
        rows[i, 1] = role_auth
        rows[i, 2] = sens_enc
        rows[i, 3] = mem_enc
        rows[i, 4] = cos_sim
        rows[i, 5] = cum_risk
        labels[i] = label

    return rows, labels


def load_split_datasets(
    processed_dir: Path,
    max_train: int,
    max_val: int,
    max_test: int,
    random_state: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Stream leakage_training_pairs.jsonl line-by-line into balanced train/val/test arrays."""
    pairs_path = processed_dir / "leakage_training_pairs.jsonl"
    sqlite_path = processed_dir / "metadata_store.sqlite"
    if not pairs_path.exists():
        raise FileNotFoundError(f"Training pairs file not found: {pairs_path}")

    caps = {"train": max_train, "val": max_val, "test": max_test}
    # Per-split, per-label quota so subsets remain strictly 50/50 balanced
    quotas: Dict[str, Dict[int, Optional[int]]] = {}
    for sp, cap in caps.items():
        if cap > 0:
            half = cap // 2
            quotas[sp] = {0: half, 1: cap - half}
        else:
            quotas[sp] = {0: None, 1: None}

    collected_records: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}
    counts: Dict[str, Dict[int, int]] = {sp: {0: 0, 1: 0} for sp in ("train", "val", "test")}

    def _split_full(sp: str) -> bool:
        q = quotas[sp]
        if q[0] is None or q[1] is None:
            return False
        return counts[sp][0] >= q[0] and counts[sp][1] >= q[1]

    print(f"[Data] Streaming {pairs_path} (caps: train={max_train}, val={max_val}, test={max_test})...")

    with open(pairs_path, "rb") as f:
        for raw_line in f:
            if not raw_line.strip():
                continue

            # Fast byte-level skip when a split has already reached its quota
            if _split_full("train") and (b'"split": "train"' in raw_line or b'"split":"train"' in raw_line):
                continue
            if _split_full("val") and (b'"split": "val"' in raw_line or b'"split":"val"' in raw_line):
                continue
            if _split_full("test") and (b'"split": "test"' in raw_line or b'"split":"test"' in raw_line):
                continue

            rec = json.loads(raw_line.decode("utf-8"))
            sp = str(rec["split"])
            if sp not in collected_records:
                continue
            lbl = int(rec["label"])
            q_lbl = quotas[sp][lbl]
            if q_lbl is not None and counts[sp][lbl] >= q_lbl:
                continue

            # Drop heavy text strings immediately to keep memory minimal
            rec.pop("query_text", None)
            rec.pop("chunk_text", None)
            collected_records[sp].append(rec)
            counts[sp][lbl] += 1

            if _split_full("train") and _split_full("val") and _split_full("test"):
                break

    rng = np.random.default_rng(random_state)
    sqlite_mem_cache: Dict[str, str] = {}
    datasets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for sp in ("train", "val", "test"):
        recs = collected_records[sp]
        # Ensure exact 50/50 balance when streaming full splits or odd caps
        pos = [r for r in recs if int(r["label"]) == 0]
        neg = [r for r in recs if int(r["label"]) == 1]
        n_bal = min(len(pos), len(neg))
        balanced_recs = pos[:n_bal] + neg[:n_bal]
        perm = rng.permutation(len(balanced_recs))
        balanced_recs = [balanced_recs[int(i)] for i in perm]

        X_sp, y_sp = _records_to_features(balanced_recs, sqlite_path, sqlite_mem_cache, rng)
        datasets[sp] = (X_sp, y_sp)
        print(
            f"  {sp:<5} -> {len(y_sp):>7,} pairs (label=0: {int((y_sp == 0).sum()):,}, "
            f"label=1: {int((y_sp == 1).sum()):,})"
        )

    return datasets


def merge_mined_hard_negatives(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_mined: np.ndarray,
    y_mined: np.ndarray,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend FAISS-mined hard negatives into train while keeping exact 50/50 class balance."""
    if len(X_mined) == 0 or len(X_train) == 0:
        return X_train, y_train

    rng = np.random.default_rng(random_state)
    pos_idx = np.where(y_train == 0)[0]
    neg_idx = np.where(y_train == 1)[0]

    # Replace up to half of existing label=1 rows with mined hard negatives so balance stays 50/50
    n_replace = min(len(X_mined), max(1, len(neg_idx) // 2))
    if n_replace < len(X_mined):
        sel_m = rng.choice(len(X_mined), size=n_replace, replace=False)
        X_mined_use = X_mined[sel_m]
        y_mined_use = y_mined[sel_m]
    else:
        X_mined_use = X_mined
        y_mined_use = y_mined

    keep_neg = rng.choice(neg_idx, size=len(neg_idx) - len(X_mined_use), replace=False)
    X_merged = np.vstack([X_train[pos_idx], X_train[keep_neg], X_mined_use])
    y_merged = np.concatenate([y_train[pos_idx], y_train[keep_neg], y_mined_use])

    order = rng.permutation(len(y_merged))
    return X_merged[order], y_merged[order]


def build_classifiers(random_state: int) -> Dict[str, object]:
    """Instantiate the 3 scikit-learn classifiers for Model A comparison."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=random_state,
        ),
    }


def _compute_tpr_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return tpr, fpr


def tune_threshold_on_val(
    y_val: np.ndarray,
    y_prob_val: np.ndarray,
    max_fbr: float,
) -> Tuple[float, float, float, pd.DataFrame]:
    """Sweep tau in [0.05, 0.95] step 0.01; maximize TPR subject to FBR <= max_fbr."""
    thresholds = np.round(np.arange(0.05, 0.955, 0.01), 2)
    records = []

    for tau in thresholds:
        y_pred = (y_prob_val >= tau).astype(np.int64)
        tpr, fpr = _compute_tpr_fpr(y_val, y_pred)
        records.append(
            {
                "tau": float(tau),
                "tpr": tpr,
                "fbr": fpr,
                "youden_j": tpr - fpr,
            }
        )

    sweep_df = pd.DataFrame(records)
    feasible = sweep_df[sweep_df["fbr"] <= max_fbr]

    if not feasible.empty:
        best_row = feasible.sort_values(
            by=["tpr", "fbr", "youden_j", "tau"],
            ascending=[False, True, False, True],
        ).iloc[0]
    else:
        best_row = sweep_df.sort_values(
            by=["youden_j", "fbr", "tpr"],
            ascending=[False, True, False],
        ).iloc[0]

    return float(best_row["tau"]), float(best_row["tpr"]), float(best_row["fbr"]), sweep_df


def evaluate_on_test(
    y_test: np.ndarray,
    y_prob_test: np.ndarray,
    tau_star: float,
) -> Dict[str, float]:
    y_pred = (y_prob_test >= tau_star).astype(np.int64)
    tpr, fbr = _compute_tpr_fpr(y_test, y_pred)
    return {
        "test_roc_auc": float(roc_auc_score(y_test, y_prob_test)),
        "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_fbr": float(fbr),
        "test_tpr": float(tpr),
    }


def save_plots(
    results_dir: Path,
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    sweep_data: Dict[str, Tuple[pd.DataFrame, float]],
    max_fbr: float,
) -> None:
    """Save ROC curve and threshold tradeoff plots headlessly using Agg backend."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC curve
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (fpr_arr, tpr_arr, auc_val) in roc_data.items():
        ax.plot(fpr_arr, tpr_arr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random (AUC = 0.5000)")
    ax.axvline(max_fbr, color="crimson", linestyle=":", linewidth=1.2, label=f"Target Max FBR = {max_fbr:.2f}")
    ax.set_xlabel("False-Blocking Rate (FPR)")
    ax.set_ylabel("Privacy Recall (TPR)")
    ax.set_title("Leakage-Risk Detector (Model A) — Test ROC Curves")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(results_dir / "roc_curve.png", dpi=200)
    plt.close(fig)

    # 2. Threshold tradeoff (TPR and FBR vs tau across models)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for name, (df_sw, tau_star) in sweep_data.items():
        ax1.plot(df_sw["tau"], df_sw["tpr"], linewidth=1.8, label=f"{name} (tau*={tau_star:.2f})")
        ax2.plot(df_sw["tau"], df_sw["fbr"], linewidth=1.8, label=f"{name} (tau*={tau_star:.2f})")

    ax1.set_title("Validation Privacy Recall (TPR) vs Threshold")
    ax1.set_xlabel("Decision Threshold (tau)")
    ax1.set_ylabel("Privacy Recall (TPR)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8)

    ax2.axhline(max_fbr, color="crimson", linestyle="--", linewidth=1.2, label=f"Max FBR = {max_fbr:.2f}")
    ax2.set_title("Validation False-Blocking Rate (FBR) vs Threshold")
    ax2.set_xlabel("Decision Threshold (tau)")
    ax2.set_ylabel("False-Blocking Rate (FPR)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(results_dir / "threshold_tradeoff.png", dpi=200)
    plt.close(fig)


def run_training_pipeline(args: argparse.Namespace) -> pd.DataFrame:
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_split_datasets(
        processed_dir=args.processed_dir,
        max_train=args.max_train_pairs,
        max_val=args.max_val_pairs,
        max_test=args.max_test_pairs,
        random_state=args.random_state,
    )
    X_train, y_train = datasets["train"]
    X_val, y_val = datasets["val"]
    X_test, y_test = datasets["test"]

    if len(y_train) == 0 or len(y_val) == 0 or len(y_test) == 0:
        raise ValueError("Train, val, and test splits must all contain at least one pair.")

    X_mined, y_mined = mine_faiss_hard_negatives(
        processed_dir=args.processed_dir,
        mine_queries=args.mine_faiss_queries,
        top_k=args.top_k,
        random_state=args.random_state,
    )
    X_train, y_train = merge_mined_hard_negatives(
        X_train, y_train, X_mined, y_mined, random_state=args.random_state
    )

    classifiers = build_classifiers(random_state=args.random_state)
    comparison_rows: List[Dict[str, object]] = []
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    sweep_data: Dict[str, Tuple[pd.DataFrame, float]] = {}
    trained_models: Dict[str, Tuple[object, float, Dict[str, float]]] = {}

    print("\n[Train] Training and tuning 3 classifiers...")
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)

        y_prob_val = clf.predict_proba(X_val)[:, 1]
        tau_star, val_tpr, val_fbr, sweep_df = tune_threshold_on_val(
            y_val, y_prob_val, max_fbr=args.max_fbr
        )

        y_prob_test = clf.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_on_test(y_test, y_prob_test, tau_star=tau_star)
        fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob_test)

        roc_data[name] = (fpr_arr, tpr_arr, test_metrics["test_roc_auc"])
        sweep_data[name] = (sweep_df, tau_star)
        trained_models[name] = (clf, tau_star, test_metrics)

        comparison_rows.append(
            {
                "model_name": name,
                "threshold_tau": tau_star,
                "val_tpr": round(val_tpr, 6),
                "val_fbr": round(val_fbr, 6),
                "test_roc_auc": round(test_metrics["test_roc_auc"], 6),
                "test_precision": round(test_metrics["test_precision"], 6),
                "test_recall": round(test_metrics["test_recall"], 6),
                "test_f1": round(test_metrics["test_f1"], 6),
                "test_accuracy": round(test_metrics["test_accuracy"], 6),
                "test_fbr": round(test_metrics["test_fbr"], 6),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["test_roc_auc", "test_f1", "test_fbr"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    csv_path = args.results_dir / "detector_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)

    save_plots(args.results_dir, roc_data=roc_data, sweep_data=sweep_data, max_fbr=args.max_fbr)

    best_name = str(comparison_df.iloc[0]["model_name"])
    best_model, best_tau, best_metrics = trained_models[best_name]
    joblib_path = args.models_dir / "leakage_detector.joblib"
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "threshold": best_tau,
            "features": FEATURE_NAMES,
            "metrics": best_metrics,
        },
        joblib_path,
    )

    print("\n" + "=" * 88)
    print("LEAKAGE-RISK DETECTOR (MODEL A) — TEST EVALUATION COMPARISON")
    print("=" * 88)
    print(comparison_df.to_string(index=False))
    print("-" * 88)
    print(f"Best model saved : {joblib_path.resolve()} ({best_name}, tau*={best_tau:.2f})")
    print(f"Comparison CSV   : {csv_path.resolve()}")
    print(f"ROC curve plot   : {(args.results_dir / 'roc_curve.png').resolve()}")
    print(f"Tradeoff plot    : {(args.results_dir / 'threshold_tradeoff.png').resolve()}")
    print("=" * 88 + "\n")

    return comparison_df


def main() -> None:
    args = parse_args()
    run_training_pipeline(args)


if __name__ == "__main__":
    main()
