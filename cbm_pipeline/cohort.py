"""Cohort selection, longitudinal ordering, and strict patient-level splitting."""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cbm_pipeline.config import PipelineConfig


@dataclass(frozen=True)
class AdmissionMeta:
    """Compact per-admission metadata needed while streaming clinical notes."""

    subject_id: int
    hadm_id: int
    visit_seq: int
    max_visit_seq: int
    admittime: str
    dischtime: str
    split: str
    memory_tier: str


def load_longitudinal_cohort(config: PipelineConfig) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load patients and admissions, retain subjects with >= min_admissions, and order visits.

    Returns:
        Tuple of (cohort_admissions_df, stats_dict) where cohort_admissions_df contains:
        subject_id, hadm_id, admittime, dischtime, visit_seq, max_visit_seq, memory_tier.
    """
    patients = pd.read_csv(
        config.patients_path,
        compression="gzip",
        usecols=["subject_id"],
        dtype={"subject_id": "int64"},
    )
    valid_subjects = set(patients["subject_id"].tolist())
    total_patients_raw = len(valid_subjects)

    admissions = pd.read_csv(
        config.admissions_path,
        compression="gzip",
        usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
        dtype={
            "subject_id": "int64",
            "hadm_id": "int64",
            "admittime": "string",
            "dischtime": "string",
        },
    )
    total_admissions_raw = len(admissions)

    # Keep only admissions with a matching patient record
    admissions = admissions[admissions["subject_id"].isin(valid_subjects)].copy()

    # Filter for longitudinal patients (>= min_admissions distinct hospital admissions)
    adm_counts = admissions.groupby("subject_id")["hadm_id"].nunique()
    eligible_subjects = sorted(adm_counts[adm_counts >= config.min_admissions].index.tolist())
    total_longitudinal_subjects = len(eligible_subjects)

    if not eligible_subjects:
        raise ValueError(
            f"No subjects found with >= {config.min_admissions} admissions in {config.admissions_path}"
        )

    # Deterministic sampling when sample_subjects is configured
    if config.sample_subjects is not None and config.sample_subjects > 0:
        n_sample = min(config.sample_subjects, len(eligible_subjects))
        rng = np.random.default_rng(config.random_state)
        sampled_arr = rng.choice(eligible_subjects, size=n_sample, replace=False)
        selected_subjects = set(int(s) for s in sampled_arr)
    else:
        selected_subjects = set(eligible_subjects)

    cohort = admissions[admissions["subject_id"].isin(selected_subjects)].copy()

    # Chronological sorting per subject_id with deterministic hadm_id tie-breaker
    cohort["_admittime_dt"] = pd.to_datetime(cohort["admittime"], errors="coerce")
    cohort = cohort.sort_values(
        by=["subject_id", "_admittime_dt", "hadm_id"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    cohort["visit_seq"] = cohort.groupby("subject_id").cumcount() + 1
    cohort["max_visit_seq"] = cohort.groupby("subject_id")["visit_seq"].transform("max")
    cohort["memory_tier"] = np.where(
        cohort["visit_seq"] == cohort["max_visit_seq"],
        "short_term",
        "long_term",
    )
    cohort = cohort.drop(columns=["_admittime_dt"])

    stats = {
        "total_patients_raw": total_patients_raw,
        "total_admissions_raw": total_admissions_raw,
        "total_longitudinal_subjects": total_longitudinal_subjects,
        "cohort_subjects": int(cohort["subject_id"].nunique()),
        "cohort_admissions": int(len(cohort)),
    }
    return cohort, stats


def assign_patient_splits(cohort: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    """Assign strict patient-level train/val/test splits (70/15/15) with fixed random_state."""
    train_ratio, val_ratio, test_ratio = config.split_ratios
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"split_ratios must sum to 1.0, got {config.split_ratios}")

    unique_subjects = sorted(cohort["subject_id"].unique().tolist())
    if len(unique_subjects) < 3:
        raise ValueError(
            f"Need at least 3 unique subjects to create train/val/test splits, got {len(unique_subjects)}"
        )

    temp_ratio = val_ratio + test_ratio
    train_subs, temp_subs = train_test_split(
        unique_subjects,
        test_size=temp_ratio,
        random_state=config.random_state,
        shuffle=True,
    )

    test_within_temp = test_ratio / temp_ratio
    val_subs, test_subs = train_test_split(
        temp_subs,
        test_size=test_within_temp,
        random_state=config.random_state,
        shuffle=True,
    )

    train_set = set(train_subs)
    val_set = set(val_subs)
    test_set = set(test_subs)

    # Strict leakage guard: ensure zero subject overlap across splits
    assert train_set.isdisjoint(val_set), "Patient overlap between train and val!"
    assert train_set.isdisjoint(test_set), "Patient overlap between train and test!"
    assert val_set.isdisjoint(test_set), "Patient overlap between val and test!"

    split_map: Dict[int, str] = {}
    for s in train_set:
        split_map[int(s)] = "train"
    for s in val_set:
        split_map[int(s)] = "val"
    for s in test_set:
        split_map[int(s)] = "test"

    cohort = cohort.copy()
    cohort["split"] = cohort["subject_id"].map(split_map)
    return cohort


def build_admission_lookup(cohort: pd.DataFrame) -> Dict[int, AdmissionMeta]:
    """Build an O(1) hadm_id -> AdmissionMeta dictionary for streaming note processing."""
    lookup: Dict[int, AdmissionMeta] = {}
    for row in cohort.itertuples(index=False):
        hadm_id = int(row.hadm_id)
        lookup[hadm_id] = AdmissionMeta(
            subject_id=int(row.subject_id),
            hadm_id=hadm_id,
            visit_seq=int(row.visit_seq),
            max_visit_seq=int(row.max_visit_seq),
            admittime="" if pd.isna(row.admittime) else str(row.admittime),
            dischtime="" if pd.isna(row.dischtime) else str(row.dischtime),
            split=str(row.split),
            memory_tier=str(row.memory_tier),
        )
    return lookup
