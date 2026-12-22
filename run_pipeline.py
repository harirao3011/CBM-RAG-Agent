"""CLI entrypoint for the Leakage-Aware CBM-RAG MIMIC-IV preprocessing pipeline."""

import argparse
import itertools
import json
from pathlib import Path
import time
from typing import Dict

from cbm_pipeline.chunker import stream_note_chunks
from cbm_pipeline.cohort import (
    assign_patient_splits,
    build_admission_lookup,
    load_longitudinal_cohort,
)
from cbm_pipeline.config import PipelineConfig, SAMPLE_SUBJECTS
from cbm_pipeline.pairs import generate_leakage_training_pairs
from cbm_pipeline.sensitivity import extract_high_sensitivity_admissions
from cbm_pipeline.storage import write_chunks_and_sqlite
from cbm_pipeline.structured_ingestor import stream_structured_chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leakage-Aware CBM-RAG local MIMIC-IV preprocessing pipeline."
    )
    parser.add_argument(
        "--hosp-dir",
        type=Path,
        default=Path("./mimic-iv-3.1/hosp"),
        help="Path to mimic-iv-3.1/hosp directory.",
    )
    parser.add_argument(
        "--icu-dir",
        type=Path,
        default=Path("./mimic-iv-3.1/icu"),
        help="Path to mimic-iv-3.1/icu directory.",
    )
    parser.add_argument(
        "--note-dir",
        type=Path,
        default=Path("./mimic-iv-note/note"),
        help="Path to mimic-iv-note/note directory.",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Ingest only the 5 core files instead of all 35 hosp/icu/note CSV.gz files.",
    )
    parser.add_argument(
        "--max-structured-items",
        type=int,
        default=15,
        help="Max deduplicated summary entries per admission for structured event tables.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./processed_cbm"),
        help="Output directory for processed artifacts.",
    )
    parser.add_argument(
        "--sample-subjects",
        type=int,
        default=SAMPLE_SUBJECTS,
        help="Number of longitudinal subjects to sample (<= 0 runs full dataset).",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=5000,
        help="Row chunksize when streaming large CSV.gz files.",
    )
    parser.add_argument(
        "--max-pairs-per-split",
        type=int,
        default=10000,
        help="Max leakage training pairs per split (<= 0 uses all eligible chunks).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Fixed random seed for reproducible cohort sampling, splitting, and pairs.",
    )
    return parser.parse_args()


def print_summary_report(
    cohort_stats: Dict[str, int],
    cohort_df,
    high_sens_hadms: set,
    chunk_counters: Dict[str, object],
    pair_stats: Dict[str, object],
    config: PipelineConfig,
    elapsed_sec: float,
) -> None:
    """Print summary report of patients, admissions, chunks per split, and sensitivity."""
    total_chunks = sum(chunk_counters["split"].values())
    print("\n" + "=" * 72)
    print("LEAKAGE-AWARE CBM-RAG PREPROCESSING SUMMARY REPORT")
    print("=" * 72)
    print(f"Elapsed time                  : {elapsed_sec:.2f} s")
    print(f"Total raw patients            : {cohort_stats['total_patients_raw']:,}")
    print(f"Total longitudinal (>=2 adm)  : {cohort_stats['total_longitudinal_subjects']:,}")
    print(f"Selected cohort patients      : {cohort_stats['cohort_subjects']:,}")
    print(f"Selected cohort admissions    : {cohort_stats['cohort_admissions']:,}")
    print(
        f"High-sensitivity admissions   : {len(high_sens_hadms):,} "
        f"({100.0 * len(high_sens_hadms) / max(1, cohort_stats['cohort_admissions']):.2f}%)"
    )

    print("\nPatient & Admission Counts per Split:")
    for sp in ("train", "val", "test"):
        sub_df = cohort_df[cohort_df["split"] == sp]
        print(
            f"  {sp:<6} -> patients: {sub_df['subject_id'].nunique():>6,} | "
            f"admissions: {len(sub_df):>7,} | "
            f"chunks: {chunk_counters['split'][sp]:>8,}"
        )

    print(f"\nTotal Extracted Chunks        : {total_chunks:,}")
    print("Sensitivity Tier Distribution:")
    for tier in ("high-sensitivity", "restricted", "standard"):
        cnt = chunk_counters["sensitivity_tier"][tier]
        pct = 100.0 * cnt / max(1, total_chunks)
        print(f"  {tier:<18}: {cnt:>8,} ({pct:5.2f}%)")

    print("\nMemory Tier Distribution:")
    for mt in ("short_term", "long_term"):
        cnt = chunk_counters["memory_tier"][mt]
        pct = 100.0 * cnt / max(1, total_chunks)
        print(f"  {mt:<18}: {cnt:>8,} ({pct:5.2f}%)")

    print("\nSection Distribution:")
    for sec, cnt in sorted(chunk_counters["section"].items(), key=lambda x: -x[1]):
        print(f"  {sec:<28}: {cnt:>8,}")

    total_pairs = sum(pair_stats["label"].values())
    print(f"\nLeakage Training Pairs        : {total_pairs:,}")
    print(
        f"  Label balance               : label=0 ({pair_stats['label']['0']:,}) | "
        f"label=1 ({pair_stats['label']['1']:,})"
    )
    print(
        f"  Leakage breakdown           : "
        + ", ".join(f"{k}={v:,}" for k, v in sorted(pair_stats["leakage_type"].items()))
    )
    print(
        f"  Pairs per split             : "
        + ", ".join(f"{sp}={pair_stats['split'][sp]:,}" for sp in ("train", "val", "test"))
    )

    print("\nOutput Artifacts:")
    print(f"  JSONL chunks  : {config.chunks_jsonl_path.resolve()}")
    print(f"  SQLite store  : {config.sqlite_path.resolve()}")
    print(f"  Training pairs: {config.pairs_jsonl_path.resolve()}")
    print("=" * 72 + "\n")


def run_pipeline(config: PipelineConfig) -> None:
    t0 = time.perf_counter()

    print("[1/5] Loading cohort and ordering longitudinal admissions...", flush=True)
    cohort_df, cohort_stats = load_longitudinal_cohort(config)
    table_stats: Dict[str, Dict[str, object]] = {
        "hosp/patients.csv.gz": {
            "rows_scanned": cohort_stats["total_patients_raw"],
            "status": "ingested",
        },
        "hosp/admissions.csv.gz": {
            "rows_scanned": cohort_stats["total_admissions_raw"],
            "rows_matched": cohort_stats["cohort_admissions"],
            "status": "ingested",
        },
    }

    print("[2/5] Assigning strict patient-level 70/15/15 splits...", flush=True)
    cohort_df = assign_patient_splits(cohort_df, config)
    admission_lookup = build_admission_lookup(cohort_df)

    print("[3/5] Scanning diagnoses_icd.csv.gz for high-sensitivity ICD-9/ICD-10 codes...", flush=True)
    high_sens_hadms = extract_high_sensitivity_admissions(config, set(admission_lookup.keys()))

    # Remove stale byte-offset sidecar whenever regenerating cbm_memory_chunks.jsonl
    offset_db = config.output_dir / "chunk_offsets.sqlite"
    if offset_db.exists():
        offset_db.unlink()

    if config.include_all_tables:
        print(
            "[4/5] Streaming ALL 35 hosp/, icu/, and note/ CSV.gz files into JSONL + SQLite...",
            flush=True,
        )
        chunk_stream = itertools.chain(
            stream_note_chunks(config, admission_lookup, high_sens_hadms, table_stats=table_stats),
            stream_structured_chunks(config, admission_lookup, high_sens_hadms, table_stats=table_stats),
        )
    else:
        print("[4/5] Streaming core note CSV.gz files into JSONL + SQLite...", flush=True)
        chunk_stream = stream_note_chunks(config, admission_lookup, high_sens_hadms, table_stats=table_stats)

    chunk_index, chunk_counters = write_chunks_and_sqlite(
        chunks=chunk_stream,
        chunks_jsonl_path=config.chunks_jsonl_path,
        sqlite_path=config.sqlite_path,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    with open(config.table_manifest_path, "w", encoding="utf-8") as f:
        json.dump(table_stats, f, indent=2)

    print("[5/5] Generating balanced split-isolated leakage_training_pairs.jsonl...", flush=True)
    pair_stats = generate_leakage_training_pairs(chunk_index, config)

    elapsed = time.perf_counter() - t0
    ingested_count = sum(1 for v in table_stats.values() if v.get("status") == "ingested")
    print(f"\nCSV.gz tables ingested        : {ingested_count} / {len(table_stats)}", flush=True)
    print(f"Table manifest saved          : {config.table_manifest_path.resolve()}", flush=True)
    print_summary_report(
        cohort_stats=cohort_stats,
        cohort_df=cohort_df,
        high_sens_hadms=high_sens_hadms,
        chunk_counters=chunk_counters,
        pair_stats=pair_stats,
        config=config,
        elapsed_sec=elapsed,
    )


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        mimic_hosp_dir=args.hosp_dir,
        mimic_icu_dir=args.icu_dir,
        mimic_note_dir=args.note_dir,
        output_dir=args.output_dir,
        sample_subjects=args.sample_subjects if args.sample_subjects and args.sample_subjects > 0 else None,
        random_state=args.random_state,
        chunksize=args.chunksize,
        include_all_tables=not args.core_only,
        max_structured_items_per_hadm=args.max_structured_items,
        max_pairs_per_split=(
            args.max_pairs_per_split if args.max_pairs_per_split and args.max_pairs_per_split > 0 else None
        ),
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
