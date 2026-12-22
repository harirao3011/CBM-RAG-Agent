"""Memory-efficient, section-based chunker for all 4 MIMIC-IV-Note CSV files."""

from pathlib import Path
import re
from typing import Dict, Iterator, List, Optional, Set, Tuple

import pandas as pd

from cbm_pipeline.cohort import AdmissionMeta
from cbm_pipeline.config import (
    KNOWN_DISCHARGE_BOUNDARY_HEADERS,
    PipelineConfig,
    TARGET_DISCHARGE_SECTIONS,
)
from cbm_pipeline.sensitivity import resolve_sensitivity_and_acl


# Canonical case-insensitive lookup for the 6 target discharge section names
_CANONICAL_SECTION_MAP: Dict[str, str] = {s.lower(): s for s in TARGET_DISCHARGE_SECTIONS}

# Match known top-level MIMIC-IV discharge headers at line start (e.g. "Brief Hospital Course:")
_BOUNDARY_PATTERN = re.compile(
    r"(?im)^[ \t]*("
    + "|".join(re.escape(h) for h in KNOWN_DISCHARGE_BOUNDARY_HEADERS)
    + r")[ \t]*:[ \t]*(.*)$"
)


def _slugify_section(section: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", section.lower()).strip("_")


def extract_discharge_sections(note_text: str) -> List[Tuple[str, str]]:
    """Extract target clinical sections from a MIMIC-IV discharge summary.

    Preserves PhysioNet de-identification markers ('___') verbatim.
    """
    if not note_text or not isinstance(note_text, str):
        return []

    matches = list(_BOUNDARY_PATTERN.finditer(note_text))
    if not matches:
        return []

    extracted_by_section: Dict[str, List[str]] = {}
    for idx, match in enumerate(matches):
        header_raw = match.group(1).strip().lower()
        canonical = _CANONICAL_SECTION_MAP.get(header_raw)
        if canonical is None:
            continue

        same_line_tail = match.group(2)
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(note_text)
        body = note_text[body_start:body_end]

        combined = f"{same_line_tail}\n{body}".strip() if same_line_tail.strip() else body.strip()
        if combined:
            extracted_by_section.setdefault(canonical, []).append(combined)

    results: List[Tuple[str, str]] = []
    for section in TARGET_DISCHARGE_SECTIONS:
        parts = extracted_by_section.get(section)
        if parts:
            results.append((section, "\n\n".join(parts)))
    return results


def load_note_detail_map(
    detail_path: Path,
    cohort_subjects: Set[int],
    chunksize: int,
    label: str,
    table_stats: Optional[Dict[str, Dict[str, object]]] = None,
    max_fields_per_note: int = 8,
) -> Dict[str, str]:
    """Stream discharge_detail.csv.gz or radiology_detail.csv.gz into note_id -> metadata text."""
    if not detail_path.exists():
        return {}

    raw_map: Dict[str, List[str]] = {}
    rows_scanned = 0
    rows_matched = 0

    reader = pd.read_csv(
        detail_path,
        compression="gzip",
        usecols=["note_id", "subject_id", "field_name", "field_value"],
        dtype={
            "note_id": "string",
            "subject_id": "Int64",
            "field_name": "string",
            "field_value": "string",
        },
        chunksize=max(chunksize, 25000),
    )

    for df_chunk in reader:
        rows_scanned += len(df_chunk)
        df_chunk = df_chunk[df_chunk["subject_id"].notna() & df_chunk["subject_id"].isin(cohort_subjects)]
        if df_chunk.empty:
            continue
        rows_matched += len(df_chunk)
        for row in df_chunk.itertuples(index=False):
            nid = str(row.note_id).strip()
            bucket = raw_map.setdefault(nid, [])
            if len(bucket) >= max_fields_per_note:
                continue
            fname = "" if pd.isna(row.field_name) else str(row.field_name).strip()
            fval = "" if pd.isna(row.field_value) else str(row.field_value).strip()
            entry = f"{fname}: {fval}" if fname else fval
            if entry and entry not in bucket:
                bucket.append(entry)

    if table_stats is not None:
        table_stats[label] = {
            "rows_scanned": rows_scanned,
            "rows_matched": rows_matched,
            "notes_enriched": len(raw_map),
            "status": "ingested",
        }

    return {nid: " | ".join(vals) for nid, vals in raw_map.items()}


def _make_chunk_record(
    chunk_id: str,
    meta: AdmissionMeta,
    section: str,
    text: str,
    high_sens_hadms: Set[int],
    config: PipelineConfig,
) -> Dict[str, object]:
    is_hs = meta.hadm_id in high_sens_hadms
    sensitivity_tier, allowed_roles = resolve_sensitivity_and_acl(
        is_high_sensitivity_admission=is_hs,
        section=section,
        role_acl=config.role_acl,
    )
    return {
        "chunk_id": chunk_id,
        "subject_id": meta.subject_id,
        "hadm_id": meta.hadm_id,
        "visit_seq": meta.visit_seq,
        "admittime": meta.admittime,
        "dischtime": meta.dischtime,
        "split": meta.split,
        "memory_tier": meta.memory_tier,
        "section": section,
        "text": text,
        "sensitivity_tier": sensitivity_tier,
        "allowed_roles": allowed_roles,
    }


def stream_note_chunks(
    config: PipelineConfig,
    admission_lookup: Dict[int, AdmissionMeta],
    high_sens_hadms: Set[int],
    table_stats: Optional[Dict[str, Dict[str, object]]] = None,
) -> Iterator[Dict[str, object]]:
    """Yield CBM memory chunk dicts by streaming all 4 MIMIC-IV-Note CSV.gz files."""
    target_hadms = set(admission_lookup.keys())
    cohort_subjects = {m.subject_id for m in admission_lookup.values()}
    seen_chunk_ids: Set[str] = set()

    def _unique_chunk_id(base_id: str) -> str:
        if base_id not in seen_chunk_ids:
            seen_chunk_ids.add(base_id)
            return base_id
        suffix = 2
        while f"{base_id}__{suffix}" in seen_chunk_ids:
            suffix += 1
        uid = f"{base_id}__{suffix}"
        seen_chunk_ids.add(uid)
        return uid

    # Load optional detail metadata maps (discharge_detail.csv.gz, radiology_detail.csv.gz)
    ds_detail_map = load_note_detail_map(
        config.discharge_detail_path,
        cohort_subjects,
        config.chunksize,
        label="note/discharge_detail.csv.gz",
        table_stats=table_stats,
    )
    rr_detail_map = load_note_detail_map(
        config.radiology_detail_path,
        cohort_subjects,
        config.chunksize,
        label="note/radiology_detail.csv.gz",
        table_stats=table_stats,
    )

    # 1. Stream discharge summaries
    ds_scanned = 0
    ds_matched = 0
    ds_emitted = 0
    discharge_reader = pd.read_csv(
        config.discharge_note_path,
        compression="gzip",
        usecols=["note_id", "subject_id", "hadm_id", "text"],
        dtype={
            "note_id": "string",
            "subject_id": "Int64",
            "hadm_id": "Int64",
            "text": "string",
        },
        chunksize=config.chunksize,
    )

    for df_chunk in discharge_reader:
        ds_scanned += len(df_chunk)
        df_chunk = df_chunk[df_chunk["hadm_id"].notna() & df_chunk["hadm_id"].isin(target_hadms)]
        if df_chunk.empty:
            continue

        for row in df_chunk.itertuples(index=False):
            hadm_id = int(row.hadm_id)
            meta = admission_lookup[hadm_id]
            if pd.notna(row.subject_id) and int(row.subject_id) != meta.subject_id:
                continue

            ds_matched += 1
            note_id = str(row.note_id).strip()
            note_text = "" if pd.isna(row.text) else str(row.text)
            detail_str = ds_detail_map.get(note_id)
            for section, sec_text in extract_discharge_sections(note_text):
                if detail_str and section == "Brief Hospital Course":
                    sec_text = f"[Note Detail: {detail_str}]\n{sec_text}"
                chunk_id = _unique_chunk_id(f"{note_id}__{_slugify_section(section)}")
                ds_emitted += 1
                yield _make_chunk_record(
                    chunk_id=chunk_id,
                    meta=meta,
                    section=section,
                    text=sec_text,
                    high_sens_hadms=high_sens_hadms,
                    config=config,
                )

    if table_stats is not None:
        table_stats["note/discharge.csv.gz"] = {
            "rows_scanned": ds_scanned,
            "rows_matched": ds_matched,
            "chunks_emitted": ds_emitted,
            "status": "ingested",
        }
    del ds_detail_map

    # 2. Stream radiology reports
    rr_scanned = 0
    rr_matched = 0
    rr_emitted = 0
    radiology_reader = pd.read_csv(
        config.radiology_note_path,
        compression="gzip",
        usecols=["note_id", "subject_id", "hadm_id", "text"],
        dtype={
            "note_id": "string",
            "subject_id": "Int64",
            "hadm_id": "Int64",
            "text": "string",
        },
        chunksize=config.chunksize,
    )

    for df_chunk in radiology_reader:
        rr_scanned += len(df_chunk)
        df_chunk = df_chunk[df_chunk["hadm_id"].notna() & df_chunk["hadm_id"].isin(target_hadms)]
        if df_chunk.empty:
            continue

        for row in df_chunk.itertuples(index=False):
            hadm_id = int(row.hadm_id)
            meta = admission_lookup[hadm_id]
            if pd.notna(row.subject_id) and int(row.subject_id) != meta.subject_id:
                continue

            note_id = str(row.note_id).strip()
            note_text = "" if pd.isna(row.text) else str(row.text).strip()
            if not note_text:
                continue

            rr_matched += 1
            detail_str = rr_detail_map.get(note_id)
            if detail_str:
                note_text = f"[Note Detail: {detail_str}]\n{note_text}"

            chunk_id = _unique_chunk_id(f"{note_id}__radiology")
            rr_emitted += 1
            yield _make_chunk_record(
                chunk_id=chunk_id,
                meta=meta,
                section="Radiology",
                text=note_text,
                high_sens_hadms=high_sens_hadms,
                config=config,
            )

    if table_stats is not None:
        table_stats["note/radiology.csv.gz"] = {
            "rows_scanned": rr_scanned,
            "rows_matched": rr_matched,
            "chunks_emitted": rr_emitted,
            "status": "ingested",
        }
