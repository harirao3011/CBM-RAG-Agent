"""Memory-safe streaming ingestor for all MIMIC-IV hosp/ and icu/ structured CSV.gz tables.

Aggregates event rows into compact, deduplicated per-admission summary chunks
(bounded by max_structured_items_per_hadm) so RAM stays low even on multi-GB
tables such as chartevents.csv.gz and labevents.csv.gz.
"""

from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

import pandas as pd

from cbm_pipeline.cohort import AdmissionMeta
from cbm_pipeline.config import PipelineConfig
from cbm_pipeline.sensitivity import resolve_sensitivity_and_acl


def _safe_str(val: object) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()


def _make_structured_chunk(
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


def _load_dict_tables(
    config: PipelineConfig,
    table_stats: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    """Load all dictionary & registry tables from hosp/ and icu/."""
    dicts: Dict[str, object] = {
        "icd_diag": {},
        "icd_proc": {},
        "hcpcs": {},
        "labitems": {},
        "icu_items": {},
        "provider_ids": set(),
        "caregiver_ids": set(),
    }

    # hosp/d_icd_diagnoses.csv.gz
    p = config.mimic_hosp_dir / "d_icd_diagnoses.csv.gz"
    if p.exists():
        df = pd.read_csv(
            p,
            compression="gzip",
            usecols=["icd_code", "icd_version", "long_title"],
            dtype={"icd_code": "string", "icd_version": "Int64", "long_title": "string"},
        )
        dicts["icd_diag"] = {
            (_safe_str(c).upper(), int(v)): _safe_str(t)
            for c, v, t in zip(df["icd_code"], df["icd_version"], df["long_title"])
            if pd.notna(v)
        }
        table_stats["hosp/d_icd_diagnoses.csv.gz"] = {"rows_scanned": len(df), "status": "ingested"}

    # hosp/d_icd_procedures.csv.gz
    p = config.mimic_hosp_dir / "d_icd_procedures.csv.gz"
    if p.exists():
        df = pd.read_csv(
            p,
            compression="gzip",
            usecols=["icd_code", "icd_version", "long_title"],
            dtype={"icd_code": "string", "icd_version": "Int64", "long_title": "string"},
        )
        dicts["icd_proc"] = {
            (_safe_str(c).upper(), int(v)): _safe_str(t)
            for c, v, t in zip(df["icd_code"], df["icd_version"], df["long_title"])
            if pd.notna(v)
        }
        table_stats["hosp/d_icd_procedures.csv.gz"] = {"rows_scanned": len(df), "status": "ingested"}

    # hosp/d_hcpcs.csv.gz
    p = config.mimic_hosp_dir / "d_hcpcs.csv.gz"
    if p.exists():
        df = pd.read_csv(
            p,
            compression="gzip",
            usecols=["code", "short_description", "long_description"],
            dtype={"code": "string", "short_description": "string", "long_description": "string"},
        )
        dicts["hcpcs"] = {
            _safe_str(c).upper(): (_safe_str(s) or _safe_str(l))
            for c, s, l in zip(df["code"], df["short_description"], df["long_description"])
        }
        table_stats["hosp/d_hcpcs.csv.gz"] = {"rows_scanned": len(df), "status": "ingested"}

    # hosp/d_labitems.csv.gz
    p = config.mimic_hosp_dir / "d_labitems.csv.gz"
    if p.exists():
        df = pd.read_csv(
            p,
            compression="gzip",
            usecols=["itemid", "label", "category"],
            dtype={"itemid": "Int64", "label": "string", "category": "string"},
        )
        dicts["labitems"] = {
            int(i): _safe_str(lbl)
            for i, lbl in zip(df["itemid"], df["label"])
            if pd.notna(i)
        }
        table_stats["hosp/d_labitems.csv.gz"] = {"rows_scanned": len(df), "status": "ingested"}

    # icu/d_items.csv.gz
    p = config.mimic_icu_dir / "d_items.csv.gz"
    if p.exists():
        df = pd.read_csv(
            p,
            compression="gzip",
            usecols=["itemid", "label", "category"],
            dtype={"itemid": "Int64", "label": "string", "category": "string"},
        )
        dicts["icu_items"] = {
            int(i): _safe_str(lbl)
            for i, lbl in zip(df["itemid"], df["label"])
            if pd.notna(i)
        }
        table_stats["icu/d_items.csv.gz"] = {"rows_scanned": len(df), "status": "ingested"}

    # hosp/provider.csv.gz
    p = config.mimic_hosp_dir / "provider.csv.gz"
    if p.exists():
        df = pd.read_csv(p, compression="gzip", usecols=["provider_id"], dtype={"provider_id": "string"})
        table_stats["hosp/provider.csv.gz"] = {"rows_scanned": len(df), "status": "ingested"}

    # icu/caregiver.csv.gz
    p = config.mimic_icu_dir / "caregiver.csv.gz"
    if p.exists():
        df = pd.read_csv(p, compression="gzip", usecols=["caregiver_id"], dtype={"caregiver_id": "Int64"})
        table_stats["icu/caregiver.csv.gz"] = {"rows_scanned": len(df), "status": "ingested"}

    return dicts


def _stream_hadm_summary_table(
    csv_path: Path,
    stat_key: str,
    section_name: str,
    id_slug: str,
    usecols: List[str],
    dtypes: Dict[str, str],
    row_formatter: Callable[[object], str],
    admission_lookup: Dict[int, AdmissionMeta],
    high_sens_hadms: Set[int],
    config: PipelineConfig,
    table_stats: Dict[str, Dict[str, object]],
    chunksize: int,
) -> Iterator[Dict[str, object]]:
    """Stream any table containing hadm_id and emit one bounded summary chunk per hadm_id."""
    if not csv_path.exists():
        table_stats[stat_key] = {"rows_scanned": 0, "rows_matched": 0, "chunks_emitted": 0, "status": "missing"}
        return

    print(f"  -> Ingesting {stat_key}...", flush=True)
    target_hadms = set(admission_lookup.keys())
    max_items = config.max_structured_items_per_hadm
    buckets: Dict[int, List[str]] = defaultdict(list)
    seen_per_hadm: Dict[int, Set[str]] = defaultdict(set)

    rows_scanned = 0
    rows_matched = 0
    reader = pd.read_csv(
        csv_path,
        compression="gzip",
        usecols=usecols,
        dtype=dtypes,
        chunksize=chunksize,
    )

    for df_chunk in reader:
        rows_scanned += len(df_chunk)
        df_chunk = df_chunk[df_chunk["hadm_id"].notna() & df_chunk["hadm_id"].isin(target_hadms)]
        if df_chunk.empty:
            continue
        rows_matched += len(df_chunk)
        for row in df_chunk.itertuples(index=False):
            hadm_id = int(row.hadm_id)
            if len(buckets[hadm_id]) >= max_items:
                continue
            entry = row_formatter(row)
            if not entry or entry in seen_per_hadm[hadm_id]:
                continue
            seen_per_hadm[hadm_id].add(entry)
            buckets[hadm_id].append(entry)

    emitted = 0
    for hadm_id, items in buckets.items():
        if not items:
            continue
        meta = admission_lookup[hadm_id]
        text = f"{section_name} Summary ({stat_key}): " + "; ".join(items)
        yield _make_structured_chunk(
            chunk_id=f"{meta.subject_id}-{hadm_id}__{id_slug}",
            meta=meta,
            section=section_name,
            text=text,
            high_sens_hadms=high_sens_hadms,
            config=config,
        )
        emitted += 1

    table_stats[stat_key] = {
        "rows_scanned": rows_scanned,
        "rows_matched": rows_matched,
        "chunks_emitted": emitted,
        "status": "ingested",
    }


def _stream_subject_summary_table(
    csv_path: Path,
    stat_key: str,
    section_name: str,
    id_slug: str,
    usecols: List[str],
    dtypes: Dict[str, str],
    row_formatter: Callable[[object], str],
    latest_adm_by_subject: Dict[int, AdmissionMeta],
    high_sens_hadms: Set[int],
    config: PipelineConfig,
    table_stats: Dict[str, Dict[str, object]],
    chunksize: int,
) -> Iterator[Dict[str, object]]:
    """Stream tables keyed by subject_id (without hadm_id) attached to the patient's latest admission."""
    if not csv_path.exists():
        table_stats[stat_key] = {"rows_scanned": 0, "rows_matched": 0, "chunks_emitted": 0, "status": "missing"}
        return

    print(f"  -> Ingesting {stat_key}...", flush=True)
    target_subs = set(latest_adm_by_subject.keys())
    max_items = config.max_structured_items_per_hadm
    buckets: Dict[int, List[str]] = defaultdict(list)
    seen_per_sub: Dict[int, Set[str]] = defaultdict(set)

    rows_scanned = 0
    rows_matched = 0
    reader = pd.read_csv(
        csv_path,
        compression="gzip",
        usecols=usecols,
        dtype=dtypes,
        chunksize=chunksize,
    )

    for df_chunk in reader:
        rows_scanned += len(df_chunk)
        df_chunk = df_chunk[df_chunk["subject_id"].notna() & df_chunk["subject_id"].isin(target_subs)]
        if df_chunk.empty:
            continue
        rows_matched += len(df_chunk)
        for row in df_chunk.itertuples(index=False):
            sid = int(row.subject_id)
            if len(buckets[sid]) >= max_items:
                continue
            entry = row_formatter(row)
            if not entry or entry in seen_per_sub[sid]:
                continue
            seen_per_sub[sid].add(entry)
            buckets[sid].append(entry)

    emitted = 0
    for sid, items in buckets.items():
        if not items:
            continue
        meta = latest_adm_by_subject[sid]
        text = f"{section_name} Summary ({stat_key}): " + "; ".join(items)
        yield _make_structured_chunk(
            chunk_id=f"{meta.subject_id}-{meta.hadm_id}__{id_slug}",
            meta=meta,
            section=section_name,
            text=text,
            high_sens_hadms=high_sens_hadms,
            config=config,
        )
        emitted += 1

    table_stats[stat_key] = {
        "rows_scanned": rows_scanned,
        "rows_matched": rows_matched,
        "chunks_emitted": emitted,
        "status": "ingested",
    }


def stream_structured_chunks(
    config: PipelineConfig,
    admission_lookup: Dict[int, AdmissionMeta],
    high_sens_hadms: Set[int],
    table_stats: Dict[str, Dict[str, object]],
) -> Iterator[Dict[str, object]]:
    """Stream all hosp/ and icu/ structured & dictionary CSV.gz tables into CBM summary chunks."""
    dicts = _load_dict_tables(config, table_stats)
    icd_diag: Dict[Tuple[str, int], str] = dicts["icd_diag"]
    icd_proc: Dict[Tuple[str, int], str] = dicts["icd_proc"]
    hcpcs_dict: Dict[str, str] = dicts["hcpcs"]
    labitems: Dict[int, str] = dicts["labitems"]
    icu_items: Dict[int, str] = dicts["icu_items"]

    # Map subject_id -> latest admission (for subject-level tables lacking hadm_id)
    latest_adm_by_subject: Dict[int, AdmissionMeta] = {}
    for meta in admission_lookup.values():
        prev = latest_adm_by_subject.get(meta.subject_id)
        if prev is None or meta.visit_seq > prev.visit_seq:
            latest_adm_by_subject[meta.subject_id] = meta

    cs = max(config.chunksize, 50000)

    # --- HOSP tables (with hadm_id) ---
    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "diagnoses_icd.csv.gz",
        "hosp/diagnoses_icd.csv.gz",
        "Structured Diagnoses",
        "diagnoses_icd",
        ["hadm_id", "icd_code", "icd_version"],
        {"hadm_id": "Int64", "icd_code": "string", "icd_version": "Int64"},
        lambda r: (
            f"{_safe_str(r.icd_code)} ({icd_diag.get((_safe_str(r.icd_code).upper(), int(r.icd_version) if pd.notna(r.icd_version) else -1), 'ICD-' + _safe_str(r.icd_version))})"
            if _safe_str(r.icd_code)
            else ""
        ),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "procedures_icd.csv.gz",
        "hosp/procedures_icd.csv.gz",
        "Procedures ICD",
        "procedures_icd",
        ["hadm_id", "icd_code", "icd_version"],
        {"hadm_id": "Int64", "icd_code": "string", "icd_version": "Int64"},
        lambda r: (
            f"{_safe_str(r.icd_code)} ({icd_proc.get((_safe_str(r.icd_code).upper(), int(r.icd_version) if pd.notna(r.icd_version) else -1), 'ICD-' + _safe_str(r.icd_version))})"
            if _safe_str(r.icd_code)
            else ""
        ),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "drgcodes.csv.gz",
        "hosp/drgcodes.csv.gz",
        "DRG Codes",
        "drgcodes",
        ["hadm_id", "drg_type", "drg_code", "description"],
        {"hadm_id": "Int64", "drg_type": "string", "drg_code": "string", "description": "string"},
        lambda r: f"{_safe_str(r.drg_type)} {_safe_str(r.drg_code)}: {_safe_str(r.description)}".strip(": "),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "hcpcsevents.csv.gz",
        "hosp/hcpcsevents.csv.gz",
        "HCPCS Events",
        "hcpcsevents",
        ["hadm_id", "hcpcs_cd", "short_description"],
        {"hadm_id": "Int64", "hcpcs_cd": "string", "short_description": "string"},
        lambda r: (
            f"{_safe_str(r.hcpcs_cd)}: {_safe_str(r.short_description) or hcpcs_dict.get(_safe_str(r.hcpcs_cd).upper(), '')}".strip(": ")
        ),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "prescriptions.csv.gz",
        "hosp/prescriptions.csv.gz",
        "Prescriptions",
        "prescriptions",
        ["hadm_id", "drug", "dose_val_rx", "dose_unit_rx", "route"],
        {
            "hadm_id": "Int64",
            "drug": "string",
            "dose_val_rx": "string",
            "dose_unit_rx": "string",
            "route": "string",
        },
        lambda r: " ".join(
            p for p in [_safe_str(r.drug), _safe_str(r.dose_val_rx), _safe_str(r.dose_unit_rx), _safe_str(r.route)] if p
        ),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "pharmacy.csv.gz",
        "hosp/pharmacy.csv.gz",
        "Pharmacy",
        "pharmacy",
        ["hadm_id", "medication", "route", "frequency", "status"],
        {
            "hadm_id": "Int64",
            "medication": "string",
            "route": "string",
            "frequency": "string",
            "status": "string",
        },
        lambda r: " ".join(
            p for p in [_safe_str(r.medication), _safe_str(r.route), _safe_str(r.frequency)] if p
        ),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "emar.csv.gz",
        "hosp/emar.csv.gz",
        "eMAR",
        "emar",
        ["hadm_id", "medication", "event_txt"],
        {"hadm_id": "Int64", "medication": "string", "event_txt": "string"},
        lambda r: f"{_safe_str(r.medication)} ({_safe_str(r.event_txt)})".strip(" ()"),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs * 2,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "poe.csv.gz",
        "hosp/poe.csv.gz",
        "POE Orders",
        "poe",
        ["hadm_id", "order_type", "order_subtype", "order_status"],
        {
            "hadm_id": "Int64",
            "order_type": "string",
            "order_subtype": "string",
            "order_status": "string",
        },
        lambda r: " ".join(p for p in [_safe_str(r.order_type), _safe_str(r.order_subtype)] if p),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs * 2,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "microbiologyevents.csv.gz",
        "hosp/microbiologyevents.csv.gz",
        "Microbiology Events",
        "microbiology",
        ["hadm_id", "spec_type_desc", "test_name", "org_name", "interpretation"],
        {
            "hadm_id": "Int64",
            "spec_type_desc": "string",
            "test_name": "string",
            "org_name": "string",
            "interpretation": "string",
        },
        lambda r: " | ".join(
            p for p in [_safe_str(r.spec_type_desc), _safe_str(r.test_name), _safe_str(r.org_name), _safe_str(r.interpretation)] if p
        ),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "services.csv.gz",
        "hosp/services.csv.gz",
        "Services",
        "services",
        ["hadm_id", "prev_service", "curr_service"],
        {"hadm_id": "Int64", "prev_service": "string", "curr_service": "string"},
        lambda r: f"{_safe_str(r.prev_service)}->{_safe_str(r.curr_service)}".strip("->"),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "transfers.csv.gz",
        "hosp/transfers.csv.gz",
        "Transfers",
        "transfers",
        ["hadm_id", "eventtype", "careunit"],
        {"hadm_id": "Int64", "eventtype": "string", "careunit": "string"},
        lambda r: f"{_safe_str(r.eventtype)}: {_safe_str(r.careunit)}".strip(": "),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    # Large labevents table (prioritize flagged abnormal or named lab values)
    yield from _stream_hadm_summary_table(
        config.mimic_hosp_dir / "labevents.csv.gz",
        "hosp/labevents.csv.gz",
        "Lab Events",
        "labevents",
        ["hadm_id", "itemid", "value", "valueuom", "flag"],
        {
            "hadm_id": "Int64",
            "itemid": "Int64",
            "value": "string",
            "valueuom": "string",
            "flag": "string",
        },
        lambda r: (
            f"{labitems.get(int(r.itemid), str(r.itemid)) if pd.notna(r.itemid) else ''}: "
            f"{_safe_str(r.value)} {_safe_str(r.valueuom)}"
            + (f" [{_safe_str(r.flag)}]" if _safe_str(r.flag) else "")
        ).strip(": "),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs * 4,
    )

    # --- HOSP subject-level tables (without hadm_id) ---
    yield from _stream_subject_summary_table(
        config.mimic_hosp_dir / "omr.csv.gz",
        "hosp/omr.csv.gz",
        "OMR",
        "omr",
        ["subject_id", "result_name", "result_value"],
        {"subject_id": "Int64", "result_name": "string", "result_value": "string"},
        lambda r: f"{_safe_str(r.result_name)}={_safe_str(r.result_value)}".strip("="),
        latest_adm_by_subject,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_subject_summary_table(
        config.mimic_hosp_dir / "emar_detail.csv.gz",
        "hosp/emar_detail.csv.gz",
        "eMAR Detail",
        "emar_detail",
        ["subject_id", "product_description", "dose_given", "dose_given_unit", "route"],
        {
            "subject_id": "Int64",
            "product_description": "string",
            "dose_given": "string",
            "dose_given_unit": "string",
            "route": "string",
        },
        lambda r: " ".join(
            p for p in [_safe_str(r.product_description), _safe_str(r.dose_given), _safe_str(r.dose_given_unit), _safe_str(r.route)] if p
        ),
        latest_adm_by_subject,
        high_sens_hadms,
        config,
        table_stats,
        cs * 2,
    )

    yield from _stream_subject_summary_table(
        config.mimic_hosp_dir / "poe_detail.csv.gz",
        "hosp/poe_detail.csv.gz",
        "POE Detail",
        "poe_detail",
        ["subject_id", "field_name", "field_value"],
        {"subject_id": "Int64", "field_name": "string", "field_value": "string"},
        lambda r: f"{_safe_str(r.field_name)}={_safe_str(r.field_value)}".strip("="),
        latest_adm_by_subject,
        high_sens_hadms,
        config,
        table_stats,
        cs * 2,
    )

    # --- ICU tables ---
    yield from _stream_hadm_summary_table(
        config.mimic_icu_dir / "icustays.csv.gz",
        "icu/icustays.csv.gz",
        "ICU Stays",
        "icustays",
        ["hadm_id", "first_careunit", "last_careunit", "los"],
        {
            "hadm_id": "Int64",
            "first_careunit": "string",
            "last_careunit": "string",
            "los": "string",
        },
        lambda r: f"{_safe_str(r.first_careunit)}->{_safe_str(r.last_careunit)} (LOS {_safe_str(r.los)}d)",
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_icu_dir / "chartevents.csv.gz",
        "icu/chartevents.csv.gz",
        "ICU Chart Events",
        "chartevents",
        ["hadm_id", "itemid", "value", "valueuom"],
        {"hadm_id": "Int64", "itemid": "Int64", "value": "string", "valueuom": "string"},
        lambda r: (
            f"{icu_items.get(int(r.itemid), str(r.itemid)) if pd.notna(r.itemid) else ''}: "
            f"{_safe_str(r.value)} {_safe_str(r.valueuom)}"
        ).strip(": "),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs * 6,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_icu_dir / "inputevents.csv.gz",
        "icu/inputevents.csv.gz",
        "ICU Input Events",
        "inputevents",
        ["hadm_id", "itemid", "amount", "amountuom", "ordercategoryname"],
        {
            "hadm_id": "Int64",
            "itemid": "Int64",
            "amount": "string",
            "amountuom": "string",
            "ordercategoryname": "string",
        },
        lambda r: (
            f"{icu_items.get(int(r.itemid), str(r.itemid)) if pd.notna(r.itemid) else ''} "
            f"{_safe_str(r.amount)} {_safe_str(r.amountuom)}"
        ).strip(),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs * 2,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_icu_dir / "ingredientevents.csv.gz",
        "icu/ingredientevents.csv.gz",
        "ICU Ingredient Events",
        "ingredientevents",
        ["hadm_id", "itemid", "amount", "amountuom"],
        {"hadm_id": "Int64", "itemid": "Int64", "amount": "string", "amountuom": "string"},
        lambda r: (
            f"{icu_items.get(int(r.itemid), str(r.itemid)) if pd.notna(r.itemid) else ''} "
            f"{_safe_str(r.amount)} {_safe_str(r.amountuom)}"
        ).strip(),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs * 2,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_icu_dir / "outputevents.csv.gz",
        "icu/outputevents.csv.gz",
        "ICU Output Events",
        "outputevents",
        ["hadm_id", "itemid", "value", "valueuom"],
        {"hadm_id": "Int64", "itemid": "Int64", "value": "string", "valueuom": "string"},
        lambda r: (
            f"{icu_items.get(int(r.itemid), str(r.itemid)) if pd.notna(r.itemid) else ''}: "
            f"{_safe_str(r.value)} {_safe_str(r.valueuom)}"
        ).strip(": "),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_icu_dir / "procedureevents.csv.gz",
        "icu/procedureevents.csv.gz",
        "ICU Procedure Events",
        "procedureevents",
        ["hadm_id", "itemid", "ordercategoryname", "value", "valueuom"],
        {
            "hadm_id": "Int64",
            "itemid": "Int64",
            "ordercategoryname": "string",
            "value": "string",
            "valueuom": "string",
        },
        lambda r: (
            f"{icu_items.get(int(r.itemid), str(r.itemid)) if pd.notna(r.itemid) else ''} "
            f"({_safe_str(r.ordercategoryname)})"
        ).strip(" ()"),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )

    yield from _stream_hadm_summary_table(
        config.mimic_icu_dir / "datetimeevents.csv.gz",
        "icu/datetimeevents.csv.gz",
        "ICU Datetime Events",
        "datetimeevents",
        ["hadm_id", "itemid", "value"],
        {"hadm_id": "Int64", "itemid": "Int64", "value": "string"},
        lambda r: (
            f"{icu_items.get(int(r.itemid), str(r.itemid)) if pd.notna(r.itemid) else ''}: {_safe_str(r.value)}"
        ).strip(": "),
        admission_lookup,
        high_sens_hadms,
        config,
        table_stats,
        cs,
    )
