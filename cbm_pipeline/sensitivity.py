"""ICD-driven sensitivity tagging and role-based ACL assignment."""

import re
from typing import Dict, List, Set, Tuple

import pandas as pd

from cbm_pipeline.config import PipelineConfig, STANDARD_SECTIONS


# ICD-10: F01-F99 (mental/behavioral) or B20 (HIV)
ICD10_HIGH_SENS_RE = re.compile(r"^(?:B20|F(?:0[1-9]|[1-9][0-9]))")
# ICD-9: 290-319 (mental disorders) or 042 (HIV)
ICD9_HIGH_SENS_RE = re.compile(r"^(?:042|29[0-9]|30[0-9]|31[0-9])")


def is_high_sensitivity_icd(icd_code: str, icd_version: int) -> bool:
    """Return True if an ICD code indicates mental/behavioral or HIV sensitivity."""
    if not icd_code:
        return False
    code = str(icd_code).strip().upper()
    if int(icd_version) == 10:
        return bool(ICD10_HIGH_SENS_RE.match(code))
    if int(icd_version) == 9:
        return bool(ICD9_HIGH_SENS_RE.match(code))
    return False


def extract_high_sensitivity_admissions(
    config: PipelineConfig,
    cohort_hadm_ids: Set[int],
) -> Set[int]:
    """Stream diagnoses_icd.csv.gz in chunks and return hadm_ids with high-sensitivity ICDs."""
    high_sens_hadms: Set[int] = set()

    reader = pd.read_csv(
        config.diagnoses_icd_path,
        compression="gzip",
        usecols=["hadm_id", "icd_code", "icd_version"],
        dtype={
            "hadm_id": "int64",
            "icd_code": "string",
            "icd_version": "int8",
        },
        chunksize=config.chunksize * 10,
    )

    for chunk in reader:
        chunk = chunk[chunk["hadm_id"].isin(cohort_hadm_ids)]
        if chunk.empty:
            continue

        codes = chunk["icd_code"].fillna("").str.strip().str.upper()
        versions = chunk["icd_version"]

        is_icd10_hs = (versions == 10) & codes.str.match(ICD10_HIGH_SENS_RE, na=False)
        is_icd9_hs = (versions == 9) & codes.str.match(ICD9_HIGH_SENS_RE, na=False)
        matched = chunk.loc[is_icd10_hs | is_icd9_hs, "hadm_id"]
        if not matched.empty:
            high_sens_hadms.update(int(h) for h in matched.unique())

    return high_sens_hadms


def resolve_sensitivity_and_acl(
    is_high_sensitivity_admission: bool,
    section: str,
    role_acl: Dict[str, List[str]],
) -> Tuple[str, List[str]]:
    """Resolve chunk sensitivity_tier and allowed_roles from admission ICDs and section type.

    Rules:
    - "high-sensitivity" if the admission has F01-F99 / B20 (ICD-10) or 290-319 / 042 (ICD-9).
    - "standard" for routine sections (Allergies, Discharge Instructions) on non-high-sensitivity admissions.
    - "restricted" for narrative hospital course, medications, diagnosis, and radiology reports.
    """
    if is_high_sensitivity_admission:
        tier = "high-sensitivity"
    elif section in STANDARD_SECTIONS:
        tier = "standard"
    else:
        tier = "restricted"

    return tier, list(role_acl[tier])
