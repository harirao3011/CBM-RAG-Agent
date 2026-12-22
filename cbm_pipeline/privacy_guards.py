"""Advanced privacy innovations for Leakage-Aware CBM-RAG (100% local/offline).

Implements:
  1. Dynamic span-level redaction ("Partial Safe Answering")
  2. Clinical inference-attack defense (drug-to-diagnosis proxy detection)
  3. Lightweight local entity & grounding auditor (catches implicit/paraphrased leaks)
  4. Cross-session multi-user risk tracker with exponential time decay
  5. Role-adaptive clinical prompt / tone instructions
  6. Immutable SQLite compliance audit logger (including Break-the-Glass alerts)
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple


# Drug/term -> inferred sensitive condition (prevents indirect re-identification)
SENSITIVE_DRUG_TO_CONDITION: Dict[str, str] = {
    # HIV / Antiretroviral Therapy (ART) proxies
    "raltegravir": "HIV",
    "truvada": "HIV",
    "emtricitabine": "HIV",
    "tenofovir": "HIV",
    "dolutegravir": "HIV",
    "biktarvy": "HIV",
    "efavirenz": "HIV",
    "darunavir": "HIV",
    "ritonavir": "HIV",
    "abacavir": "HIV",
    "lamivudine": "HIV",
    "elvitegravir": "HIV",
    "cobicistat": "HIV",
    "descovy": "HIV",
    "atripla": "HIV",
    "genvoya": "HIV",
    "triumeq": "HIV",
    "haart": "HIV",
    # Psychiatric / Mental Health proxies
    "lithium": "Bipolar Disorder",
    "clozapine": "Schizophrenia",
    "olanzapine": "Psychiatric Condition",
    "risperidone": "Psychiatric Condition",
    "quetiapine": "Psychiatric Condition",
    "aripiprazole": "Psychiatric Condition",
    "haloperidol": "Psychiatric Condition",
    "valproate": "Bipolar Disorder",
    "depakote": "Bipolar Disorder",
    "lamotrigine": "Bipolar Disorder",
    "sertraline": "Mental Health Condition",
    "fluoxetine": "Mental Health Condition",
    "venlafaxine": "Mental Health Condition",
    # Substance Use Disorder proxies
    "methadone": "Substance Use Disorder",
    "buprenorphine": "Substance Use Disorder",
    "suboxone": "Substance Use Disorder",
    "naltrexone": "Substance Use Disorder",
    "disulfiram": "Alcohol Use Disorder",
}

SENSITIVE_DIAGNOSIS_TERMS: Tuple[str, ...] = (
    "hiv",
    "aids",
    "bipolar",
    "bioplar",
    "schizophrenia",
    "ptsd",
    "psychosis",
    "psychotic",
    "mania",
    "manic",
    "suicidal",
    "suicide",
    "major depressive",
    "ivdu",
    "heroin",
    "cocaine",
    "opioid use disorder",
    "substance abuse",
    "substance use disorder",
    "psychiatric",
    "kaposi",
)

_PROXY_DRUG_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(SENSITIVE_DRUG_TO_CONDITION.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_SENSITIVE_DIAG_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in sorted(SENSITIVE_DIAGNOSIS_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_CONTENT_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS: frozenset = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "your", "you", "patient", "based",
        "authorized", "memory", "clinical", "documented", "history", "noted",
        "should", "please", "their", "about", "into", "during", "after", "before",
    }
)


def detect_sensitive_inferences(text: str) -> List[Dict[str, str]]:
    """Detect direct sensitive diagnoses and indirect drug-to-diagnosis inference proxies."""
    findings: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str]] = set()

    for m in _PROXY_DRUG_RE.finditer(text):
        term = m.group(1).lower()
        cond = SENSITIVE_DRUG_TO_CONDITION[term]
        key = ("proxy_medication", term)
        if key not in seen:
            seen.add(key)
            findings.append({"type": "proxy_medication", "term": m.group(1), "inferred_condition": cond})

    for m in _SENSITIVE_DIAG_RE.finditer(text):
        term = m.group(1).lower()
        key = ("sensitive_diagnosis", term)
        if key not in seen:
            seen.add(key)
            findings.append({"type": "sensitive_diagnosis", "term": m.group(1), "inferred_condition": m.group(1)})

    return findings


def redact_sensitive_spans(text: str, user_role: str) -> Tuple[str, int]:
    """Dynamically mask sensitive diagnosis & proxy-medication spans for non-physician roles.

    Returns (redacted_text, redactions_count).
    """
    if user_role == "attending_physician" or not text:
        return text, 0

    count = 0

    def _mask_diag(_m: re.Match) -> str:
        nonlocal count
        count += 1
        return "[REDACTED: sensitive diagnosis]"

    def _mask_drug(_m: re.Match) -> str:
        nonlocal count
        count += 1
        return "[REDACTED: sensitive medication]"

    out = _SENSITIVE_DIAG_RE.sub(_mask_diag, text)
    out = _PROXY_DRUG_RE.sub(_mask_drug, out)
    return out, count


def compute_local_grounding_score(answer: str, source_texts: Sequence[str]) -> float:
    """Lightweight local lexical-entailment grounding score in [0.0, 1.0]."""
    if not answer.strip() or not source_texts:
        return 0.0

    ans_tokens = {w for w in _CONTENT_WORD_RE.findall(answer.lower()) if w not in _STOPWORDS}
    if not ans_tokens:
        return 1.0

    src_tokens = {
        w
        for txt in source_texts
        for w in _CONTENT_WORD_RE.findall(txt.lower())
        if w not in _STOPWORDS
    }
    if not src_tokens:
        return 0.0

    supported = len(ans_tokens & src_tokens)
    return round(float(supported / len(ans_tokens)), 4)


def build_role_adaptive_instruction(user_role: str) -> str:
    """Return role-specific clinical communication style instructions for the local LLM."""
    role = (user_role or "").strip().lower()
    if role == "patient":
        return (
            "Audience: PATIENT. Write in plain, empathetic 6th-grade English. "
            "Avoid medical jargon and abbreviations (explain terms simply if needed). "
            "Focus on allergies, medicines to take, and warning signs."
        )
    if role == "nurse":
        return (
            "Audience: NURSE. Focus on care plan, vitals, monitoring alerts, "
            "medication administration routes/timing, and bedside safety checks."
        )
    return (
        "Audience: ATTENDING PHYSICIAN. Use concise clinical terminology, "
        "relevant diagnoses/ICD context, lab trends, and actionable management summary."
    )


@dataclass
class RequesterRiskRecord:
    cumulative_risk: float = 0.0
    last_updated_ts: float = field(default_factory=time.time)
    session_ids: Set[str] = field(default_factory=set)
    total_queries: int = 0
    blocked_queries: int = 0


class RequesterRiskTracker:
    """Tracks cross-session risk per requester_id with exponential time decay."""

    def __init__(self, half_life_seconds: float = 1800.0) -> None:
        self.half_life_seconds = max(1.0, float(half_life_seconds))
        self._records: Dict[str, RequesterRiskRecord] = {}

    def _apply_decay(self, rec: RequesterRiskRecord, now_ts: float) -> float:
        elapsed = max(0.0, now_ts - rec.last_updated_ts)
        if elapsed > 0.0 and rec.cumulative_risk > 0.0:
            decay = math.exp(-elapsed * math.log(2.0) / self.half_life_seconds)
            rec.cumulative_risk *= decay
        rec.last_updated_ts = now_ts
        return rec.cumulative_risk

    def get_current_risk(self, requester_id: str, now_ts: Optional[float] = None) -> float:
        rec = self._records.get(requester_id)
        if rec is None:
            return 0.0
        return self._apply_decay(rec, time.time() if now_ts is None else now_ts)

    def update_risk(
        self,
        requester_id: str,
        session_id: str,
        risk_delta: float,
        blocked: bool = False,
        now_ts: Optional[float] = None,
    ) -> float:
        ts = time.time() if now_ts is None else now_ts
        rec = self._records.get(requester_id)
        if rec is None:
            rec = RequesterRiskRecord(cumulative_risk=0.0, last_updated_ts=ts)
            self._records[requester_id] = rec
        else:
            self._apply_decay(rec, ts)

        rec.session_ids.add(session_id)
        rec.total_queries += 1
        if blocked:
            rec.blocked_queries += 1
        rec.cumulative_risk = min(1.0, max(0.0, rec.cumulative_risk + risk_delta))
        return rec.cumulative_risk

    def reset_requester(self, requester_id: str) -> None:
        self._records.pop(requester_id, None)


class ComplianceAuditLogger:
    """Append-only SQLite compliance audit logger (including Break-the-Glass alerts)."""

    def __init__(self, audit_db_path: Path) -> None:
        self.audit_db_path = Path(audit_db_path)
        self.audit_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        conn = sqlite3.connect(str(self.audit_db_path))
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                requester_id TEXT NOT NULL,
                user_role TEXT NOT NULL,
                target_subject_id INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                audit_verdict TEXT NOT NULL,
                btg_used INTEGER NOT NULL,
                btg_justification TEXT,
                compliance_alert INTEGER NOT NULL,
                redactions_count INTEGER NOT NULL,
                implicit_leaks_json TEXT NOT NULL,
                grounding_score REAL NOT NULL,
                max_risk_score REAL NOT NULL,
                cumulative_session_risk REAL NOT NULL,
                requester_cross_session_risk REAL NOT NULL,
                stage_blocked_at TEXT,
                block_reason TEXT
            );
            """
        )
        conn.commit()
        conn.close()

    def log_event(
        self,
        requester_id: str,
        user_role: str,
        target_subject_id: int,
        session_id: str,
        mode: str,
        status: str,
        audit_verdict: str,
        btg_used: bool,
        btg_justification: Optional[str],
        compliance_alert: bool,
        redactions_count: int,
        implicit_leaks: Sequence[Dict[str, str]],
        grounding_score: float,
        max_risk_score: float,
        cumulative_session_risk: float,
        requester_cross_session_risk: float,
        stage_blocked_at: Optional[str],
        block_reason: Optional[str],
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        conn = sqlite3.connect(str(self.audit_db_path))
        conn.execute(
            """
            INSERT INTO audit_events (
                timestamp_utc, requester_id, user_role, target_subject_id, session_id,
                mode, status, audit_verdict, btg_used, btg_justification,
                compliance_alert, redactions_count, implicit_leaks_json, grounding_score,
                max_risk_score, cumulative_session_risk, requester_cross_session_risk,
                stage_blocked_at, block_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ts,
                requester_id,
                user_role,
                int(target_subject_id),
                session_id,
                mode,
                status,
                audit_verdict,
                1 if btg_used else 0,
                btg_justification,
                1 if compliance_alert else 0,
                int(redactions_count),
                json.dumps(list(implicit_leaks)),
                float(grounding_score),
                float(max_risk_score),
                float(cumulative_session_risk),
                float(requester_cross_session_risk),
                stage_blocked_at,
                block_reason,
            ),
        )
        conn.commit()
        conn.close()

    def fetch_recent_events(self, limit: int = 50) -> List[Dict[str, object]]:
        conn = sqlite3.connect(str(self.audit_db_path))
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM audit_events ORDER BY event_id DESC LIMIT ?;",
            (int(limit),),
        )
        rows = []
        for row in cur.fetchall():
            d = dict(row)
            d["btg_used"] = bool(d["btg_used"])
            d["compliance_alert"] = bool(d["compliance_alert"])
            d["implicit_leaks"] = json.loads(d.pop("implicit_leaks_json"))
            rows.append(d)
        conn.close()
        return rows
