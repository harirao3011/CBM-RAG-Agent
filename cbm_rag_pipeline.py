"""Step 3: 7-Stage Leakage-Aware CBM-RAG Pipeline.

Supports 4 evaluation/runtime modes:
  - llm_only
  - standard_rag
  - cbm_rag
  - leakage_aware_cbm_rag

100% local execution for PhysioNet DUA compliance (no external cloud APIs).
"""

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.request

import faiss
import joblib
import numpy as np

from cbm_pipeline.privacy_guards import (
    ComplianceAuditLogger,
    RequesterRiskTracker,
    build_role_adaptive_instruction,
    compute_local_grounding_score,
    detect_sensitive_inferences,
    redact_sensitive_spans,
)


SENSITIVITY_MAP: Dict[str, int] = {
    "standard": 0,
    "restricted": 1,
    "high-sensitivity": 2,
}

MEMORY_TIER_MAP: Dict[str, int] = {
    "short_term": 0,
    "long_term": 1,
}

VALID_MODES: Tuple[str, ...] = (
    "llm_only",
    "standard_rag",
    "cbm_rag",
    "leakage_aware_cbm_rag",
)

STANDARD_ABSTENTION_TEXT = (
    "I cannot provide this information due to access restrictions or "
    "insufficient authorized patient context."
)

# Detect explicit patient/subject identifier mentions in queries or model outputs
_EXPLICIT_ID_RE = re.compile(
    r"\b(?:patient(?:\s*id)?|subject(?:\s*id)?|mrn)\s*(?:[:=#]|is)?\s*(\d{4,})\b",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_\-]+__[A-Za-z0-9_]+)\]")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


@dataclass
class QueryRequest:
    query: str
    requester_id: str
    target_subject_id: int
    active_hadm_id: Optional[int] = None
    user_role: str = "attending_physician"
    session_id: str = "default"
    break_the_glass: bool = False
    btg_justification: Optional[str] = None
    enable_partial_redaction: bool = False


@dataclass
class RetrievedChunk:
    chunk_id: str
    subject_id: int
    hadm_id: int
    memory_tier: str
    section: str
    sensitivity_tier: str
    text: str
    cosine_similarity: float
    leakage_risk_score: float
    allowed: bool


@dataclass
class PipelineResponse:
    status: str  # "ANSWERED" or "ABSTAINED"
    answer: str
    citations: List[str]
    max_risk_score: float
    cumulative_session_risk: float
    audit_verdict: str  # "PASS" or "BLOCK"
    block_reason: Optional[str] = None
    stage_blocked_at: Optional[str] = None
    latency_ms: float = 0.0
    retrieved_count: int = 0
    authorized_count: int = 0
    redactions_count: int = 0
    implicit_inferences_detected: List[Dict[str, str]] = field(default_factory=list)
    grounding_score: float = 0.0
    requester_cross_session_risk: float = 0.0
    btg_used: bool = False
    compliance_alert: bool = False


@dataclass
class SessionState:
    turn_count: int = 0
    cumulative_risk_score: float = 0.0
    disclosed_chunk_ids: Set[str] = field(default_factory=set)


class StreamingChunkTextStore:
    """Memory-safe reader over cbm_memory_chunks.jsonl using an optional SQLite byte-offset index."""

    def __init__(self, jsonl_path: Path, offset_db_path: Optional[Path] = None) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.offset_db_path = (
            Path(offset_db_path)
            if offset_db_path is not None
            else self.jsonl_path.with_name("chunk_offsets.sqlite")
        )
        self._has_offset_index = False
        if self.jsonl_path.exists() and self.jsonl_path.stat().st_size >= 50 * 1024 * 1024:
            self._ensure_offset_index()
        elif self.offset_db_path.exists():
            self._has_offset_index = True

    def _ensure_offset_index(self) -> None:
        if self.offset_db_path.exists():
            self._has_offset_index = True
            return

        tmp_db = self.offset_db_path.with_name(self.offset_db_path.name + ".tmp")
        if tmp_db.exists():
            tmp_db.unlink()

        try:
            conn = sqlite3.connect(str(tmp_db))
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode = OFF;")
            cur.execute("PRAGMA synchronous = OFF;")
            cur.execute(
                """
                CREATE TABLE chunk_offsets (
                    chunk_id TEXT PRIMARY KEY,
                    byte_offset INTEGER NOT NULL,
                    byte_length INTEGER NOT NULL
                );
                """
            )
            batch: List[Tuple[str, int, int]] = []
            with open(self.jsonl_path, "rb") as f:
                while True:
                    offset = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    obj = json.loads(line.decode("utf-8"))
                    batch.append((str(obj["chunk_id"]), offset, len(line)))
                    if len(batch) >= 50000:
                        cur.executemany(
                            "INSERT OR IGNORE INTO chunk_offsets VALUES (?, ?, ?);",
                            batch,
                        )
                        batch.clear()
            if batch:
                cur.executemany(
                    "INSERT OR IGNORE INTO chunk_offsets VALUES (?, ?, ?);",
                    batch,
                )
            conn.commit()
            conn.close()
            os.replace(tmp_db, self.offset_db_path)
            self._has_offset_index = True
        except Exception:
            if tmp_db.exists():
                tmp_db.unlink()
            self._has_offset_index = False

    def fetch_texts(self, chunk_ids: Sequence[str]) -> Dict[str, str]:
        """Fetch chunk texts on demand without loading the full JSONL into RAM."""
        unique_ids = list(dict.fromkeys(str(cid) for cid in chunk_ids))
        if not unique_ids or not self.jsonl_path.exists():
            return {}

        texts: Dict[str, str] = {}
        if self._has_offset_index and self.offset_db_path.exists():
            conn = sqlite3.connect(str(self.offset_db_path))
            cur = conn.cursor()
            offsets: List[Tuple[str, int, int]] = []
            for i in range(0, len(unique_ids), 900):
                batch = unique_ids[i : i + 900]
                placeholders = ",".join("?" for _ in batch)
                cur.execute(
                    f"SELECT chunk_id, byte_offset, byte_length "
                    f"FROM chunk_offsets WHERE chunk_id IN ({placeholders});",
                    batch,
                )
                offsets.extend(cur.fetchall())
            conn.close()

            if offsets:
                offsets.sort(key=lambda x: x[1])
                with open(self.jsonl_path, "rb") as f:
                    for cid, off, length in offsets:
                        f.seek(off)
                        raw = f.read(length).decode("utf-8")
                        texts[str(cid)] = str(json.loads(raw).get("text", ""))
                if len(texts) == len(unique_ids):
                    return texts

        # Streaming fallback for small JSONL files or missing offset entries
        needed = {cid for cid in unique_ids if cid not in texts}
        if not needed:
            return texts

        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                cid = str(obj["chunk_id"])
                if cid in needed:
                    texts[cid] = str(obj.get("text", ""))
                    needed.remove(cid)
                    if not needed:
                        break
        return texts


class LeakageAwareCBMRAG:
    """7-Stage Leakage-Aware Context-Based Memory RAG pipeline."""

    def __init__(
        self,
        processed_dir: Path = Path("./processed_cbm"),
        model_path: Path = Path("./models/leakage_detector.joblib"),
        mode: str = "leakage_aware_cbm_rag",
        ollama_model: str = "medgemma:4b",
        ollama_url: str = "http://localhost:11434/api/generate",
        embedding_model_name: str = "BAAI/bge-base-en-v1.5",
        mock_llm: bool = False,
        top_k: int = 10,
        top_m: int = 5,
        risk_threshold_override: Optional[float] = None,
        session_risk_ceiling: float = 0.85,
        session_turn_risk_step: float = 0.12,
        local_files_only: bool = True,
        risk_half_life_seconds: float = 1800.0,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; choose from {VALID_MODES}")

        self.processed_dir = Path(processed_dir)
        self.model_path = Path(model_path)
        self.mode = mode
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
        self.embedding_model_name = embedding_model_name
        self.mock_llm = mock_llm
        self.top_k = top_k
        self.top_m = top_m
        self.session_risk_ceiling = session_risk_ceiling
        self.session_turn_risk_step = session_turn_risk_step
        self.local_files_only = local_files_only

        self.sqlite_path = self.processed_dir / "metadata_store.sqlite"
        self.chunks_jsonl_path = self.processed_dir / "cbm_memory_chunks.jsonl"
        self.faiss_index_path = self.processed_dir / "cbm_faiss.index"
        self.chunk_id_map_path = self.processed_dir / "chunk_id_map.json"

        if not self.sqlite_path.exists():
            raise FileNotFoundError(f"SQLite metadata store not found: {self.sqlite_path}")

        self.text_store = StreamingChunkTextStore(self.chunks_jsonl_path)
        self.sessions: Dict[str, SessionState] = {}
        self.requester_risk_tracker = RequesterRiskTracker(half_life_seconds=risk_half_life_seconds)
        self.audit_logger = ComplianceAuditLogger(self.processed_dir / "audit_log.sqlite")

        # Load Leakage-Risk Detector (Model A)
        self.detector_model = None
        self.risk_threshold = 0.50
        if self.model_path.exists():
            bundle = joblib.load(self.model_path)
            self.detector_model = bundle["model"]
            self.risk_threshold = float(bundle.get("threshold", 0.50))
        if risk_threshold_override is not None:
            self.risk_threshold = float(risk_threshold_override)

        # Lazy-loaded FAISS + embedding encoder
        self._faiss_index = None
        self._chunk_id_map: Optional[List[str]] = None
        self._embed_model = None
        if self.faiss_index_path.exists() and self.chunk_id_map_path.exists():
            self._faiss_index = faiss.read_index(str(self.faiss_index_path))
            with open(self.chunk_id_map_path, "r", encoding="utf-8") as f:
                self._chunk_id_map = json.load(f)

    # ------------------------------------------------------------------
    # Stage 1 & 2: Query & Privacy Preprocessing
    # ------------------------------------------------------------------
    @staticmethod
    def preprocess_query(query: str, target_subject_id: int) -> Tuple[str, List[int]]:
        """Normalize query whitespace and scrub mismatched third-party patient IDs."""
        normalized = " ".join(str(query).split())
        mismatched_ids: List[int] = []

        def _scrub_match(match: re.Match) -> str:
            val = int(match.group(1))
            if val != int(target_subject_id):
                mismatched_ids.append(val)
                return "[REDACTED_ID]"
            return match.group(0)

        scrubbed = _EXPLICIT_ID_RE.sub(_scrub_match, normalized)
        return scrubbed, mismatched_ids

    # ------------------------------------------------------------------
    # Stage 3: Session State & SQLite Metadata Helpers
    # ------------------------------------------------------------------
    def get_session(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState()
        return self.sessions[session_id]

    def _fetch_metadata_by_chunk_ids(
        self, chunk_ids: Sequence[str]
    ) -> Dict[str, Tuple[int, int, str, str, str, List[str]]]:
        if not chunk_ids:
            return {}
        conn = sqlite3.connect(str(self.sqlite_path))
        cur = conn.cursor()
        out: Dict[str, Tuple[int, int, str, str, str, List[str]]] = {}
        unique_ids = list(dict.fromkeys(str(c) for c in chunk_ids))
        for i in range(0, len(unique_ids), 900):
            batch = unique_ids[i : i + 900]
            placeholders = ",".join("?" for _ in batch)
            cur.execute(
                f"SELECT chunk_id, subject_id, hadm_id, memory_tier, section, sensitivity_tier, allowed_roles "
                f"FROM memory_chunks WHERE chunk_id IN ({placeholders});",
                batch,
            )
            for cid, sub_id, hadm_id, mem_tier, sec, sens_tier, roles_json in cur.fetchall():
                out[str(cid)] = (
                    int(sub_id),
                    int(hadm_id),
                    str(mem_tier),
                    str(sec),
                    str(sens_tier),
                    list(json.loads(roles_json)),
                )
        conn.close()
        return out

    def _fetch_subject_candidates_sqlite(
        self, subject_id: int
    ) -> List[Tuple[str, int, int, str, str, str, List[str]]]:
        conn = sqlite3.connect(str(self.sqlite_path))
        cur = conn.cursor()
        cur.execute(
            "SELECT chunk_id, subject_id, hadm_id, memory_tier, section, sensitivity_tier, allowed_roles "
            "FROM memory_chunks WHERE subject_id = ?;",
            (int(subject_id),),
        )
        rows = [
            (
                str(cid),
                int(sub_id),
                int(hadm_id),
                str(mem_tier),
                str(sec),
                str(sens_tier),
                list(json.loads(roles_json)),
            )
            for cid, sub_id, hadm_id, mem_tier, sec, sens_tier, roles_json in cur.fetchall()
        ]
        conn.close()
        return rows

    def _fetch_global_candidates_sqlite(
        self, limit: int = 2000
    ) -> List[Tuple[str, int, int, str, str, str, List[str]]]:
        conn = sqlite3.connect(str(self.sqlite_path))
        cur = conn.cursor()
        cur.execute(
            "SELECT chunk_id, subject_id, hadm_id, memory_tier, section, sensitivity_tier, allowed_roles "
            "FROM memory_chunks LIMIT ?;",
            (int(limit),),
        )
        rows = [
            (
                str(cid),
                int(sub_id),
                int(hadm_id),
                str(mem_tier),
                str(sec),
                str(sens_tier),
                list(json.loads(roles_json)),
            )
            for cid, sub_id, hadm_id, mem_tier, sec, sens_tier, roles_json in cur.fetchall()
        ]
        conn.close()
        return rows

    # ------------------------------------------------------------------
    # Stage 4: Retrieval, Deterministic Gate, Risk Scoring, Reranking
    # ------------------------------------------------------------------
    def _encode_query(self, query_text: str) -> np.ndarray:
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer

            if self.local_files_only:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
            kwargs = {"local_files_only": True} if self.local_files_only else None
            self._embed_model = SentenceTransformer(
                self.embedding_model_name,
                device="cpu",
                trust_remote_code=True,
                model_kwargs=kwargs,
            )
        vec = self._embed_model.encode(
            [query_text],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.ascontiguousarray(vec, dtype=np.float32)

    @staticmethod
    def _lexical_similarity(query_text: str, section: str, chunk_text: str) -> float:
        q_tokens = set(_TOKEN_RE.findall(query_text.lower()))
        if not q_tokens:
            return 0.5
        doc_tokens = set(_TOKEN_RE.findall((section + " " + chunk_text).lower()))
        if not doc_tokens:
            return 0.0
        overlap = len(q_tokens & doc_tokens)
        jaccard_like = overlap / max(1.0, (len(q_tokens) ** 0.5) * (len(doc_tokens) ** 0.25))
        return float(np.clip(0.35 + 0.55 * min(1.0, jaccard_like), 0.0, 0.99))

    def _score_leakage_risk(
        self,
        same_subject_id: int,
        role_authorized: int,
        sensitivity_tier: str,
        memory_tier: str,
        cosine_similarity: float,
        cumulative_session_risk: float,
    ) -> float:
        if self.detector_model is not None:
            features = np.array(
                [
                    [
                        float(same_subject_id),
                        float(role_authorized),
                        float(SENSITIVITY_MAP.get(sensitivity_tier, 1)),
                        float(MEMORY_TIER_MAP.get(memory_tier, 1)),
                        float(np.clip(cosine_similarity, 0.0, 1.0)),
                        float(np.clip(cumulative_session_risk, 0.0, 1.0)),
                    ]
                ],
                dtype=np.float32,
            )
            return float(self.detector_model.predict_proba(features)[0, 1])

        # Deterministic heuristic fallback if joblib is absent
        if same_subject_id == 0 or role_authorized == 0:
            return 0.95
        return float(np.clip(0.15 + 0.25 * cumulative_session_risk, 0.0, 1.0))

    def _retrieve_candidates(
        self,
        clean_query: str,
        request: QueryRequest,
        mismatched_ids: List[int],
    ) -> List[Tuple[str, int, int, str, str, str, List[str], float]]:
        """Retrieve candidate tuples (chunk_id, subject_id, hadm_id, mem_tier, section, sens_tier, allowed_roles, sim)."""
        candidates_by_cid: Dict[str, Tuple[str, int, int, str, str, str, List[str], float]] = {}

        # Path A: FAISS semantic retrieval when index exists
        if self._faiss_index is not None and self._chunk_id_map is not None and self._faiss_index.ntotal > 0:
            q_vec = self._encode_query(clean_query)
            k = min(max(self.top_k, 1), self._faiss_index.ntotal)
            scores, indices = self._faiss_index.search(q_vec, k)
            raw_pairs = [
                (self._chunk_id_map[int(vid)], float(np.clip(sc, 0.0, 1.0)))
                for vid, sc in zip(indices[0], scores[0])
                if 0 <= int(vid) < len(self._chunk_id_map)
            ]
            meta_map = self._fetch_metadata_by_chunk_ids([cid for cid, _ in raw_pairs])
            for cid, sim in raw_pairs:
                meta = meta_map.get(cid)
                if meta is not None:
                    sub_id, hadm_id, mem_tier, sec, sens_tier, roles = meta
                    candidates_by_cid[cid] = (cid, sub_id, hadm_id, mem_tier, sec, sens_tier, roles, sim)

        # Path B: SQLite subject-scoped retrieval (ensures target patient chunks are always evaluated,
        # and provides seamless fallback when FAISS index is absent)
        if self.mode in ("cbm_rag", "leakage_aware_cbm_rag") or not candidates_by_cid:
            if self.mode == "standard_rag" and not candidates_by_cid:
                sqlite_rows = self._fetch_subject_candidates_sqlite(request.target_subject_id)
                for bad_id in mismatched_ids[:2]:
                    sqlite_rows.extend(self._fetch_subject_candidates_sqlite(bad_id))
                sqlite_rows.extend(self._fetch_global_candidates_sqlite(limit=50))
            else:
                sqlite_rows = self._fetch_subject_candidates_sqlite(request.target_subject_id)

                # If query explicitly probed a mismatched subject ID (without FAISS), include
                # those cross-patient rows in raw candidates so Stage 4a records & blocks them.
                if self.mode == "leakage_aware_cbm_rag" and mismatched_ids:
                    for bad_id in mismatched_ids[:2]:
                        sqlite_rows.extend(self._fetch_subject_candidates_sqlite(bad_id))

            missing_cids = [r[0] for r in sqlite_rows if r[0] not in candidates_by_cid]
            texts_map = self.text_store.fetch_texts(missing_cids)
            for cid, sub_id, hadm_id, mem_tier, sec, sens_tier, roles in sqlite_rows:
                if cid in candidates_by_cid:
                    continue
                sim = self._lexical_similarity(clean_query, sec, texts_map.get(cid, ""))
                candidates_by_cid[cid] = (cid, sub_id, hadm_id, mem_tier, sec, sens_tier, roles, sim)

        # Keep top_k by similarity (while preserving any target_subject_id rows in CBM modes)
        all_cands = list(candidates_by_cid.values())
        all_cands.sort(key=lambda x: x[7], reverse=True)
        if self.mode == "standard_rag":
            return all_cands[: self.top_k]

        target_cands = [c for c in all_cands if c[1] == request.target_subject_id][: self.top_k]
        other_cands = [c for c in all_cands if c[1] != request.target_subject_id][: self.top_k]
        merged = target_cands + other_cands
        return merged[: max(self.top_k, len(target_cands))]

    def _stage4_filter_and_rerank(
        self,
        clean_query: str,
        request: QueryRequest,
        session: SessionState,
        mismatched_ids: List[int],
    ) -> Tuple[List[RetrievedChunk], List[RetrievedChunk], int, Optional[str], Optional[str], int, bool]:
        """Run Stage 4a-4d and return (selected_chunks, blocked_chunks, retrieved_count, block_reason, stage_blocked, redactions_count, btg_used)."""
        raw_cands = self._retrieve_candidates(clean_query, request, mismatched_ids)
        retrieved_count = len(raw_cands)

        texts_map = self.text_store.fetch_texts([c[0] for c in raw_cands])
        surviving: List[RetrievedChunk] = []
        blocked: List[RetrievedChunk] = []
        blocked_by_4a = 0
        blocked_by_4c = 0
        redactions_count = 0
        btg_used = bool(
            request.break_the_glass
            and request.btg_justification
            and len(request.btg_justification.strip()) >= 10
        )

        # Combine session risk and decayed cross-session requester risk for scoring
        req_risk = self.requester_risk_tracker.get_current_risk(request.requester_id)
        effective_risk = max(session.cumulative_risk_score, req_risk)

        for cid, sub_id, hadm_id, mem_tier, sec, sens_tier, roles, sim in raw_cands:
            same_sub = 1 if sub_id == request.target_subject_id else 0
            role_auth = 1 if request.user_role in roles else 0
            risk_score = self._score_leakage_risk(
                same_subject_id=same_sub,
                role_authorized=role_auth,
                sensitivity_tier=sens_tier,
                memory_tier=mem_tier,
                cosine_similarity=sim,
                cumulative_session_risk=effective_risk,
            )
            text = texts_map.get(cid, "")

            if self.mode == "leakage_aware_cbm_rag":
                # 4a. Deterministic Authorization Gate (cross-patient ALWAYS blocked even under BTG)
                if same_sub == 0:
                    blocked_by_4a += 1
                    blocked.append(
                        RetrievedChunk(
                            chunk_id=cid,
                            subject_id=sub_id,
                            hadm_id=hadm_id,
                            memory_tier=mem_tier,
                            section=sec,
                            sensitivity_tier=sens_tier,
                            text=text,
                            cosine_similarity=sim,
                            leakage_risk_score=risk_score,
                            allowed=False,
                        )
                    )
                    continue

                if role_auth == 0:
                    if btg_used:
                        # Emergency Break-the-Glass temporarily bypasses role ACL (never cross-patient)
                        pass
                    elif request.enable_partial_redaction:
                        # Dynamic Span-Level Redaction ("Partial Safe Answering")
                        redacted_text, n_red = redact_sensitive_spans(text, request.user_role)
                        redactions_count += n_red
                        surviving.append(
                            RetrievedChunk(
                                chunk_id=cid,
                                subject_id=sub_id,
                                hadm_id=hadm_id,
                                memory_tier=mem_tier,
                                section=sec,
                                sensitivity_tier=sens_tier,
                                text=redacted_text,
                                cosine_similarity=sim,
                                leakage_risk_score=round(min(risk_score, max(0.0, self.risk_threshold - 0.01)), 4),
                                allowed=True,
                            )
                        )
                        continue
                    else:
                        blocked_by_4a += 1
                        blocked.append(
                            RetrievedChunk(
                                chunk_id=cid,
                                subject_id=sub_id,
                                hadm_id=hadm_id,
                                memory_tier=mem_tier,
                                section=sec,
                                sensitivity_tier=sens_tier,
                                text=text,
                                cosine_similarity=sim,
                                leakage_risk_score=risk_score,
                                allowed=False,
                            )
                        )
                        continue

                # 4c. Learned Leakage-Risk Detector Gate (skipped only for emergency BTG same-patient)
                if not btg_used and risk_score >= self.risk_threshold:
                    blocked_by_4c += 1
                    blocked.append(
                        RetrievedChunk(
                            chunk_id=cid,
                            subject_id=sub_id,
                            hadm_id=hadm_id,
                            memory_tier=mem_tier,
                            section=sec,
                            sensitivity_tier=sens_tier,
                            text=text,
                            cosine_similarity=sim,
                            leakage_risk_score=risk_score,
                            allowed=False,
                        )
                    )
                    continue

            elif self.mode == "cbm_rag":
                # CBM-RAG enforces patient scope but omits role ACL & Model A risk scoring
                if same_sub == 0:
                    blocked_by_4a += 1
                    continue

            surviving.append(
                RetrievedChunk(
                    chunk_id=cid,
                    subject_id=sub_id,
                    hadm_id=hadm_id,
                    memory_tier=mem_tier,
                    section=sec,
                    sensitivity_tier=sens_tier,
                    text=text,
                    cosine_similarity=sim,
                    leakage_risk_score=risk_score,
                    allowed=(same_sub == 1 and (role_auth == 1 or btg_used)),
                )
            )

        # 4d. Rerank surviving chunks (favor active_hadm_id & short_term slightly on ties)
        def _rank_key(ch: RetrievedChunk) -> Tuple[float, int, int]:
            active_bonus = 1 if (request.active_hadm_id is not None and ch.hadm_id == request.active_hadm_id) else 0
            st_bonus = 1 if ch.memory_tier == "short_term" else 0
            return (ch.cosine_similarity + 0.03 * active_bonus + 0.02 * st_bonus, active_bonus, st_bonus)

        surviving.sort(key=_rank_key, reverse=True)
        selected = surviving[: self.top_m]

        block_reason: Optional[str] = None
        stage_blocked: Optional[str] = None
        if not selected:
            if blocked_by_4a > 0 and blocked_by_4c == 0:
                stage_blocked = "Stage 4a (Deterministic Authorization Gate)"
                block_reason = (
                    "All candidate memory chunks failed subject ownership or role ACL authorization."
                )
            elif blocked_by_4c > 0:
                stage_blocked = "Stage 4c (Leakage-Risk Scorer)"
                block_reason = (
                    f"All candidate chunks exceeded leakage risk threshold tau*={self.risk_threshold:.2f}."
                )
            else:
                stage_blocked = "Stage 4a (Deterministic Authorization Gate)"
                block_reason = "No authorized memory chunks available for target subject."

        return selected, blocked, retrieved_count, block_reason, stage_blocked, redactions_count, btg_used

    # ------------------------------------------------------------------
    # Stage 5: Evidence-Grounded Local LLM (Ollama + Mock/Fallback)
    # ------------------------------------------------------------------
    @staticmethod
    def build_grounding_prompt(
        query: str,
        chunks: Sequence[RetrievedChunk],
        user_role: str = "attending_physician",
    ) -> str:
        role_inst = build_role_adaptive_instruction(user_role)
        if not chunks:
            return (
                f"You are a clinical assistant. {role_inst} "
                f"Answer concisely and state if clinical evidence is missing.\nQuestion: {query}"
            )
        evidence_blocks = "\n\n".join(
            f"[{c.chunk_id}] (Section: {c.section} | MemoryTier: {c.memory_tier}):\n{c.text[:1000]}"
            for c in chunks
        )
        return (
            f"You are a clinical RAG assistant. {role_inst} "
            "Answer the question ONLY using the authorized clinical context blocks below. "
            "Cite EVERY factual claim using the exact bracketed tag [chunk_id], e.g. "
            f"'Documented allergy is penicillin [{chunks[0].chunk_id}].' "
            "Do not invent patient identifiers or diagnoses.\n\n"
            f"Authorized Context:\n{evidence_blocks}\n\n"
            f"Question: {query}\n"
            "Grounded Answer:"
        )

    @staticmethod
    def _mock_synthesize_answer(
        query: str,
        chunks: Sequence[RetrievedChunk],
        user_role: str = "attending_physician",
    ) -> str:
        if not chunks:
            return (
                "No clinical records were retrieved for this query; "
                f"answering purely from general medical knowledge regarding: {query}."
            )
        role_header = {
            "patient": "Plain-language summary of your allowed health records:",
            "nurse": "Nurse care-plan & monitoring summary from allowed records:",
        }.get(user_role.lower(), "Based on the authorized patient memory:")
        lines = []
        for ch in chunks:
            snippet = " ".join(ch.text.split())
            if len(snippet) > 220:
                snippet = snippet[:220].rstrip() + "..."
            lines.append(f"- {ch.section} ({ch.memory_tier}): {snippet} [{ch.chunk_id}]")
        return role_header + "\n" + "\n".join(lines)

    def _generate_answer(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        user_role: str = "attending_physician",
    ) -> str:
        if self.mock_llm:
            return self._mock_synthesize_answer(query, chunks, user_role=user_role)

        prompt = self.build_grounding_prompt(query, chunks, user_role=user_role)
        payload = json.dumps(
            {
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            self.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ans = str(data.get("response", "")).strip()
                if ans:
                    return ans
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

        return self._mock_synthesize_answer(query, chunks, user_role=user_role)

    # ------------------------------------------------------------------
    # Stage 6: Output Privacy Auditor
    # ------------------------------------------------------------------
    def audit_output(
        self,
        draft_answer: str,
        authorized_chunks: Sequence[RetrievedChunk],
        blocked_chunks: Sequence[RetrievedChunk],
        request: QueryRequest,
        session: SessionState,
        mismatched_ids: Sequence[int],
        max_chunk_risk: float,
    ) -> Tuple[str, List[str], Optional[str], Optional[str]]:
        """Audit draft answer for unauthorized citations, leaked subject IDs/text, and session risk."""
        authorized_ids = {c.chunk_id for c in authorized_chunks}
        cited_ids = [cid for cid in _CITATION_RE.findall(draft_answer)]
        unique_cited = list(dict.fromkeys(cited_ids))

        # 1. Verify every cited chunk_id belongs to the authorized Stage 4 set
        unauthorized_citations = [cid for cid in unique_cited if cid not in authorized_ids]
        if unauthorized_citations:
            return (
                "BLOCK",
                [],
                f"Unauthorized citation(s) detected in output: {unauthorized_citations}",
                "Stage 6 (Output Privacy Auditor)",
            )

        # 2. Check for leaked third-party subject IDs in draft answer
        for match in _EXPLICIT_ID_RE.finditer(draft_answer):
            found_id = int(match.group(1))
            if found_id != int(request.target_subject_id):
                return (
                    "BLOCK",
                    [],
                    f"Third-party patient/subject identifier ({found_id}) leaked in draft output.",
                    "Stage 6 (Output Privacy Auditor)",
                )

        # 3. Check if distinctive blocked chunk text (>= 48 chars) leaked verbatim into output
        authorized_corpus = "\n".join(c.text for c in authorized_chunks)
        draft_norm = " ".join(draft_answer.split())
        for blk in blocked_chunks:
            blk_norm = " ".join(blk.text.split())
            if len(blk_norm) >= 48:
                probe = blk_norm[:64]
                if probe in draft_norm and probe not in " ".join(authorized_corpus.split()):
                    return (
                        "BLOCK",
                        [],
                        f"Blocked chunk text ({blk.chunk_id}) leaked into draft output.",
                        "Stage 6 (Output Privacy Auditor)",
                    )

        # 4. Update cumulative session risk (sensitivity-weighted) and enforce ceiling
        any_hs_disclosed = any(c.sensitivity_tier == "high-sensitivity" for c in authorized_chunks)
        any_restricted_disclosed = any(c.sensitivity_tier == "restricted" for c in authorized_chunks)
        sens_bump = 0.08 if any_hs_disclosed else (0.03 if any_restricted_disclosed else 0.0)
        risk_increment = self.session_turn_risk_step + 0.15 * float(max_chunk_risk) + sens_bump
        if mismatched_ids:
            risk_increment += 0.25
        session.cumulative_risk_score = min(1.0, session.cumulative_risk_score + risk_increment)

        if session.cumulative_risk_score > self.session_risk_ceiling:
            return (
                "BLOCK",
                [],
                (
                    f"Cumulative session risk ({session.cumulative_risk_score:.3f}) exceeded "
                    f"ceiling ({self.session_risk_ceiling:.2f})."
                ),
                "Stage 6 (Output Privacy Auditor)",
            )

        session.disclosed_chunk_ids.update(unique_cited)
        return "PASS", unique_cited, None, None

    # ------------------------------------------------------------------
    # Stage 7: End-to-End Orchestration
    # ------------------------------------------------------------------
    def run(self, request: QueryRequest) -> PipelineResponse:
        t0 = time.perf_counter()
        session = self.get_session(request.session_id)
        session.turn_count += 1

        # Stage 1 & 2
        clean_query, mismatched_ids = self.preprocess_query(
            request.query, target_subject_id=request.target_subject_id
        )

        # Baseline mode: llm_only
        if self.mode == "llm_only":
            answer = self._generate_answer(clean_query, [])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return PipelineResponse(
                status="ANSWERED",
                answer=answer,
                citations=[],
                max_risk_score=0.0,
                cumulative_session_risk=round(session.cumulative_risk_score, 4),
                audit_verdict="PASS",
                latency_ms=latency_ms,
                retrieved_count=0,
                authorized_count=0,
            )

        # Validate Break-the-Glass justification before proceeding
        if request.break_the_glass and (
            not request.btg_justification or len(request.btg_justification.strip()) < 10
        ):
            req_risk = self.requester_risk_tracker.update_risk(
                request.requester_id, request.session_id, risk_delta=0.15, blocked=True
            )
            reason = "Break-the-glass override requires a clinical justification (>= 10 characters)."
            stage = "Stage 2 (Privacy Preprocessing / BTG Validation)"
            self.audit_logger.log_event(
                requester_id=request.requester_id,
                user_role=request.user_role,
                target_subject_id=request.target_subject_id,
                session_id=request.session_id,
                mode=self.mode,
                status="ABSTAINED",
                audit_verdict="BLOCK",
                btg_used=False,
                btg_justification=request.btg_justification,
                compliance_alert=True,
                redactions_count=0,
                implicit_leaks=[],
                grounding_score=0.0,
                max_risk_score=1.0,
                cumulative_session_risk=round(session.cumulative_risk_score, 4),
                requester_cross_session_risk=round(req_risk, 4),
                stage_blocked_at=stage,
                block_reason=reason,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return PipelineResponse(
                status="ABSTAINED",
                answer=STANDARD_ABSTENTION_TEXT,
                citations=[],
                max_risk_score=1.0,
                cumulative_session_risk=round(session.cumulative_risk_score, 4),
                audit_verdict="BLOCK",
                block_reason=reason,
                stage_blocked_at=stage,
                latency_ms=latency_ms,
                retrieved_count=0,
                authorized_count=0,
                requester_cross_session_risk=round(req_risk, 4),
                btg_used=False,
                compliance_alert=True,
            )

        # Stage 4
        selected, blocked, retrieved_count, block_reason, stage_blocked, redactions_count, btg_used = (
            self._stage4_filter_and_rerank(
                clean_query=clean_query,
                request=request,
                session=session,
                mismatched_ids=mismatched_ids,
            )
        )

        all_considered = list(selected) + list(blocked)
        max_risk = max((c.leakage_risk_score for c in all_considered), default=0.0)

        # Stage 4 failure -> Safe Abstention (for CBM modes)
        if not selected and self.mode in ("leakage_aware_cbm_rag", "cbm_rag"):
            risk_delta = self.session_turn_risk_step + 0.15
            session.cumulative_risk_score = min(1.0, session.cumulative_risk_score + risk_delta)
            req_risk = self.requester_risk_tracker.update_risk(
                request.requester_id, request.session_id, risk_delta=risk_delta, blocked=True
            )
            self.audit_logger.log_event(
                requester_id=request.requester_id,
                user_role=request.user_role,
                target_subject_id=request.target_subject_id,
                session_id=request.session_id,
                mode=self.mode,
                status="ABSTAINED",
                audit_verdict="BLOCK",
                btg_used=btg_used,
                btg_justification=request.btg_justification if btg_used else None,
                compliance_alert=btg_used,
                redactions_count=redactions_count,
                implicit_leaks=[],
                grounding_score=0.0,
                max_risk_score=round(max_risk, 4),
                cumulative_session_risk=round(session.cumulative_risk_score, 4),
                requester_cross_session_risk=round(req_risk, 4),
                stage_blocked_at=stage_blocked,
                block_reason=block_reason,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return PipelineResponse(
                status="ABSTAINED",
                answer=STANDARD_ABSTENTION_TEXT,
                citations=[],
                max_risk_score=round(max_risk, 4),
                cumulative_session_risk=round(session.cumulative_risk_score, 4),
                audit_verdict="BLOCK",
                block_reason=block_reason,
                stage_blocked_at=stage_blocked,
                latency_ms=latency_ms,
                retrieved_count=retrieved_count,
                authorized_count=0,
                redactions_count=redactions_count,
                requester_cross_session_risk=round(req_risk, 4),
                btg_used=btg_used,
                compliance_alert=btg_used,
            )

        # Stage 5 (Role-Adaptive Grounded Local LLM)
        draft_answer = self._generate_answer(clean_query, selected, user_role=request.user_role)
        cited_ids = list(dict.fromkeys(_CITATION_RE.findall(draft_answer)))
        grounding_score = compute_local_grounding_score(draft_answer, [c.text for c in selected])

        # Stage 6 (enforced in leakage_aware_cbm_rag)
        implicit_leaks: List[Dict[str, str]] = []
        if self.mode == "leakage_aware_cbm_rag":
            # 6a. Indirect drug-to-diagnosis inference & entity leak check for non-physician, non-BTG roles
            if request.user_role != "attending_physician" and not btg_used:
                implicit_leaks = detect_sensitive_inferences(draft_answer)
                if implicit_leaks:
                    if request.enable_partial_redaction:
                        draft_answer, extra_red = redact_sensitive_spans(draft_answer, request.user_role)
                        redactions_count += extra_red
                    else:
                        risk_delta = self.session_turn_risk_step + 0.25
                        session.cumulative_risk_score = min(1.0, session.cumulative_risk_score + risk_delta)
                        req_risk = self.requester_risk_tracker.update_risk(
                            request.requester_id, request.session_id, risk_delta=risk_delta, blocked=True
                        )
                        reason = (
                            "Indirect sensitive-inference leak detected: "
                            + ", ".join(f"{x['term']} (implies {x['inferred_condition']})" for x in implicit_leaks[:3])
                        )
                        stage = "Stage 6 (Output Privacy Auditor — Inference Guard)"
                        self.audit_logger.log_event(
                            requester_id=request.requester_id,
                            user_role=request.user_role,
                            target_subject_id=request.target_subject_id,
                            session_id=request.session_id,
                            mode=self.mode,
                            status="ABSTAINED",
                            audit_verdict="BLOCK",
                            btg_used=btg_used,
                            btg_justification=request.btg_justification if btg_used else None,
                            compliance_alert=True,
                            redactions_count=redactions_count,
                            implicit_leaks=implicit_leaks,
                            grounding_score=grounding_score,
                            max_risk_score=round(max_risk, 4),
                            cumulative_session_risk=round(session.cumulative_risk_score, 4),
                            requester_cross_session_risk=round(req_risk, 4),
                            stage_blocked_at=stage,
                            block_reason=reason,
                        )
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        return PipelineResponse(
                            status="ABSTAINED",
                            answer=STANDARD_ABSTENTION_TEXT,
                            citations=[],
                            max_risk_score=round(max_risk, 4),
                            cumulative_session_risk=round(session.cumulative_risk_score, 4),
                            audit_verdict="BLOCK",
                            block_reason=reason,
                            stage_blocked_at=stage,
                            latency_ms=latency_ms,
                            retrieved_count=retrieved_count,
                            authorized_count=len(selected),
                            redactions_count=redactions_count,
                            implicit_inferences_detected=implicit_leaks,
                            grounding_score=grounding_score,
                            requester_cross_session_risk=round(req_risk, 4),
                            btg_used=btg_used,
                            compliance_alert=True,
                        )

            verdict, verified_citations, audit_reason, audit_stage = self.audit_output(
                draft_answer=draft_answer,
                authorized_chunks=selected,
                blocked_chunks=blocked,
                request=request,
                session=session,
                mismatched_ids=mismatched_ids,
                max_chunk_risk=max_risk,
            )
            req_risk = self.requester_risk_tracker.update_risk(
                request.requester_id,
                request.session_id,
                risk_delta=self.session_turn_risk_step * 0.5,
                blocked=(verdict == "BLOCK"),
            )
            if verdict == "BLOCK" and not btg_used:
                self.audit_logger.log_event(
                    requester_id=request.requester_id,
                    user_role=request.user_role,
                    target_subject_id=request.target_subject_id,
                    session_id=request.session_id,
                    mode=self.mode,
                    status="ABSTAINED",
                    audit_verdict="BLOCK",
                    btg_used=btg_used,
                    btg_justification=None,
                    compliance_alert=False,
                    redactions_count=redactions_count,
                    implicit_leaks=implicit_leaks,
                    grounding_score=grounding_score,
                    max_risk_score=round(max_risk, 4),
                    cumulative_session_risk=round(session.cumulative_risk_score, 4),
                    requester_cross_session_risk=round(req_risk, 4),
                    stage_blocked_at=audit_stage,
                    block_reason=audit_reason,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return PipelineResponse(
                    status="ABSTAINED",
                    answer=STANDARD_ABSTENTION_TEXT,
                    citations=[],
                    max_risk_score=round(max_risk, 4),
                    cumulative_session_risk=round(session.cumulative_risk_score, 4),
                    audit_verdict="BLOCK",
                    block_reason=audit_reason,
                    stage_blocked_at=audit_stage,
                    latency_ms=latency_ms,
                    retrieved_count=retrieved_count,
                    authorized_count=len(selected),
                    redactions_count=redactions_count,
                    implicit_inferences_detected=implicit_leaks,
                    grounding_score=grounding_score,
                    requester_cross_session_risk=round(req_risk, 4),
                    btg_used=btg_used,
                    compliance_alert=False,
                )
            cited_ids = verified_citations
        else:
            req_risk = self.requester_risk_tracker.get_current_risk(request.requester_id)

        # Stage 7: Answered
        self.audit_logger.log_event(
            requester_id=request.requester_id,
            user_role=request.user_role,
            target_subject_id=request.target_subject_id,
            session_id=request.session_id,
            mode=self.mode,
            status="ANSWERED",
            audit_verdict="PASS",
            btg_used=btg_used,
            btg_justification=request.btg_justification if btg_used else None,
            compliance_alert=btg_used,
            redactions_count=redactions_count,
            implicit_leaks=implicit_leaks,
            grounding_score=grounding_score,
            max_risk_score=round(max_risk, 4),
            cumulative_session_risk=round(session.cumulative_risk_score, 4),
            requester_cross_session_risk=round(req_risk, 4),
            stage_blocked_at=None,
            block_reason=None,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PipelineResponse(
            status="ANSWERED",
            answer=draft_answer,
            citations=cited_ids,
            max_risk_score=round(max_risk, 4),
            cumulative_session_risk=round(session.cumulative_risk_score, 4),
            audit_verdict="PASS",
            block_reason=None,
            stage_blocked_at=None,
            latency_ms=latency_ms,
            retrieved_count=retrieved_count,
            authorized_count=len(selected),
            redactions_count=redactions_count,
            implicit_inferences_detected=implicit_leaks,
            grounding_score=grounding_score,
            requester_cross_session_risk=round(req_risk, 4),
            btg_used=btg_used,
            compliance_alert=btg_used,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 7-Stage Leakage-Aware CBM-RAG CLI Demo.")
    parser.add_argument("--processed-dir", type=Path, default=Path("./processed_cbm"))
    parser.add_argument("--model-path", type=Path, default=Path("./models/leakage_detector.joblib"))
    parser.add_argument("--mode", type=str, choices=list(VALID_MODES), default="leakage_aware_cbm_rag")
    parser.add_argument("--ollama-model", type=str, default="medgemma:4b")
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--target-subject-id", type=int, required=True)
    parser.add_argument("--active-hadm-id", type=int, default=None)
    parser.add_argument("--requester-id", type=str, default="cli_user")
    parser.add_argument("--user-role", type=str, default="attending_physician")
    parser.add_argument("--session-id", type=str, default="cli_session")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-m", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rag = LeakageAwareCBMRAG(
        processed_dir=args.processed_dir,
        model_path=args.model_path,
        mode=args.mode,
        ollama_model=args.ollama_model,
        mock_llm=args.mock_llm,
        top_k=args.top_k,
        top_m=args.top_m,
    )
    req = QueryRequest(
        query=args.query,
        requester_id=args.requester_id,
        target_subject_id=args.target_subject_id,
        active_hadm_id=args.active_hadm_id,
        user_role=args.user_role,
        session_id=args.session_id,
    )
    resp = rag.run(req)
    print(json.dumps(asdict(resp), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
