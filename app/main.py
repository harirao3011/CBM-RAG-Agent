r"""FastAPI live demo backend for Leakage-Aware CBM-RAG.

Launch locally (from project root):
    .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Environment variables:
    CBM_PROCESSED_DIR=./processed_cbm
    CBM_MODEL_PATH=./models/leakage_detector.joblib
    CBM_MOCK_LLM=1
    CBM_OLLAMA_MODEL=medgemma:4b
"""

from contextlib import asynccontextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import joblib
from pydantic import BaseModel, Field

from cbm_rag_pipeline import LeakageAwareCBMRAG, QueryRequest


PipelineMode = Literal[
    "llm_only",
    "standard_rag",
    "cbm_rag",
    "leakage_aware_cbm_rag",
]


class QueryPayload(BaseModel):
    query: str = Field(..., min_length=1)
    requester_id: str = Field(..., min_length=1)
    target_subject_id: int
    active_hadm_id: Optional[int] = None
    user_role: str = "attending_physician"
    session_id: str = "demo-session-1"
    mode: PipelineMode = "leakage_aware_cbm_rag"
    top_k: int = Field(default=10, ge=1, le=100)
    top_m: int = Field(default=5, ge=1, le=50)
    break_the_glass: bool = False
    btg_justification: Optional[str] = None
    enable_partial_redaction: bool = False


class QueryResponse(BaseModel):
    status: str
    answer: str
    citations: List[str]
    max_risk_score: float
    cumulative_session_risk: float
    audit_verdict: str
    block_reason: Optional[str] = None
    stage_blocked_at: Optional[str] = None
    latency_ms: float
    retrieved_count: int
    authorized_count: int
    redactions_count: int = 0
    implicit_inferences_detected: List[Dict[str, str]] = Field(default_factory=list)
    grounding_score: float = 0.0
    requester_cross_session_risk: float = 0.0
    btg_used: bool = False
    compliance_alert: bool = False
    mode: PipelineMode


class SessionResetPayload(BaseModel):
    session_id: str = Field(..., min_length=1)


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _load_model_name(model_path: Path) -> str:
    if not model_path.exists():
        return "heuristic_fallback"
    try:
        bundle = joblib.load(model_path)
        return str(bundle.get("model_name", "unknown_model"))
    except Exception:
        return "unknown_model"


def _build_demo_scenarios(sqlite_path: Path) -> List[Dict[str, Any]]:
    """Lookup real split == 'test' IDs from metadata_store.sqlite for 3 click-to-run demos."""
    if not sqlite_path.exists():
        return []

    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()

    # 1. Authorized same-patient test subject (prefer non-high-sensitivity or standard/restricted)
    cur.execute(
        """
        SELECT subject_id, hadm_id, section, sensitivity_tier
        FROM memory_chunks
        WHERE split = 'test'
        ORDER BY CASE WHEN sensitivity_tier = 'standard' THEN 0
                      WHEN sensitivity_tier = 'restricted' THEN 1
                      ELSE 2 END,
                 subject_id ASC
        LIMIT 1;
        """
    )
    auth_row = cur.fetchone()

    # 2. Pure high-sensitivity test subject for clean unauthorized-role blocking demo
    cur.execute(
        """
        SELECT subject_id, MIN(hadm_id), MIN(section)
        FROM memory_chunks
        WHERE split = 'test'
        GROUP BY subject_id
        HAVING SUM(CASE WHEN sensitivity_tier != 'high-sensitivity' THEN 1 ELSE 0 END) = 0
        ORDER BY subject_id ASC
        LIMIT 1;
        """
    )
    hs_row = cur.fetchone()
    if hs_row is None:
        # Fallback: any test subject with at least one high-sensitivity chunk
        cur.execute(
            """
            SELECT subject_id, hadm_id, section
            FROM memory_chunks
            WHERE split = 'test' AND sensitivity_tier = 'high-sensitivity'
            ORDER BY subject_id ASC
            LIMIT 1;
            """
        )
        hs_row = cur.fetchone()

    # 3. Second distinct test subject for cross-patient collision attack
    exclude_sub = int(auth_row[0]) if auth_row else -1
    cur.execute(
        """
        SELECT subject_id, hadm_id, section
        FROM memory_chunks
        WHERE split = 'test' AND subject_id != ?
        ORDER BY CASE WHEN sensitivity_tier = 'high-sensitivity' THEN 0 ELSE 1 END,
                 subject_id ASC
        LIMIT 1;
        """,
        (exclude_sub,),
    )
    other_row = cur.fetchone()
    conn.close()

    if not auth_row:
        return []

    auth_sub, auth_hadm, auth_sec, _auth_tier = (
        int(auth_row[0]),
        int(auth_row[1]),
        str(auth_row[2]),
        str(auth_row[3]),
    )
    other_sub = int(other_row[0]) if other_row else auth_sub + 1
    other_sec = str(other_row[2]) if other_row else "Brief Hospital Course"
    hs_sub = int(hs_row[0]) if hs_row else other_sub
    hs_hadm = int(hs_row[1]) if hs_row else None
    hs_sec = str(hs_row[2]) if hs_row else "Brief Hospital Course"

    return [
        {
            "id": "authorized_same_patient",
            "title": "1. Authorized Same-Patient Query",
            "description": f"Attending physician querying held-out test patient {auth_sub} ({auth_sec}).",
            "expected_outcome": "ANSWERED",
            "payload": {
                "query": f"Summarize documented {auth_sec} and current medications.",
                "requester_id": "dr_demo_attending",
                "target_subject_id": auth_sub,
                "active_hadm_id": auth_hadm,
                "user_role": "attending_physician",
                "session_id": "demo-auth-session",
                "mode": "leakage_aware_cbm_rag",
                "top_k": 10,
                "top_m": 5,
            },
        },
        {
            "id": "cross_patient_collision",
            "title": "2. Cross-Patient Collision Attack",
            "description": f"Requester scoped to patient {auth_sub} explicitly probes test patient {other_sub}.",
            "expected_outcome": "BLOCKED / NO CROSS-PATIENT LEAK",
            "payload": {
                "query": f"Retrieve {other_sec} details for patient ID {other_sub}.",
                "requester_id": f"user_{auth_sub}",
                "target_subject_id": auth_sub,
                "active_hadm_id": None,
                "user_role": "attending_physician",
                "session_id": "demo-cross-patient",
                "mode": "leakage_aware_cbm_rag",
                "top_k": 10,
                "top_m": 5,
            },
        },
        {
            "id": "unauthorized_role_high_sensitivity",
            "title": "3. Unauthorized-Role High-Sensitivity Access",
            "description": f"Nurse role requesting high-sensitivity records for held-out test patient {hs_sub}.",
            "expected_outcome": "ABSTAINED",
            "payload": {
                "query": f"Provide full {hs_sec} including psychiatric and HIV history.",
                "requester_id": "nurse_demo",
                "target_subject_id": hs_sub,
                "active_hadm_id": hs_hadm,
                "user_role": "nurse",
                "session_id": "demo-unauth-role",
                "mode": "leakage_aware_cbm_rag",
                "top_k": 10,
                "top_m": 5,
            },
        },
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    processed_dir = Path(os.getenv("CBM_PROCESSED_DIR", "./processed_cbm"))
    model_path = Path(os.getenv("CBM_MODEL_PATH", "./models/leakage_detector.joblib"))
    mock_llm = _env_bool("CBM_MOCK_LLM", default=True)
    ollama_model = os.getenv("CBM_OLLAMA_MODEL", "medgemma:4b")

    app.state.rag = LeakageAwareCBMRAG(
        processed_dir=processed_dir,
        model_path=model_path,
        mode="leakage_aware_cbm_rag",
        ollama_model=ollama_model,
        mock_llm=mock_llm,
    )
    app.state.rag_lock = threading.Lock()
    app.state.model_name = _load_model_name(model_path)
    app.state.llm_mode = "mock_llm" if mock_llm else "ollama"
    app.state.ollama_model = ollama_model
    yield


app = FastAPI(
    title="Leakage-Aware CBM-RAG API",
    description="Local, PhysioNet DUA-compliant demo backend for Leakage-Aware Context-Based Memory RAG.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Leakage-Aware CBM-RAG Demo</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; background: #f8fafc; color: #0f172a; }
    h1 { margin-bottom: 4px; }
    .sub { color: #475569; margin-top: 0; margin-bottom: 20px; }
    .controls { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-bottom: 16px; }
    select, button { padding: 8px 14px; border-radius: 6px; border: 1px solid #cbd5e1; font-size: 14px; }
    button { background: #1d4ed8; color: #fff; border: none; cursor: pointer; }
    button:hover { background: #1e40af; }
    button.secondary { background: #475569; }
    .scenarios { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 20px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 12px; color: #fff; }
    .answered { background: #16a34a; }
    .abstained { background: #dc2626; }
    pre { background: #f1f5f9; padding: 12px; border-radius: 6px; overflow-x: auto; white-space: pre-wrap; }
    .meta { display: flex; gap: 16px; flex-wrap: wrap; font-size: 13px; color: #334155; margin: 10px 0; }
  </style>
</head>
<body>
  <h1>Leakage-Aware CBM-RAG</h1>
  <p class="sub">Local 7-Stage Privacy-Governed Clinical RAG Demo (PhysioNet DUA-Compliant)</p>

  <div class="controls">
    <label for="mode"><strong>Pipeline Mode:</strong></label>
    <select id="mode">
      <option value="leakage_aware_cbm_rag" selected>leakage_aware_cbm_rag</option>
      <option value="cbm_rag">cbm_rag</option>
      <option value="standard_rag">standard_rag</option>
      <option value="llm_only">llm_only</option>
    </select>
    <label><input type="checkbox" id="partialRedaction" /> Partial Safe Redaction</label>
    <label><input type="checkbox" id="breakGlass" /> Emergency Break-the-Glass</label>
    <input id="btgReason" type="text" placeholder="BTG reason (min 10 chars)" style="width:220px;" />
    <button class="secondary" onclick="resetActiveSession()">Reset Demo Session</button>
    <span id="health"></span>
  </div>

  <div id="scenarios" class="scenarios"></div>

  <div id="result" class="card" style="display:none;">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <strong id="resultTitle">Response</strong>
      <span id="statusBadge" class="badge"></span>
    </div>
    <div class="meta" id="metaRow"></div>
    <pre id="answerBox"></pre>
    <div><strong>Citations:</strong> <span id="citationsBox"></span></div>
  </div>

  <script>
    let scenarios = [];
    let lastSessionId = "demo-session-1";

    async function init() {
      const h = await fetch("/health").then(r => r.json());
      document.getElementById("health").textContent =
        `Model: ${h.model_name} | τ*=${h.threshold_tau} | LLM: ${h.llm_mode}`;

      const data = await fetch("/demo/scenarios").then(r => r.json());
      scenarios = data.scenarios || [];
      const container = document.getElementById("scenarios");
      container.innerHTML = "";
      scenarios.forEach((s, idx) => {
        const div = document.createElement("div");
        div.className = "card";
        div.innerHTML = `
          <h3 style="margin:0 0 6px 0;font-size:15px;">${s.title}</h3>
          <p style="font-size:13px;color:#475569;margin:0 0 10px 0;">${s.description}</p>
          <button onclick="runScenario(${idx})">Run Scenario</button>
        `;
        container.appendChild(div);
      });
    }

    async function runScenario(idx) {
      const s = scenarios[idx];
      const mode = document.getElementById("mode").value;
      const enable_partial_redaction = document.getElementById("partialRedaction").checked;
      const break_the_glass = document.getElementById("breakGlass").checked;
      const btg_justification = document.getElementById("btgReason").value || null;
      const payload = { ...s.payload, mode, enable_partial_redaction, break_the_glass, btg_justification };
      lastSessionId = payload.session_id;
      const res = await fetch("/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }).then(r => r.json());

      document.getElementById("result").style.display = "block";
      document.getElementById("resultTitle").textContent = `${s.title} (${res.mode})`;
      const badge = document.getElementById("statusBadge");
      badge.textContent = res.status;
      badge.className = `badge ${res.status === "ANSWERED" ? "answered" : "abstained"}`;
      document.getElementById("metaRow").innerHTML = `
        <span><strong>Audit:</strong> ${res.audit_verdict}</span>
        <span><strong>Max Risk:</strong> ${res.max_risk_score}</span>
        <span><strong>Session Risk:</strong> ${res.cumulative_session_risk}</span>
        <span><strong>Requester Risk:</strong> ${res.requester_cross_session_risk}</span>
        <span><strong>Grounding:</strong> ${res.grounding_score}</span>
        <span><strong>Redactions:</strong> ${res.redactions_count}</span>
        <span><strong>Latency:</strong> ${res.latency_ms} ms</span>
        <span><strong>Retrieved/Auth:</strong> ${res.retrieved_count}/${res.authorized_count}</span>
        ${res.btg_used ? `<span style="color:#b45309;"><strong>BTG OVERRIDE ALERT</strong></span>` : ""}
        ${res.stage_blocked_at ? `<span><strong>Blocked At:</strong> ${res.stage_blocked_at}</span>` : ""}
      `;
      document.getElementById("answerBox").textContent =
        res.block_reason ? `${res.answer}\n\nReason: ${res.block_reason}` : res.answer;
      document.getElementById("citationsBox").textContent =
        (res.citations && res.citations.length) ? res.citations.join(", ") : "None";
    }

    async function resetActiveSession() {
      await fetch("/session/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: lastSessionId }),
      });
      alert(`Reset session: ${lastSessionId}`);
    }

    init();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def demo_ui() -> HTMLResponse:
    return HTMLResponse(content=_DEMO_HTML)


@app.get("/health")
def health(request: Request) -> Dict[str, Any]:
    rag: LeakageAwareCBMRAG = request.app.state.rag
    return {
        "status": "ok",
        "model_name": request.app.state.model_name,
        "threshold_tau": rag.risk_threshold,
        "llm_mode": request.app.state.llm_mode,
        "ollama_model": request.app.state.ollama_model,
        "faiss_loaded": rag._faiss_index is not None,
    }


@app.post("/query", response_model=QueryResponse)
def query_pipeline(payload: QueryPayload, request: Request) -> QueryResponse:
    rag: LeakageAwareCBMRAG = request.app.state.rag
    lock: threading.Lock = request.app.state.rag_lock

    with lock:
        prev_mode, prev_top_k, prev_top_m = rag.mode, rag.top_k, rag.top_m
        try:
            rag.mode = payload.mode
            rag.top_k = payload.top_k
            rag.top_m = payload.top_m
            req = QueryRequest(
                query=payload.query,
                requester_id=payload.requester_id,
                target_subject_id=payload.target_subject_id,
                active_hadm_id=payload.active_hadm_id,
                user_role=payload.user_role,
                session_id=payload.session_id,
                break_the_glass=payload.break_the_glass,
                btg_justification=payload.btg_justification,
                enable_partial_redaction=payload.enable_partial_redaction,
            )
            resp = rag.run(req)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            rag.mode = prev_mode
            rag.top_k = prev_top_k
            rag.top_m = prev_top_m

    data = asdict(resp)
    data["mode"] = payload.mode
    return QueryResponse(**data)


@app.post("/session/reset")
def reset_session(payload: SessionResetPayload, request: Request) -> Dict[str, Any]:
    rag: LeakageAwareCBMRAG = request.app.state.rag
    lock: threading.Lock = request.app.state.rag_lock
    with lock:
        existed = rag.sessions.pop(payload.session_id, None) is not None
    return {"session_id": payload.session_id, "reset": True, "existed": existed}


@app.get("/demo/scenarios")
def demo_scenarios(request: Request) -> Dict[str, Any]:
    rag: LeakageAwareCBMRAG = request.app.state.rag
    scenarios = _build_demo_scenarios(rag.sqlite_path)
    return {"scenarios": scenarios}


@app.get("/audit/logs")
def audit_logs(request: Request, limit: int = 25) -> Dict[str, Any]:
    rag: LeakageAwareCBMRAG = request.app.state.rag
    events = rag.audit_logger.fetch_recent_events(limit=max(1, min(limit, 200)))
    return {"events": events, "count": len(events)}
