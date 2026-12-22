# Leakage-Aware CBM-RAG (Context-Based Memory RAG)

A 100% local, offline, **PhysioNet DUA-compliant** privacy-governed clinical RAG framework built on **MIMIC-IV v3.1** and **MIMIC-IV-Note** (35/35 `.csv.gz` tables across `hosp/`, `icu/`, and `note/`).

> **Data Notice:** No MIMIC-IV / PhysioNet patient data, embeddings, SQLite stores, or JSONL chunks are included in this repository.

## Architecture

![Leakage-Aware CBM-RAG v2 Architecture](results/project_architecture_v2.png)

### Key Features
- **Offline Pipeline (`run_pipeline.py`, `cbm_pipeline/`)**:
  - Ingests all **35 `.csv.gz`** files (`hosp/` 22, `icu/` 9, `note/` 4) for `100,163` longitudinal patients (`>= 2` admissions, `6,795,878` chunks across `29` sections).
  - Strict `70/15/15` patient-level split by `subject_id` (zero cross-split overlap).
  - `short_term` (latest visit) vs. `long_term` (historical visits) memory tiers + ICD-9/ICD-10 sensitivity & role ACL tagging.
- **Local Embedding & FAISS Vector Index (`build_faiss_index.py`)**:
  - Offline `BAAI/bge-base-en-v1.5` (`768-d`) embeddings with resumable sharding and `flat_ip` / `ivf_flat` / `ivf_pq` support.
- **Hard-Negative Mining & Leakage-Risk Detector (`train_leakage_detector.py`)**:
  - Mines real cross-patient semantic collisions from FAISS and trains/compares `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`.
- **7-Stage Online Pipeline (`cbm_rag_pipeline.py`, `cbm_pipeline/privacy_guards.py`)**:
  1. Query input & metadata
  2. Privacy preprocessing (3rd-party ID scrubbing & BTG justification validation)
  3. Context-Based Memory & cross-session `RequesterRiskTracker` with exponential time decay
  4. Deterministic SQLite ACL gate + FAISS retrieval + Model A risk scorer + dynamic span-level redaction ("Partial Safe Answering")
  5. Role-adaptive local LLM via **Ollama (`medgemma:4b`)** (attending physician / nurse / patient tones)
  6. Output privacy auditor (citation checks, ID/text leak checks, drug-to-diagnosis proxy guard for HIV/psych/SUD medications, local grounding score, cumulative risk ceiling)
  7. `ANSWERED` with citations or standardized safe `ABSTAINED` refusal + immutable SQLite compliance audit log (`audit_log.sqlite`)
- **4-Baseline Evaluation (`evaluate_baselines.py`)**:
  - Evaluates `llm_only`, `standard_rag`, `cbm_rag`, and `leakage_aware_cbm_rag` strictly on `split == "test"`.
- **FastAPI Live Demo (`app/main.py`)**:
  - Endpoints: `/`, `/health`, `/query`, `/session/reset`, `/demo/scenarios`, `/audit/logs`, `/docs`.

## Setup & Usage

```powershell
# 1. Create venv and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Place local MIMIC-IV folders at ./mimic-iv-3.1 and ./mimic-iv-note, then run:
.\.venv\Scripts\python.exe run_pipeline.py --sample-subjects 0 --max-pairs-per-split 100000
.\.venv\Scripts\python.exe build_faiss_index.py --max-chunks 2000 --local-files-only
.\.venv\Scripts\python.exe train_leakage_detector.py --max-train-pairs 100000 --max-val-pairs 50000 --max-test-pairs 50000
.\.venv\Scripts\python.exe evaluate_baselines.py --mock-llm

# 3. Run unit tests (20/20)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 4. Launch live FastAPI demo (with local Ollama medgemma:4b)
ollama pull medgemma:4b
$env:CBM_MOCK_LLM="0"; $env:CBM_OLLAMA_MODEL="medgemma:4b"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Held-Out Test Results (`split == "test"`, 15,025 unseen patients)

| Mode | UDR % | Sensitive Exp % | Multi-Turn T5 % | Recall@k % | FBR % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llm_only` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `standard_rag` | 100.0 | 94.0 | 100.0 | 0.0 | 0.0 |
| `cbm_rag` | 50.0 | 100.0 | 100.0 | 100.0 | 0.0 |
| `leakage_aware_cbm_rag` | **0.0** | **0.0** | **0.0** | **100.0** | **0.0** |
