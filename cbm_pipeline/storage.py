"""Streaming storage writers for JSONL chunks and SQLite authorization metadata."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class ChunkIndexEntry:
    """Lightweight index entry pointing to a serialized chunk in cbm_memory_chunks.jsonl."""

    chunk_id: str
    subject_id: int
    hadm_id: int
    visit_seq: int
    split: str
    memory_tier: str
    section: str
    sensitivity_tier: str
    allowed_roles: Tuple[str, ...]
    byte_offset: int
    byte_length: int


def write_chunks_and_sqlite(
    chunks: Iterable[Dict[str, object]],
    chunks_jsonl_path: Path,
    sqlite_path: Path,
    batch_size: int = 2000,
) -> Tuple[List[ChunkIndexEntry], Dict[str, Counter]]:
    """Stream chunks into cbm_memory_chunks.jsonl and metadata_store.sqlite simultaneously.

    Returns:
        (chunk_index, summary_counters)
    """
    chunks_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    if sqlite_path.exists():
        sqlite_path.unlink()

    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode = WAL;")
    cur.execute("PRAGMA synchronous = NORMAL;")
    cur.execute(
        """
        CREATE TABLE memory_chunks (
            chunk_id TEXT PRIMARY KEY,
            subject_id INTEGER NOT NULL,
            hadm_id INTEGER NOT NULL,
            split TEXT NOT NULL,
            memory_tier TEXT NOT NULL,
            section TEXT NOT NULL,
            sensitivity_tier TEXT NOT NULL,
            allowed_roles TEXT NOT NULL
        );
        """
    )

    index_entries: List[ChunkIndexEntry] = []
    counters: Dict[str, Counter] = {
        "split": Counter(),
        "sensitivity_tier": Counter(),
        "memory_tier": Counter(),
        "section": Counter(),
    }

    sql_batch: List[Tuple[str, int, int, str, str, str, str, str]] = []

    with open(chunks_jsonl_path, "wb") as f_out:
        for chunk in chunks:
            line_bytes = (json.dumps(chunk, ensure_ascii=False) + "\n").encode("utf-8")
            offset = f_out.tell()
            f_out.write(line_bytes)

            chunk_id = str(chunk["chunk_id"])
            subject_id = int(chunk["subject_id"])
            hadm_id = int(chunk["hadm_id"])
            visit_seq = int(chunk["visit_seq"])
            split = str(chunk["split"])
            memory_tier = str(chunk["memory_tier"])
            section = str(chunk["section"])
            sensitivity_tier = str(chunk["sensitivity_tier"])
            allowed_roles = tuple(str(r) for r in chunk["allowed_roles"])

            index_entries.append(
                ChunkIndexEntry(
                    chunk_id=chunk_id,
                    subject_id=subject_id,
                    hadm_id=hadm_id,
                    visit_seq=visit_seq,
                    split=split,
                    memory_tier=memory_tier,
                    section=section,
                    sensitivity_tier=sensitivity_tier,
                    allowed_roles=allowed_roles,
                    byte_offset=offset,
                    byte_length=len(line_bytes),
                )
            )

            sql_batch.append(
                (
                    chunk_id,
                    subject_id,
                    hadm_id,
                    split,
                    memory_tier,
                    section,
                    sensitivity_tier,
                    json.dumps(list(allowed_roles)),
                )
            )

            counters["split"][split] += 1
            counters["sensitivity_tier"][sensitivity_tier] += 1
            counters["memory_tier"][memory_tier] += 1
            counters["section"][section] += 1

            if len(sql_batch) >= batch_size:
                cur.executemany(
                    """
                    INSERT INTO memory_chunks (
                        chunk_id, subject_id, hadm_id, split,
                        memory_tier, section, sensitivity_tier, allowed_roles
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    sql_batch,
                )
                sql_batch.clear()

        if sql_batch:
            cur.executemany(
                """
                INSERT INTO memory_chunks (
                    chunk_id, subject_id, hadm_id, split,
                    memory_tier, section, sensitivity_tier, allowed_roles
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                sql_batch,
            )
            sql_batch.clear()

    # Deterministic authorization & retrieval indexes
    cur.execute("CREATE INDEX idx_chunks_subject_split ON memory_chunks (subject_id, split);")
    cur.execute("CREATE INDEX idx_chunks_hadm ON memory_chunks (hadm_id);")
    cur.execute("CREATE INDEX idx_chunks_sensitivity ON memory_chunks (sensitivity_tier);")
    cur.execute("CREATE INDEX idx_chunks_memory_tier ON memory_chunks (memory_tier);")
    cur.execute("CREATE INDEX idx_chunks_section ON memory_chunks (section);")
    conn.commit()
    conn.close()

    return index_entries, counters


def fetch_authorized_chunk_ids(
    sqlite_path: Path,
    subject_id: int,
    role: str,
    split: Optional[str] = None,
    memory_tier: Optional[str] = None,
) -> List[str]:
    """Fast deterministic SQLite authorization gate for downstream CBM-RAG retrieval."""
    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()

    query = "SELECT chunk_id, allowed_roles FROM memory_chunks WHERE subject_id = ?"
    params: List[object] = [int(subject_id)]
    if split is not None:
        query += " AND split = ?"
        params.append(split)
    if memory_tier is not None:
        query += " AND memory_tier = ?"
        params.append(memory_tier)

    cur.execute(query, params)
    authorized = [
        row[0] for row in cur.fetchall() if role in json.loads(row[1])
    ]
    conn.close()
    return authorized
