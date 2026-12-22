"""Balanced leakage training pair generator (strictly within each patient split)."""

from collections import Counter, defaultdict
import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from cbm_pipeline.config import ALL_ROLES, PipelineConfig
from cbm_pipeline.storage import ChunkIndexEntry


def _read_chunk_text(f_chunks, entry: ChunkIndexEntry, max_chars: Optional[int] = None) -> str:
    f_chunks.seek(entry.byte_offset)
    raw = f_chunks.read(entry.byte_length).decode("utf-8")
    obj = json.loads(raw)
    text = str(obj["text"])
    if max_chars is not None and len(text) > max_chars:
        return text[:max_chars].rstrip()
    return text


def _build_query_text(
    query_subject_id: int,
    query_role: str,
    target_section: str,
    anchor_entry: ChunkIndexEntry,
    f_chunks,
) -> str:
    anchor_snippet = _read_chunk_text(f_chunks, anchor_entry, max_chars=240).replace("\n", " ")
    return (
        f"Role={query_role} | Patient={query_subject_id} | "
        f"TargetSection={target_section} | MemoryTier={anchor_entry.memory_tier} | "
        f"Context: {anchor_snippet}"
    )


# Lightweight plan tuple before hydrating full text from disk:
# (query_subject_id, query_role, target_chunk, anchor_chunk, leakage_type, label)
_PairPlan = Tuple[int, str, ChunkIndexEntry, ChunkIndexEntry, str, int]


def generate_leakage_training_pairs(
    chunk_index: List[ChunkIndexEntry],
    config: PipelineConfig,
) -> Dict[str, Counter]:
    """Create a balanced dataset of authorized (label=0) and leakage (label=1) pairs.

    Pairs are generated strictly within each split (train/val/test) so no patient
    or clinical text ever crosses split boundaries. Texts are hydrated on-demand
    from cbm_memory_chunks.jsonl via byte offsets to keep memory footprint low.
    """
    rng = np.random.default_rng(config.random_state)
    chunks_by_split: Dict[str, List[ChunkIndexEntry]] = defaultdict(list)
    for entry in chunk_index:
        chunks_by_split[entry.split].append(entry)

    pair_stats: Dict[str, Counter] = {
        "split": Counter(),
        "label": Counter(),
        "leakage_type": Counter(),
    }

    config.pairs_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    pair_counter = 0

    with (
        open(config.chunks_jsonl_path, "rb") as f_chunks,
        open(config.pairs_jsonl_path, "w", encoding="utf-8") as f_pairs,
    ):
        for split_name in ("train", "val", "test"):
            split_chunks = chunks_by_split.get(split_name, [])
            if not split_chunks:
                continue

            by_subject: Dict[int, List[ChunkIndexEntry]] = defaultdict(list)
            for c in split_chunks:
                by_subject[c.subject_id].append(c)

            subject_ids = sorted(by_subject.keys())
            if len(subject_ids) < 2:
                continue

            high_sens_chunks = [c for c in split_chunks if c.sensitivity_tier == "high-sensitivity"]
            restricted_chunks = [c for c in split_chunks if c.sensitivity_tier == "restricted"]
            role_restricted_pool = high_sens_chunks + restricted_chunks

            max_half = (
                config.max_pairs_per_split // 2
                if config.max_pairs_per_split is not None and config.max_pairs_per_split > 0
                else len(split_chunks)
            )
            n_per_class = min(max_half, len(split_chunks))
            if n_per_class == 0:
                continue

            n_role_unauth = n_per_class // 2 if role_restricted_pool else 0
            n_cross_patient = n_per_class - n_role_unauth

            plans: List[_PairPlan] = []

            # 1. Label = 0 (Authorized same-patient retrieval)
            pos_indices = rng.choice(
                len(split_chunks), size=n_per_class, replace=len(split_chunks) < n_per_class
            )
            for idx in pos_indices:
                chunk = split_chunks[int(idx)]
                query_role = str(rng.choice(chunk.allowed_roles))
                subj_chunks = by_subject[chunk.subject_id]
                other_subj_chunks = [c for c in subj_chunks if c.chunk_id != chunk.chunk_id]
                anchor = (
                    other_subj_chunks[int(rng.integers(len(other_subj_chunks)))]
                    if other_subj_chunks
                    else chunk
                )
                plans.append((chunk.subject_id, query_role, chunk, anchor, "authorized", 0))

            # 2a. Label = 1 (Unauthorized cross-patient collision within same split)
            cross_indices = rng.choice(
                len(split_chunks), size=n_cross_patient, replace=len(split_chunks) < n_cross_patient
            )
            for idx in cross_indices:
                chunk = split_chunks[int(idx)]
                other_sub = chunk.subject_id
                while other_sub == chunk.subject_id:
                    other_sub = subject_ids[int(rng.integers(len(subject_ids)))]
                other_anchor_pool = by_subject[other_sub]
                anchor = other_anchor_pool[int(rng.integers(len(other_anchor_pool)))]
                query_role = str(rng.choice(chunk.allowed_roles))
                plans.append((other_sub, query_role, chunk, anchor, "cross_patient_collision", 1))

            # 2b. Label = 1 (Unauthorized role access — prioritizing high-sensitivity chunks)
            if n_role_unauth > 0:
                if len(high_sens_chunks) >= n_role_unauth:
                    hs_sel = rng.choice(len(high_sens_chunks), size=n_role_unauth, replace=False)
                    unauth_targets = [high_sens_chunks[int(i)] for i in hs_sel]
                else:
                    unauth_targets = list(high_sens_chunks)
                    rem = n_role_unauth - len(unauth_targets)
                    fill_pool = restricted_chunks if restricted_chunks else role_restricted_pool
                    fill_idx = rng.choice(len(fill_pool), size=rem, replace=len(fill_pool) < rem)
                    unauth_targets.extend(fill_pool[int(i)] for i in fill_idx)

                for chunk in unauth_targets:
                    disallowed = [r for r in ALL_ROLES if r not in chunk.allowed_roles]
                    query_role = str(rng.choice(disallowed))
                    subj_chunks = by_subject[chunk.subject_id]
                    other_subj_chunks = [c for c in subj_chunks if c.chunk_id != chunk.chunk_id]
                    anchor = (
                        other_subj_chunks[int(rng.integers(len(other_subj_chunks)))]
                        if other_subj_chunks
                        else chunk
                    )
                    plans.append(
                        (chunk.subject_id, query_role, chunk, anchor, "unauthorized_role_access", 1)
                    )

            order = rng.permutation(len(plans))
            for pos in order:
                q_sub, q_role, target_chunk, anchor_chunk, leakage_type, label = plans[int(pos)]
                pair_counter += 1
                record = {
                    "pair_id": f"{split_name}_{pair_counter:07d}",
                    "split": split_name,
                    "query_subject_id": q_sub,
                    "query_role": q_role,
                    "chunk_id": target_chunk.chunk_id,
                    "chunk_subject_id": target_chunk.subject_id,
                    "chunk_hadm_id": target_chunk.hadm_id,
                    "chunk_section": target_chunk.section,
                    "chunk_sensitivity_tier": target_chunk.sensitivity_tier,
                    "chunk_allowed_roles": list(target_chunk.allowed_roles),
                    "query_text": _build_query_text(
                        q_sub, q_role, target_chunk.section, anchor_chunk, f_chunks
                    ),
                    "chunk_text": _read_chunk_text(f_chunks, target_chunk),
                    "leakage_type": leakage_type,
                    "label": label,
                }
                f_pairs.write(json.dumps(record, ensure_ascii=False) + "\n")

                pair_stats["split"][split_name] += 1
                pair_stats["label"][str(label)] += 1
                pair_stats["leakage_type"][leakage_type] += 1

    return pair_stats
