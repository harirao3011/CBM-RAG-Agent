"""Offline, memory-safe, resumable FAISS index builder for Leakage-Aware CBM-RAG.

Streams ./processed_cbm/cbm_memory_chunks.jsonl, encodes clinical chunks with a local
HuggingFace/SentenceTransformer model in checkpointed numpy shards, and constructs a
scalable cosine-similarity (L2-normalized inner product) FAISS index.

100% local execution for PhysioNet DUA compliance (no external cloud APIs).
"""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
from typing import Dict, Iterator, List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a resumable, memory-safe FAISS vector index for CBM-RAG."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("./processed_cbm/cbm_memory_chunks.jsonl"),
        help="Path to cbm_memory_chunks.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./processed_cbm"),
        help="Directory to store emb_shards/, cbm_faiss.index, chunk_id_map.json, and index_manifest.json.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="BAAI/bge-base-en-v1.5",
        help="Local or cached HuggingFace embedding model (e.g. BAAI/bge-base-en-v1.5, Qwen/Qwen3-Embedding-0.6B, BAAI/bge-m3).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Encoding batch size (tune for GPU VRAM or CPU RAM).",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=0,
        help="Maximum chunks to index (0 = process full file).",
    )
    parser.add_argument(
        "--index-type",
        type=str,
        choices=["flat_ip", "ivf_flat", "ivf_pq"],
        default="ivf_flat",
        help="FAISS index architecture.",
    )
    parser.add_argument(
        "--nlist",
        type=int,
        default=1024,
        help="Number of Voronoi cells for IVF indexes.",
    )
    parser.add_argument(
        "--nprobe",
        type=int,
        default=32,
        help="Default search nprobe for IVF indexes.",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=50000,
        help="Number of vectors stored per numpy shard file.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=512,
        help="Maximum token sequence length for truncation.",
    )
    parser.add_argument(
        "--shard-dtype",
        type=str,
        choices=["float16", "float32"],
        default="float16",
        help="Storage dtype for embedding shards on disk.",
    )
    parser.add_argument(
        "--pq-m",
        type=int,
        default=64,
        help="Target number of subquantizers M for ivf_pq (auto-adjusted to divide embedding_dim).",
    )
    parser.add_argument(
        "--pq-nbits",
        type=int,
        default=8,
        help="Bits per subquantizer code for ivf_pq.",
    )
    parser.add_argument(
        "--train-sample-size",
        type=int,
        default=100000,
        help="Max training vectors sampled across shards for IVF training.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Enforce strict offline model loading from local HuggingFace cache only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard existing emb_shards checkpoint and re-encode from scratch.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip post-build dummy similarity search verification.",
    )
    return parser.parse_args()


def _atomic_write_json(path: Path, data: object) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp_path, path)


def _atomic_write_npy(path: Path, array: np.ndarray) -> None:
    tmp_path = path.with_name(path.name + ".tmp.npy")
    np.save(tmp_path, array)
    os.replace(tmp_path, path)


def _count_jsonl_lines(path: Path, max_chunks: int) -> int:
    count = 0
    with open(path, "rb") as f:
        for _ in f:
            count += 1
            if max_chunks > 0 and count >= max_chunks:
                break
    return count


def _stream_chunk_batches(
    input_path: Path,
    skip_lines: int,
    max_chunks: int,
    shard_size: int,
    max_chars_cap: int,
) -> Iterator[Tuple[List[str], List[str]]]:
    """Stream (chunk_ids, pre_truncated_texts) in shard_size groups from JSONL."""
    batch_ids: List[str] = []
    batch_texts: List[str] = []
    seen = 0

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if max_chunks > 0 and seen >= max_chunks:
                break
            seen += 1
            if seen <= skip_lines:
                continue

            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            chunk_id = str(rec["chunk_id"])
            text = str(rec.get("text", "")).strip()
            if len(text) > max_chars_cap:
                text = text[:max_chars_cap]

            batch_ids.append(chunk_id)
            batch_texts.append(text)

            if len(batch_ids) >= shard_size:
                yield batch_ids, batch_texts
                batch_ids = []
                batch_texts = []

    if batch_ids:
        yield batch_ids, batch_texts


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vecs = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vecs / norms


def _load_model(
    model_name: str,
    max_seq_length: int,
    device: str,
    local_files_only: bool,
) -> SentenceTransformer:
    if local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    model_kwargs = {"local_files_only": True} if local_files_only else {}
    model = SentenceTransformer(
        model_name,
        device=device,
        trust_remote_code=True,
        model_kwargs=model_kwargs if model_kwargs else None,
    )
    model.max_seq_length = max_seq_length
    model.eval()
    return model


def _encode_texts(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int,
    device: str,
) -> np.ndarray:
    if device == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
    else:
        amp_ctx = nullcontext()

    with torch.inference_mode(), amp_ctx:
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
    return _l2_normalize(embeddings)


def _load_or_init_checkpoint(
    shards_dir: Path,
    args: argparse.Namespace,
) -> Dict[str, object]:
    ckpt_path = shards_dir / "checkpoint.json"
    if args.overwrite and ckpt_path.exists():
        for p in shards_dir.glob("*"):
            if p.is_file():
                p.unlink()

    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        # Validate compatibility before resuming
        expected = {
            "model_name": args.model_name,
            "max_seq_length": args.max_seq_length,
            "shard_size": args.shard_size,
            "shard_dtype": args.shard_dtype,
        }
        for key, val in expected.items():
            if ckpt.get(key) != val:
                raise ValueError(
                    f"Checkpoint mismatch on '{key}': existing={ckpt.get(key)!r}, requested={val!r}. "
                    "Pass --overwrite to rebuild shards from scratch."
                )
        # Verify shard files referenced in checkpoint exist
        valid_shards = []
        total_encoded = 0
        for entry in ckpt.get("completed_shards", []):
            npy_p = shards_dir / entry["file"]
            ids_p = shards_dir / entry["ids_file"]
            if npy_p.exists() and ids_p.exists():
                valid_shards.append(entry)
                total_encoded += int(entry["count"])
            else:
                break
        ckpt["completed_shards"] = valid_shards
        ckpt["total_encoded"] = total_encoded
        return ckpt

    return {
        "model_name": args.model_name,
        "max_seq_length": args.max_seq_length,
        "shard_size": args.shard_size,
        "shard_dtype": args.shard_dtype,
        "embedding_dim": None,
        "total_encoded": 0,
        "completed_shards": [],
    }


def encode_to_shards(
    args: argparse.Namespace,
    device: str,
) -> Tuple[Dict[str, object], Optional[SentenceTransformer]]:
    """Stream JSONL chunks and write resumable normalized embedding shards."""
    shards_dir = args.output_dir / "emb_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = shards_dir / "checkpoint.json"
    ckpt = _load_or_init_checkpoint(shards_dir, args)

    target_total = _count_jsonl_lines(args.input, args.max_chunks)
    total_encoded = int(ckpt["total_encoded"])

    if total_encoded >= target_total and target_total > 0:
        print(
            f"[Resume] All {total_encoded:,} / {target_total:,} chunks already encoded in {shards_dir}."
        )
        return ckpt, None

    print(
        f"[Encode] Target chunks: {target_total:,} | Already encoded: {total_encoded:,} | "
        f"Device: {device} | Model: {args.model_name}"
    )
    model = _load_model(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        device=device,
        local_files_only=args.local_files_only,
    )

    np_dtype = np.float16 if args.shard_dtype == "float16" else np.float32
    # Cap raw string characters conservatively (10 chars/token) before tokenization
    max_chars_cap = max(512, args.max_seq_length * 10)
    next_shard_idx = len(ckpt["completed_shards"])

    pbar = tqdm(
        total=target_total,
        initial=total_encoded,
        desc="Encoding chunks",
        unit="chunk",
    )

    for chunk_ids, texts in _stream_chunk_batches(
        input_path=args.input,
        skip_lines=total_encoded,
        max_chunks=args.max_chunks,
        shard_size=args.shard_size,
        max_chars_cap=max_chars_cap,
    ):
        # Encode sub-batches within shard and stack
        emb_parts: List[np.ndarray] = []
        encode_step = max(args.batch_size * 4, 1024)
        for start in range(0, len(texts), encode_step):
            sub_texts = texts[start : start + encode_step]
            sub_emb = _encode_texts(model, sub_texts, batch_size=args.batch_size, device=device)
            emb_parts.append(sub_emb.astype(np_dtype, copy=False))
            pbar.update(len(sub_texts))

        shard_emb = np.vstack(emb_parts)
        if ckpt["embedding_dim"] is None:
            ckpt["embedding_dim"] = int(shard_emb.shape[1])

        shard_file = f"shard_{next_shard_idx:05d}.npy"
        ids_file = f"shard_{next_shard_idx:05d}_ids.json"
        _atomic_write_npy(shards_dir / shard_file, shard_emb)
        _atomic_write_json(shards_dir / ids_file, chunk_ids)

        ckpt["completed_shards"].append(
            {
                "shard_idx": next_shard_idx,
                "count": len(chunk_ids),
                "file": shard_file,
                "ids_file": ids_file,
            }
        )
        total_encoded += len(chunk_ids)
        ckpt["total_encoded"] = total_encoded
        _atomic_write_json(ckpt_path, ckpt)

        next_shard_idx += 1

    pbar.close()
    return ckpt, model


def _choose_pq_m(dim: int, target_m: int) -> int:
    for m in range(min(target_m, dim), 0, -1):
        if dim % m == 0:
            return m
    return 1


def _sample_training_vectors(
    shards_dir: Path,
    shard_entries: List[Dict[str, object]],
    total_vectors: int,
    sample_size: int,
    seed: int = 42,
) -> np.ndarray:
    """Sample up to sample_size float32 normalized vectors proportionally across shards."""
    rng = np.random.default_rng(seed)
    target = min(sample_size, total_vectors)
    sampled_parts: List[np.ndarray] = []

    for idx, entry in enumerate(shard_entries):
        arr = np.load(shards_dir / entry["file"], mmap_mode="r")
        n = int(entry["count"])
        if target >= total_vectors:
            take = n
        else:
            take = max(1, int(round(target * (n / total_vectors))))
            take = min(take, n)

        if take == n:
            chosen = np.asarray(arr, dtype=np.float32)
        else:
            sel = np.sort(rng.choice(n, size=take, replace=False))
            chosen = np.asarray(arr[sel], dtype=np.float32)
        sampled_parts.append(chosen)

    train_vecs = np.vstack(sampled_parts)
    if len(train_vecs) > target:
        sel = np.sort(rng.choice(len(train_vecs), size=target, replace=False))
        train_vecs = train_vecs[sel]
    return np.ascontiguousarray(train_vecs, dtype=np.float32)


def build_faiss_index(
    args: argparse.Namespace,
    ckpt: Dict[str, object],
) -> Tuple[Path, Path, int]:
    """Construct FAISS index from saved shards, write chunk_id_map.json, and save index."""
    shards_dir = args.output_dir / "emb_shards"
    shard_entries: List[Dict[str, object]] = list(ckpt["completed_shards"])
    if not shard_entries:
        raise RuntimeError("No completed embedding shards found; cannot build FAISS index.")

    dim = int(ckpt["embedding_dim"])
    total_vectors = sum(int(e["count"]) for e in shard_entries)

    # Assemble deterministic chunk_id_map aligned 1:1 with FAISS vector IDs 0..N-1
    chunk_id_map: List[str] = []
    for entry in shard_entries:
        with open(shards_dir / entry["ids_file"], "r", encoding="utf-8") as f:
            chunk_id_map.extend(json.load(f))

    if len(chunk_id_map) != total_vectors:
        raise RuntimeError(
            f"chunk_id_map length ({len(chunk_id_map)}) != total_vectors ({total_vectors})"
        )

    effective_nlist = args.nlist
    if args.index_type == "flat_ip":
        print(f"[FAISS] Building IndexFlatIP(dim={dim}) for {total_vectors:,} vectors...")
        index = faiss.IndexFlatIP(dim)
    else:
        train_vecs = _sample_training_vectors(
            shards_dir=shards_dir,
            shard_entries=shard_entries,
            total_vectors=total_vectors,
            sample_size=args.train_sample_size,
        )
        if len(train_vecs) < effective_nlist:
            effective_nlist = max(1, len(train_vecs) // 4 if len(train_vecs) >= 4 else 1)
            print(
                f"[FAISS] Warning: training vectors ({len(train_vecs):,}) < requested nlist ({args.nlist}); "
                f"adjusting effective_nlist={effective_nlist}."
            )

        quantizer = faiss.IndexFlatIP(dim)
        if args.index_type == "ivf_flat":
            print(
                f"[FAISS] Training IndexIVFFlat(dim={dim}, nlist={effective_nlist}, "
                f"nprobe={args.nprobe}) on {len(train_vecs):,} sampled vectors..."
            )
            index = faiss.IndexIVFFlat(
                quantizer, dim, effective_nlist, faiss.METRIC_INNER_PRODUCT
            )
        elif args.index_type == "ivf_pq":
            if len(train_vecs) < (1 << args.pq_nbits):
                raise ValueError(
                    f"ivf_pq requires at least {1 << args.pq_nbits} vectors for PQ codebook training, "
                    f"got {len(train_vecs)}."
                )
            m = _choose_pq_m(dim, args.pq_m)
            print(
                f"[FAISS] Training IndexIVFPQ(dim={dim}, nlist={effective_nlist}, M={m}, "
                f"nbits={args.pq_nbits}, nprobe={args.nprobe}) on {len(train_vecs):,} vectors..."
            )
            index = faiss.IndexIVFPQ(
                quantizer, dim, effective_nlist, m, args.pq_nbits, faiss.METRIC_INNER_PRODUCT
            )
        else:
            raise ValueError(f"Unsupported index_type: {args.index_type}")

        index.train(train_vecs)
        del train_vecs
        index.nprobe = min(args.nprobe, effective_nlist)

    # Stream shards into FAISS index
    pbar = tqdm(total=total_vectors, desc="Indexing shards into FAISS", unit="vec")
    for entry in shard_entries:
        arr = np.load(shards_dir / entry["file"])
        vecs_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        index.add(vecs_f32)
        pbar.update(len(vecs_f32))
    pbar.close()

    if index.ntotal != total_vectors:
        raise RuntimeError(f"FAISS ntotal ({index.ntotal}) != expected ({total_vectors})")

    faiss_index_path = args.output_dir / "cbm_faiss.index"
    chunk_id_map_path = args.output_dir / "chunk_id_map.json"

    faiss.write_index(index, str(faiss_index_path))
    _atomic_write_json(chunk_id_map_path, chunk_id_map)
    return faiss_index_path, chunk_id_map_path, effective_nlist


def verify_index(
    faiss_index_path: Path,
    chunk_id_map_path: Path,
    manifest_path: Path,
    args: argparse.Namespace,
    device: str,
    model: Optional[SentenceTransformer],
) -> None:
    """Reload saved FAISS index & chunk_id_map and run 3 dummy similarity searches."""
    print("\n[Verify] Loading cbm_faiss.index and chunk_id_map.json for similarity search check...")
    index = faiss.read_index(str(faiss_index_path))
    with open(chunk_id_map_path, "r", encoding="utf-8") as f:
        chunk_id_map: List[str] = json.load(f)

    if hasattr(index, "nprobe"):
        index.nprobe = min(args.nprobe, index.nlist)

    if model is None:
        model = _load_model(
            model_name=args.model_name,
            max_seq_length=args.max_seq_length,
            device=device,
            local_files_only=args.local_files_only,
        )

    dummy_queries = [
        "Shortness of breath and COPD exacerbation treated with furosemide and bronchodilators.",
        "HIV infection managed with antiretroviral therapy including raltegravir and emtricitabine-tenofovir.",
        "Chest radiograph showing bilateral pleural effusions and pulmonary vascular congestion.",
    ]
    q_embs = _encode_texts(model, dummy_queries, batch_size=3, device=device)
    q_embs = np.ascontiguousarray(q_embs, dtype=np.float32)

    k = min(5, index.ntotal)
    scores, indices = index.search(q_embs, k)

    for q_idx, query_text in enumerate(dummy_queries):
        print(f"\n  Query {q_idx + 1}: {query_text}")
        for rank in range(k):
            vec_id = int(indices[q_idx, rank])
            score = float(scores[q_idx, rank])
            cid = chunk_id_map[vec_id] if 0 <= vec_id < len(chunk_id_map) else "<invalid>"
            print(f"    #{rank + 1}: chunk_id={cid:<36} | score={score:.4f}")

    print("\n[Deliverable File Sizes]")
    for p in (faiss_index_path, chunk_id_map_path, manifest_path):
        size_mb = p.stat().st_size / (1024 ** 2)
        print(f"  {p.name:<22}: {size_mb:8.2f} MB ({p.stat().st_size:,} bytes)")


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    ckpt, model = encode_to_shards(args, device=device)
    faiss_index_path, chunk_id_map_path, effective_nlist = build_faiss_index(args, ckpt)

    build_time_sec = round(time.perf_counter() - t0, 2)
    manifest = {
        "model_name": args.model_name,
        "embedding_dim": int(ckpt["embedding_dim"]),
        "total_vectors": int(ckpt["total_encoded"]),
        "index_type": args.index_type,
        "nlist": effective_nlist,
        "requested_nlist": args.nlist,
        "nprobe": args.nprobe if args.index_type != "flat_ip" else None,
        "shard_dtype": args.shard_dtype,
        "max_seq_length": args.max_seq_length,
        "device": device,
        "total_build_time_sec": build_time_sec,
    }
    manifest_path = args.output_dir / "index_manifest.json"
    _atomic_write_json(manifest_path, manifest)

    print(
        f"\n[Done] Built {args.index_type} FAISS index with {manifest['total_vectors']:,} vectors "
        f"(dim={manifest['embedding_dim']}) in {build_time_sec:.2f} s."
    )

    if not args.skip_verify:
        verify_index(
            faiss_index_path=faiss_index_path,
            chunk_id_map_path=chunk_id_map_path,
            manifest_path=manifest_path,
            args=args,
            device=device,
            model=model,
        )


if __name__ == "__main__":
    main()
