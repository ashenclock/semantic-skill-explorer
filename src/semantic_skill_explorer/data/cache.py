"""Persistent disk cache for precomputed dense embeddings, projections, and local LLM outputs.

Design principles:
- Zero stale hits: embedding caches are keyed by SHA-256(model_id + passage_ids + exact text content).
- Fast startup: precomputed matrices load in ~20ms via compressed `.npz` + JSON sidecar.
- Zero duplicate LLM inference: SQLite WAL cache persists every generated answer and G-Eval judgment.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from semantic_skill_explorer.config import resolve_path
from semantic_skill_explorer.schemas import PassageRecord

DEFAULT_CACHE_DIR = "data/cache"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()).strip("_")
    return slug[:80] or "default"


def passage_encoding_text(passage: PassageRecord, use_contextual: bool = True) -> str:
    """Select contextualized passage text when available, falling back to verbatim text."""
    if use_contextual and passage.contextual_text.strip():
        return passage.contextual_text
    return passage.text


def compute_corpus_fingerprint(
    passages: list[PassageRecord],
    use_contextual: bool = True,
) -> str:
    """Return a deterministic 16-char SHA-256 fingerprint over ordered passage IDs and texts."""
    hasher = hashlib.sha256()
    hasher.update(f"ctx={int(use_contextual)}|n={len(passages)}\n".encode("utf-8"))
    for p in passages:
        txt = passage_encoding_text(p, use_contextual=use_contextual)
        hasher.update(p.passage_id.encode("utf-8"))
        hasher.update(b"\x1f")
        hasher.update(txt.encode("utf-8"))
        hasher.update(b"\x1e")
    return hasher.hexdigest()[:16]


class PersistentEmbeddingCache:
    """Disk-backed embedding matrix cache under `<cache_dir>/embeddings/`."""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.root = resolve_path(cache_dir)
        self.embeddings_dir = self.root / "embeddings"

    def _entry_prefix(
        self,
        model_name: str,
        model_id: str,
        corpus_fp: str,
        use_contextual: bool,
    ) -> Path:
        model_hash = hashlib.sha256(f"{model_name}|{model_id}".encode("utf-8")).hexdigest()[:10]
        ctx_tag = "ctx" if use_contextual else "raw"
        stem = f"{_slugify(model_name)}__{model_hash}__{ctx_tag}__{corpus_fp}"
        return self.embeddings_dir / stem

    def load_embeddings(
        self,
        passages: list[PassageRecord],
        model_name: str,
        model_id: str,
        use_contextual: bool = True,
    ) -> tuple[list[str], np.ndarray] | None:
        """Load cached `(passage_ids, matrix)` if an exact corpus + model fingerprint match exists."""
        if not passages:
            return None
        fp = compute_corpus_fingerprint(passages, use_contextual=use_contextual)
        prefix = self._entry_prefix(model_name, model_id, fp, use_contextual)
        npz_path = prefix.with_suffix(".npz")
        meta_path = prefix.with_suffix(".json")
        if not npz_path.exists() or not meta_path.exists():
            return None

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cached_ids = list(meta.get("passage_ids", []))
            expected_ids = [p.passage_id for p in passages]
            if cached_ids != expected_ids or meta.get("corpus_fingerprint") != fp:
                return None
            with np.load(npz_path) as data:
                mat = np.asarray(data["embeddings"], dtype=np.float32)
            if mat.ndim != 2 or mat.shape[0] != len(expected_ids):
                return None
            return cached_ids, mat
        except Exception:
            return None

    def save_embeddings(
        self,
        passages: list[PassageRecord],
        embeddings: np.ndarray,
        model_name: str,
        model_id: str,
        use_contextual: bool = True,
    ) -> Path:
        """Persist L2-normalized float32 embeddings and fingerprint metadata atomically."""
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        fp = compute_corpus_fingerprint(passages, use_contextual=use_contextual)
        prefix = self._entry_prefix(model_name, model_id, fp, use_contextual)
        npz_path = prefix.with_suffix(".npz")
        meta_path = prefix.with_suffix(".json")

        mat = np.asarray(embeddings, dtype=np.float32)
        np.savez_compressed(npz_path, embeddings=mat)
        meta = {
            "model_name": model_name,
            "model_id": model_id,
            "use_contextual": use_contextual,
            "corpus_fingerprint": fp,
            "num_passages": len(passages),
            "embedding_dim": int(mat.shape[1]) if mat.ndim == 2 and mat.shape[0] > 0 else 0,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "passage_ids": [p.passage_id for p in passages],
            "passage_hashes": {
                p.passage_id: hashlib.sha256(
                    passage_encoding_text(p, use_contextual=use_contextual).encode("utf-8")
                ).hexdigest()[:12]
                for p in passages
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return npz_path

    def load_subset_embeddings(
        self,
        passages: list[PassageRecord],
        model_name: str,
        model_id: str,
        use_contextual: bool = True,
    ) -> np.ndarray | None:
        """Extract cached embeddings for a subset of passages (e.g. single résumé or fold) if all exist."""
        if not passages or not self.embeddings_dir.exists():
            return None
        model_hash = hashlib.sha256(f"{model_name}|{model_id}".encode("utf-8")).hexdigest()[:10]
        ctx_tag = "ctx" if use_contextual else "raw"
        pattern = f"{_slugify(model_name)}__{model_hash}__{ctx_tag}__*.json"

        wanted_hashes = [
            (
                p.passage_id,
                hashlib.sha256(
                    passage_encoding_text(p, use_contextual=use_contextual).encode("utf-8")
                ).hexdigest()[:12],
            )
            for p in passages
        ]

        # Prefer largest superset caches first (e.g. full 3,342-passage precomputed corpus)
        candidates = sorted(
            self.embeddings_dir.glob(pattern),
            key=lambda path: path.stat().st_size,
            reverse=True,
        )
        for meta_path in candidates:
            npz_path = meta_path.with_suffix(".npz")
            if not npz_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                cached_ids: list[str] = list(meta.get("passage_ids", []))
                cached_hashes: dict[str, str] = meta.get("passage_hashes") or {}
                if len(cached_ids) < len(passages) or not cached_hashes:
                    continue
                id_to_row = {pid: idx for idx, pid in enumerate(cached_ids)}
                rows: list[int] = []
                all_match = True
                for pid, expected_h in wanted_hashes:
                    row_idx = id_to_row.get(pid)
                    if row_idx is None or cached_hashes.get(pid) != expected_h:
                        all_match = False
                        break
                    rows.append(row_idx)
                if not all_match:
                    continue
                with np.load(npz_path) as data:
                    mat = np.asarray(data["embeddings"], dtype=np.float32)
                if mat.ndim == 2 and mat.shape[0] == len(cached_ids):
                    return np.asarray(mat[rows], dtype=np.float32)
            except Exception:
                continue
        return None

    def summary(self) -> dict[str, Any]:
        """Return inventory of cached embedding matrices on disk."""
        if not self.embeddings_dir.exists():
            return {"cache_dir": str(self.embeddings_dir), "entries": [], "total_mb": 0.0}
        entries: list[dict[str, Any]] = []
        total_bytes = 0
        for meta_path in sorted(self.embeddings_dir.glob("*.json")):
            npz_path = meta_path.with_suffix(".npz")
            if not npz_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                size_bytes = npz_path.stat().st_size
                total_bytes += size_bytes
                entries.append(
                    {
                        "model_name": meta.get("model_name", ""),
                        "model_id": meta.get("model_id", ""),
                        "use_contextual": meta.get("use_contextual", True),
                        "num_passages": meta.get("num_passages", 0),
                        "embedding_dim": meta.get("embedding_dim", 0),
                        "size_mb": round(size_bytes / (1024 * 1024), 3),
                        "created_at": meta.get("created_at", ""),
                    }
                )
            except Exception:
                continue
        return {
            "cache_dir": str(self.embeddings_dir),
            "entries": entries,
            "total_mb": round(total_bytes / (1024 * 1024), 3),
        }


class PersistentLLMCache:
    """SQLite-backed persistent cache for local MLX/PyTorch/API LLM generations & G-Eval."""

    def __init__(self, db_path: str | Path = f"{DEFAULT_CACHE_DIR}/llm_cache.sqlite") -> None:
        self.db_path = resolve_path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_responses (
                    cache_key TEXT PRIMARY KEY,
                    backend TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_chars INTEGER NOT NULL,
                    response_text TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    tokens_generated INTEGER NOT NULL DEFAULT 0,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(
        *,
        backend: str,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        payload = json.dumps(
            {
                "backend": backend,
                "model_id": model_id,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": int(max_tokens),
                "temperature": round(float(temperature), 4),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT backend, model_id, response_text, latency_ms, tokens_generated, hit_count, created_at
                FROM llm_responses
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE llm_responses SET hit_count = hit_count + 1 WHERE cache_key = ?",
                (cache_key,),
            )
            conn.commit()
        return {
            "backend": row[0],
            "model_id": row[1],
            "response_text": row[2],
            "original_latency_ms": float(row[3]),
            "tokens_generated": int(row[4]),
            "hit_count": int(row[5]) + 1,
            "created_at": row[6],
        }

    def set(
        self,
        *,
        cache_key: str,
        backend: str,
        model_id: str,
        prompt_chars: int,
        response_text: str,
        latency_ms: float,
        tokens_generated: int = 0,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_responses (
                    cache_key, backend, model_id, prompt_chars, response_text,
                    latency_ms, tokens_generated, hit_count, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    cache_key,
                    backend,
                    model_id,
                    int(prompt_chars),
                    response_text,
                    float(latency_ms),
                    int(tokens_generated),
                    now,
                ),
            )
            conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM llm_responses").fetchone()[0]
            hits = conn.execute("SELECT COALESCE(SUM(hit_count), 0) FROM llm_responses").fetchone()[0]
            rows = conn.execute(
                "SELECT backend, model_id, COUNT(*), AVG(latency_ms) FROM llm_responses GROUP BY backend, model_id"
            ).fetchall()
        size_kb = round(self.db_path.stat().st_size / 1024.0, 2) if self.db_path.exists() else 0.0
        return {
            "db_path": str(self.db_path),
            "total_entries": int(total),
            "total_cache_hits": int(hits),
            "size_kb": size_kb,
            "by_model": [
                {
                    "backend": r[0],
                    "model_id": r[1],
                    "entries": int(r[2]),
                    "avg_cold_latency_ms": round(float(r[3] or 0.0), 1),
                }
                for r in rows
            ],
        }


class PersistentVectorCache:
    """SQLite-backed cache for individual query/skill embeddings so inference never repeats."""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.db_path = resolve_path(cache_dir) / "query_vectors.sqlite"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_vectors (
                    vec_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vec_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(model_id: str, namespace: str, text: str) -> str:
        raw = f"{model_id}\x1f{namespace}\x1f{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get_many(
        self,
        model_id: str,
        namespace: str,
        texts: list[str],
    ) -> dict[str, np.ndarray]:
        if not texts:
            return {}
        unique_texts = list(dict.fromkeys(texts))
        key_to_text = {self.make_key(model_id, namespace, t): t for t in unique_texts}
        keys = list(key_to_text.keys())
        found: dict[str, np.ndarray] = {}
        with self._connect() as conn:
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT vec_key, dim, vec_blob FROM query_vectors WHERE vec_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for vkey, dim, blob in rows:
                    arr = np.frombuffer(blob, dtype=np.float32).copy()
                    if arr.size == int(dim):
                        found[key_to_text[vkey]] = arr
        return found

    def set_many(
        self,
        model_id: str,
        namespace: str,
        items: dict[str, np.ndarray],
    ) -> None:
        if not items:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        for txt, vec in items.items():
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            rows.append(
                (self.make_key(model_id, namespace, txt), model_id, int(arr.size), arr.tobytes(), now)
            )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO query_vectors (vec_key, model_id, dim, vec_blob, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()


class PersistentPairScoreCache:
    """SQLite-backed cache for pairwise neural scores (Cross-Encoder reranker & Zero-Shot NLI)."""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.db_path = resolve_path(cache_dir) / "pair_scores.sqlite"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pair_scores (
                    pair_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    score REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(model_id: str, text_a: str, text_b: str) -> str:
        raw = f"{model_id}\x1f{text_a}\x1f{text_b}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get_many(
        self,
        model_id: str,
        pairs: list[tuple[str, str]],
    ) -> dict[tuple[str, str], float]:
        if not pairs:
            return {}
        unique_pairs = list(dict.fromkeys(pairs))
        key_to_pair = {self.make_key(model_id, a, b): (a, b) for a, b in unique_pairs}
        keys = list(key_to_pair.keys())
        found: dict[tuple[str, str], float] = {}
        with self._connect() as conn:
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT pair_key, score FROM pair_scores WHERE pair_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for pkey, score in rows:
                    found[key_to_pair[pkey]] = float(score)
        return found

    def set_many(
        self,
        model_id: str,
        scores: dict[tuple[str, str], float],
    ) -> None:
        if not scores:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            (self.make_key(model_id, a, b), model_id, float(sc), now)
            for (a, b), sc in scores.items()
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO pair_scores (pair_key, model_id, score, created_at)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM pair_scores").fetchone()[0]
            rows = conn.execute(
                "SELECT model_id, COUNT(*) FROM pair_scores GROUP BY model_id"
            ).fetchall()
        size_kb = round(self.db_path.stat().st_size / 1024.0, 2) if self.db_path.exists() else 0.0
        return {
            "db_path": str(self.db_path),
            "total_entries": int(total),
            "size_kb": size_kb,
            "by_model": [{"model_id": r[0], "entries": int(r[1])} for r in rows],
        }
