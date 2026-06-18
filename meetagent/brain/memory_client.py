"""
FAISS (nearest-neighbour search) + SQLite (full text + metadata).
Fixed: id_map keeps FAISS position → SQLite rowid in sync — survives restarts.
Thread-safe via asyncio.Lock.
"""
import asyncio
import json
import sqlite3
from pathlib import Path

import faiss
import numpy as np
from loguru import logger

from meetagent.config import (
    MEMORY_DB_PATH, MEMORY_INDEX_PATH, EMBEDDING_MODEL, MEMORY_TOP_K
)


class AgentMemory:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        Path(MEMORY_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        self._model = SentenceTransformer(EMBEDDING_MODEL)
        self._dim = 384
        self._lock = asyncio.Lock()
        self._conn = sqlite3.connect(MEMORY_DB_PATH, check_same_thread=False)
        self._init_db()
        self._index, self._id_map = self._load_index()

    # ── DB ────────────────────────────────────────────────────────────────

    def _init_db(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                text      TEXT NOT NULL,
                metadata  TEXT DEFAULT '{}',
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_ts ON memories(timestamp);
        """)
        self._conn.commit()

    def _load_index(self) -> tuple[faiss.Index, list[int]]:
        index_path = Path(MEMORY_INDEX_PATH)
        map_path   = index_path.with_suffix(".map.json")
        if index_path.exists() and map_path.exists():
            index  = faiss.read_index(str(index_path))
            id_map = json.loads(map_path.read_text())
            logger.info(f"Loaded FAISS index: {index.ntotal} vectors")
            return index, id_map
        return faiss.IndexFlatL2(self._dim), []

    def _save_index(self):
        faiss.write_index(self._index, MEMORY_INDEX_PATH)
        Path(MEMORY_INDEX_PATH).with_suffix(".map.json").write_text(
            json.dumps(self._id_map)
        )

    # ── Public API (async) ─────────────────────────────────────────────────

    async def add(self, text: str, metadata: dict | None = None) -> int:
        async with self._lock:
            metadata = metadata or {}
            vec = self._model.encode([text])[0].astype("float32")
            cur = self._conn.execute(
                "INSERT INTO memories (text, metadata) VALUES (?, ?)",
                (text, json.dumps(metadata)),
            )
            self._conn.commit()
            rowid = cur.lastrowid
            self._index.add(np.array([vec]))
            self._id_map.append(rowid)
            self._save_index()
            return rowid

    async def search(self, query: str, k: int = MEMORY_TOP_K) -> list[dict]:
        async with self._lock:
            if self._index.ntotal == 0:
                return []
            vec = self._model.encode([query])[0].astype("float32")
            k = min(k, self._index.ntotal)
            distances, indices = self._index.search(np.array([vec]), k)
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(self._id_map):
                    continue
                rowid = self._id_map[idx]
                row = self._conn.execute(
                    "SELECT text, metadata, timestamp FROM memories WHERE id=?",
                    (rowid,),
                ).fetchone()
                if row:
                    results.append({
                        "text":      row[0],
                        "metadata":  json.loads(row[1]),
                        "timestamp": row[2],
                        "score":     float(dist),
                    })
            return results

    async def get_recent(self, n: int = 10) -> list[dict]:
        rows = self._conn.execute(
            "SELECT text, metadata, timestamp FROM memories ORDER BY timestamp DESC LIMIT ?",
            (n,),
        ).fetchall()
        return [{"text": r[0], "metadata": json.loads(r[1]), "timestamp": r[2]} for r in rows]

    # ── Public API (sync) — used by sync bridge handler ─────────────────────

    def add_sync(self, text: str, metadata: dict | None = None) -> int:
        metadata = metadata or {}
        vec = self._model.encode([text])[0].astype("float32")
        cur = self._conn.execute(
            "INSERT INTO memories (text, metadata) VALUES (?, ?)",
            (text, json.dumps(metadata)),
        )
        self._conn.commit()
        rowid = cur.lastrowid
        self._index.add(np.array([vec]))
        self._id_map.append(rowid)
        self._save_index()
        return rowid

    def search_sync(self, query: str, k: int = MEMORY_TOP_K) -> list[dict]:
        if self._index.ntotal == 0:
            return []
        vec = self._model.encode([query])[0].astype("float32")
        k = min(k, self._index.ntotal)
        distances, indices = self._index.search(np.array([vec]), k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self._id_map):
                continue
            rowid = self._id_map[idx]
            row = self._conn.execute(
                "SELECT text, metadata, timestamp FROM memories WHERE id=?",
                (rowid,),
            ).fetchone()
            if row:
                results.append({
                    "text":      row[0],
                    "metadata":  json.loads(row[1]),
                    "timestamp": row[2],
                    "score":     float(dist),
                })
        return results

    def close(self):
        self._conn.close()
