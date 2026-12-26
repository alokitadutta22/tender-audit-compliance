"""
================================================================================
 Argus Bid AI — PostgreSQL + pgvector storage layer
================================================================================
 Everything the app stores lives here, in one PostgreSQL database:

   workspaces, tender_documents   the Master BID / NIT and where the user got to
   vendors, vendor_documents      vendor submissions and their extracted text
   audit_results                  one verdict per vendor, with its scores
   vector_indexes, parent_chunks,
   child_chunks                   the RAG chunks and their pgvector embeddings
   embedding_cache                embeddings already paid for, keyed by text hash

 The connection string comes from DATABASE_URL (environment or .env file).
 Without it the app still runs, but only for the current browser session, and
 the RAG modes are unavailable.
================================================================================
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psycopg
from dotenv import load_dotenv
from langchain_core.documents import Document
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

load_dotenv()

logger = logging.getLogger("database")

# The app has no login, so everyone shares one workspace.
DEFAULT_WORKSPACE = "default"

# Any fixed number works: it stops two processes creating the tables at once.
_SCHEMA_LOCK_ID = 44712026

# rules / result use JSON rather than JSONB because JSONB reorders object keys,
# and the UI shows specs and checklists in the order the tender lists them.
#
# child_chunks.embedding has no fixed dimension because the embedding model is
# selectable (MiniLM 384, nomic 768, Gemini 3072). There is deliberately no HNSW
# index: every search is limited to one vendor's chunks, a few thousand rows at
# most, so an exact scan is fast and never misses a match.
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS workspaces (
    key             TEXT PRIMARY KEY,
    tender_no       TEXT NOT NULL DEFAULT '',
    bid_source      TEXT NOT NULL DEFAULT '',
    bid_file_id     TEXT NOT NULL DEFAULT '',
    bid_text        TEXT NOT NULL DEFAULT '',
    last_bid_hash   TEXT NOT NULL DEFAULT '',
    rules           JSON,
    explanations    JSON NOT NULL DEFAULT '[]',
    narrative       TEXT,
    processed       BOOLEAN NOT NULL DEFAULT FALSE,
    pipeline_stage  TEXT NOT NULL DEFAULT 'upload',
    bid_confirmed   BOOLEAN NOT NULL DEFAULT FALSE,
    has_results     BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE workspaces ADD COLUMN IF NOT EXISTS log_events JSON NOT NULL DEFAULT '[]';

CREATE TABLE IF NOT EXISTS tender_documents (
    workspace_key   TEXT NOT NULL REFERENCES workspaces(key) ON DELETE CASCADE,
    filename        TEXT NOT NULL,
    position        INTEGER NOT NULL,
    content         TEXT NOT NULL,
    file_path       TEXT,
    PRIMARY KEY (workspace_key, filename)
);

CREATE TABLE IF NOT EXISTS vendors (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    workspace_key   TEXT NOT NULL REFERENCES workspaces(key) ON DELETE CASCADE,
    name            TEXT NOT NULL,
    position        INTEGER NOT NULL,
    UNIQUE (workspace_key, name)
);

CREATE TABLE IF NOT EXISTS vendor_documents (
    vendor_id       BIGINT NOT NULL REFERENCES vendors(id) ON DELETE CASCADE,
    filename        TEXT NOT NULL,
    position        INTEGER NOT NULL,
    content         TEXT NOT NULL,
    read_error      TEXT,
    file_path       TEXT,
    file_mtime      DOUBLE PRECISION,
    file_size       BIGINT,
    PRIMARY KEY (vendor_id, filename)
);

CREATE TABLE IF NOT EXISTS audit_results (
    vendor_id       BIGINT PRIMARY KEY REFERENCES vendors(id) ON DELETE CASCADE,
    files_hash      TEXT,
    is_current      BOOLEAN NOT NULL,
    status          TEXT NOT NULL,
    disqualified    BOOLEAN NOT NULL,
    score           DOUBLE PRECISION NOT NULL,
    mandatory_score DOUBLE PRECISION NOT NULL,
    preferred_score DOUBLE PRECISION NOT NULL,
    rank            INTEGER,
    result          JSON NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS vector_indexes (
    id              UUID PRIMARY KEY,
    workspace_key   TEXT NOT NULL REFERENCES workspaces(key) ON DELETE CASCADE,
    vendor_name     TEXT NOT NULL,
    fingerprint     TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (workspace_key, vendor_name)
);

CREATE TABLE IF NOT EXISTS parent_chunks (
    id              UUID PRIMARY KEY,
    index_id        UUID NOT NULL REFERENCES vector_indexes(id) ON DELETE CASCADE,
    content         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS parent_chunks_index_id ON parent_chunks (index_id);

CREATE TABLE IF NOT EXISTS child_chunks (
    index_id        UUID NOT NULL REFERENCES vector_indexes(id) ON DELETE CASCADE,
    position        INTEGER NOT NULL,
    parent_id       UUID NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
    source          TEXT NOT NULL,
    page            INTEGER NOT NULL,
    doc_type        TEXT NOT NULL,
    content         TEXT NOT NULL,
    embedding       VECTOR NOT NULL,
    PRIMARY KEY (index_id, position)
);
CREATE INDEX IF NOT EXISTS child_chunks_parent_id ON child_chunks (parent_id);

CREATE TABLE IF NOT EXISTS embedding_cache (
    key             TEXT PRIMARY KEY,
    embedding       VECTOR NOT NULL
);
"""


class DatabaseNotConfigured(RuntimeError):
    """Raised when something needs PostgreSQL but DATABASE_URL is not set."""


# ---------------------------------------------------------------------------
# Connection handling
# ---------------------------------------------------------------------------
_pool: Optional[ConnectionPool] = None
_pool_lock = threading.Lock()


def is_configured() -> bool:
    return bool(os.environ.get("DATABASE_URL", "").strip())


def _open_pool() -> ConnectionPool:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise DatabaseNotConfigured(
            "DATABASE_URL is not set. Point it at a PostgreSQL database with the pgvector extension."
        )

    # The vector type has to exist before pooled connections can register it.
    with psycopg.connect(url, connect_timeout=10, prepare_threshold=None) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK_ID,))
        conn.execute(SCHEMA)

    return ConnectionPool(
        url,
        min_size=1,
        max_size=5,
        timeout=15,
        # Hosted databases drop idle connections, so test each one before use.
        check=ConnectionPool.check_connection,
        configure=register_vector,
        # Prepared statements break behind PgBouncer, which Neon and Supabase use.
        kwargs={"connect_timeout": 10, "prepare_threshold": None},
        open=True,
    )


def connection():
    """A pooled connection that commits on success and rolls back on error."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = _open_pool()
    return _pool.connection()


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


def _clean(value: Any) -> Any:
    """Drops characters PDF extraction can emit but PostgreSQL cannot store."""
    if isinstance(value, str):
        return _UNSTORABLE.sub("", value)
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _to_json(value: Any) -> str:
    return json.dumps(_clean(value), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Workspace: tender, vendors and audit results
# ---------------------------------------------------------------------------
def save_workspace(data: Dict[str, Any], workspace: str = DEFAULT_WORKSPACE) -> None:
    """Saves the whole app state in one transaction, so a crash can't leave half of it."""
    data = _clean(data)
    bid = data.get("bid")
    results = data.get("results")

    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO workspaces (key, tender_no, bid_source, bid_file_id, bid_text, last_bid_hash,
                                    rules, explanations, narrative, processed, pipeline_stage,
                                    bid_confirmed, has_results, log_events)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (key) DO UPDATE SET
                tender_no = EXCLUDED.tender_no, bid_source = EXCLUDED.bid_source,
                bid_file_id = EXCLUDED.bid_file_id, bid_text = EXCLUDED.bid_text,
                last_bid_hash = EXCLUDED.last_bid_hash, rules = EXCLUDED.rules,
                explanations = EXCLUDED.explanations, narrative = EXCLUDED.narrative,
                processed = EXCLUDED.processed, pipeline_stage = EXCLUDED.pipeline_stage,
                bid_confirmed = EXCLUDED.bid_confirmed, has_results = EXCLUDED.has_results,
                log_events = EXCLUDED.log_events,
                updated_at = now()
            """,
            (
                workspace,
                (bid or {}).get("tender_id") or "",
                data.get("bid_source") or "",
                data.get("bid_file_id") or "",
                data.get("bid_text") or "",
                data.get("last_bid_hash") or "",
                _to_json(bid) if bid is not None else None,
                _to_json(data.get("xai") or []),
                data.get("narrative"),
                bool(data.get("processed")),
                data.get("pipeline_stage") or "upload",
                bool(data.get("bid_confirmed")),
                results is not None,
                _to_json(data.get("log_events") or []),
            ),
        )
        _save_tender_documents(cur, workspace, data)
        vendor_ids = _save_vendors(cur, workspace, data)
        _save_results(cur, vendor_ids, results or [], data.get("audit_cache") or {})


def _save_tender_documents(cur: psycopg.Cursor, workspace: str, data: Dict[str, Any]) -> None:
    files = data.get("bid_files") or {}
    paths = data.get("bid_paths") or {}
    cur.execute(
        "DELETE FROM tender_documents WHERE workspace_key = %s AND filename <> ALL(%s)",
        (workspace, list(files)),
    )
    cur.executemany(
        """
        INSERT INTO tender_documents (workspace_key, filename, position, content, file_path)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (workspace_key, filename) DO UPDATE SET
            position = EXCLUDED.position, content = EXCLUDED.content, file_path = EXCLUDED.file_path
        """,
        [(workspace, name, i, text, paths.get(name)) for i, (name, text) in enumerate(files.items())],
    )


def _save_vendors(cur: psycopg.Cursor, workspace: str, data: Dict[str, Any]) -> Dict[str, int]:
    vendors = data.get("vendor_files") or {}
    names = list(vendors)

    # Removing a vendor also removes its documents, result and embeddings.
    cur.execute("DELETE FROM vendors WHERE workspace_key = %s AND name <> ALL(%s)", (workspace, names))
    cur.execute(
        "DELETE FROM vector_indexes WHERE workspace_key = %s AND vendor_name <> ALL(%s)", (workspace, names)
    )

    vendor_ids: Dict[str, int] = {}
    for position, (name, files) in enumerate(vendors.items()):
        cur.execute(
            """
            INSERT INTO vendors (workspace_key, name, position) VALUES (%s, %s, %s)
            ON CONFLICT (workspace_key, name) DO UPDATE SET position = EXCLUDED.position
            RETURNING id
            """,
            (workspace, name, position),
        )
        vendor_id = vendor_ids[name] = cur.fetchone()[0]

        errors = (data.get("vendor_errors") or {}).get(name) or {}
        paths = (data.get("vendor_paths") or {}).get(name) or {}
        stats = (data.get("vendor_mtime") or {}).get(name) or {}
        cur.execute(
            "DELETE FROM vendor_documents WHERE vendor_id = %s AND filename <> ALL(%s)",
            (vendor_id, list(files)),
        )
        cur.executemany(
            """
            INSERT INTO vendor_documents
                (vendor_id, filename, position, content, read_error, file_path, file_mtime, file_size)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (vendor_id, filename) DO UPDATE SET
                position = EXCLUDED.position, content = EXCLUDED.content,
                read_error = EXCLUDED.read_error, file_path = EXCLUDED.file_path,
                file_mtime = EXCLUDED.file_mtime, file_size = EXCLUDED.file_size
            """,
            [
                (vendor_id, filename, i, text or "", errors.get(filename), paths.get(filename),
                 stats.get(filename, {}).get("mtime"), stats.get(filename, {}).get("size"))
                for i, (filename, text) in enumerate(files.items())
            ],
        )
    return vendor_ids


def _save_results(cur: psycopg.Cursor, vendor_ids: Dict[str, int], results: List[Dict[str, Any]],
                  audit_cache: Dict[str, Dict[str, Any]]) -> None:
    """Stores one row per audited vendor.

    `results` is what the dashboard shows. `audit_cache` adds the hash of the files each verdict
    was based on, so that an unchanged vendor is not audited again.
    """
    rows: Dict[str, Tuple[Optional[str], bool, Dict[str, Any]]] = {
        r["name"]: (None, True, r) for r in results
    }
    for name, entry in audit_cache.items():
        if entry.get("result"):
            rows[name] = (entry["hash"], name in rows, entry["result"])
    rows = {name: row for name, row in rows.items() if name in vendor_ids}

    cur.execute(
        "DELETE FROM audit_results WHERE vendor_id = ANY(%s) AND vendor_id <> ALL(%s)",
        (list(vendor_ids.values()), [vendor_ids[name] for name in rows]),
    )
    cur.executemany(
        """
        INSERT INTO audit_results (vendor_id, files_hash, is_current, status, disqualified, score,
                                   mandatory_score, preferred_score, rank, result)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (vendor_id) DO UPDATE SET
            files_hash = EXCLUDED.files_hash, is_current = EXCLUDED.is_current,
            status = EXCLUDED.status, disqualified = EXCLUDED.disqualified, score = EXCLUDED.score,
            mandatory_score = EXCLUDED.mandatory_score, preferred_score = EXCLUDED.preferred_score,
            rank = EXCLUDED.rank, result = EXCLUDED.result, updated_at = now()
        """,
        [
            (vendor_ids[name], files_hash, is_current, r["status"], r["disqualified"], r["score"],
             r["mandatory_score"], r["preferred_score"], r["rank"], _to_json(r))
            for name, (files_hash, is_current, r) in rows.items()
        ],
    )


def load_workspace(workspace: str = DEFAULT_WORKSPACE) -> Optional[Dict[str, Any]]:
    """Returns the state in the shape save_workspace takes, or None if nothing is saved."""
    with connection() as conn, conn.cursor() as cur:
        row = cur.execute(
            """
            SELECT bid_source, bid_file_id, bid_text, last_bid_hash, rules, explanations, narrative,
                   processed, pipeline_stage, bid_confirmed, has_results, log_events
            FROM workspaces WHERE key = %s
            """,
            (workspace,),
        ).fetchone()
        if row is None:
            return None

        data: Dict[str, Any] = {
            "bid_source": row[0], "bid_file_id": row[1], "bid_text": row[2], "last_bid_hash": row[3],
            "bid": row[4], "xai": row[5], "narrative": row[6], "processed": row[7],
            "pipeline_stage": row[8], "bid_confirmed": row[9], "log_events": row[11],
            "results": [] if row[10] else None,
            "bid_files": {}, "bid_paths": {}, "audit_cache": {},
            "vendor_files": {}, "vendor_errors": {}, "vendor_paths": {}, "vendor_mtime": {},
        }

        cur.execute(
            "SELECT filename, content, file_path FROM tender_documents WHERE workspace_key = %s ORDER BY position",
            (workspace,),
        )
        for filename, content, path in cur:
            data["bid_files"][filename] = content
            if path:
                data["bid_paths"][filename] = path

        cur.execute(
            """
            SELECT v.name, d.filename, d.content, d.read_error, d.file_path, d.file_mtime, d.file_size
            FROM vendors v LEFT JOIN vendor_documents d ON d.vendor_id = v.id
            WHERE v.workspace_key = %s ORDER BY v.position, d.position
            """,
            (workspace,),
        )
        for name, filename, content, error, path, mtime, size in cur:
            files = data["vendor_files"].setdefault(name, {})
            errors = data["vendor_errors"].setdefault(name, {})
            if filename is None:
                continue
            files[filename] = content
            errors[filename] = error
            if path:
                data["vendor_paths"].setdefault(name, {})[filename] = path
            if mtime is not None:
                data["vendor_mtime"].setdefault(name, {})[filename] = {"mtime": mtime, "size": size}

        cur.execute(
            """
            SELECT v.name, r.files_hash, r.is_current, r.result
            FROM audit_results r JOIN vendors v ON v.id = r.vendor_id
            WHERE v.workspace_key = %s ORDER BY v.position
            """,
            (workspace,),
        )
        for name, files_hash, is_current, result in cur:
            if files_hash:
                data["audit_cache"][name] = {"hash": files_hash, "result": result}
            if is_current and data["results"] is not None:
                data["results"].append(result)

    return data


def delete_workspace(workspace: str = DEFAULT_WORKSPACE) -> None:
    """Deletes the tender and, through the foreign keys, everything that belongs to it."""
    with connection() as conn:
        conn.execute("DELETE FROM workspaces WHERE key = %s", (workspace,))


# ---------------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------------
def get_cached_embeddings(keys: Sequence[str]) -> Dict[str, List[float]]:
    with connection() as conn:
        rows = conn.execute("SELECT key, embedding FROM embedding_cache WHERE key = ANY(%s)", (list(keys),))
        return {key: embedding.to_list() for key, embedding in rows}


def cache_embeddings(embeddings: Dict[str, List[float]]) -> None:
    with connection() as conn, conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO embedding_cache (key, embedding) VALUES (%s, %s) ON CONFLICT (key) DO NOTHING",
            [(key, Vector(embedding)) for key, embedding in embeddings.items()],
        )


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------
class PgVectorStore:
    """One vendor's chunks. Every query is limited to that vendor's index_id."""

    def __init__(self, index_id: uuid.UUID, embeddings: Any):
        self.index_id = index_id
        self.embeddings = embeddings

    @classmethod
    def find(cls, vendor_name: str, fingerprint: str, embeddings: Any,
             workspace: str = DEFAULT_WORKSPACE) -> Optional["PgVectorStore"]:
        """Returns the saved index if it was built from exactly this input."""
        with connection() as conn:
            row = conn.execute(
                "SELECT id FROM vector_indexes WHERE workspace_key = %s AND vendor_name = %s AND fingerprint = %s",
                (workspace, _clean(vendor_name), fingerprint),
            ).fetchone()
        return cls(row[0], embeddings) if row else None

    @classmethod
    def create(cls, vendor_name: str, fingerprint: str, embedding_model: str, embeddings: Any,
               parents: Sequence[Document], children: Sequence[Tuple[int, Document]],
               workspace: str = DEFAULT_WORKSPACE) -> "PgVectorStore":
        """Embeds and saves the chunks, replacing the vendor's previous index.

        Each child is paired with the position of its parent in `parents`.
        """
        texts = [_clean(child.page_content) for _, child in children]
        vectors = embeddings.embed_documents(texts)

        index_id = uuid.uuid4()
        parent_ids = [uuid.uuid4() for _ in parents]
        vendor_name = _clean(vendor_name)

        with connection() as conn, conn.cursor() as cur:
            cur.execute("INSERT INTO workspaces (key) VALUES (%s) ON CONFLICT DO NOTHING", (workspace,))
            cur.execute(
                "DELETE FROM vector_indexes WHERE workspace_key = %s AND vendor_name = %s",
                (workspace, vendor_name),
            )
            cur.execute(
                """
                INSERT INTO vector_indexes (id, workspace_key, vendor_name, fingerprint, embedding_model)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (index_id, workspace, vendor_name, fingerprint, embedding_model),
            )
            with cur.copy("COPY parent_chunks (id, index_id, content) FROM STDIN") as copy:
                for parent_id, parent in zip(parent_ids, parents):
                    copy.write_row((parent_id, index_id, _clean(parent.page_content)))
            with cur.copy(
                "COPY child_chunks (index_id, position, parent_id, source, page, doc_type, content, embedding) "
                "FROM STDIN"
            ) as copy:
                for position, ((parent_pos, child), text, vector) in enumerate(zip(children, texts, vectors)):
                    copy.write_row((
                        index_id, position, parent_ids[parent_pos], _clean(child.metadata["source"]),
                        child.metadata["page"], _clean(child.metadata["doc_type"]), text, Vector(vector),
                    ))
        return cls(index_id, embeddings)

    @staticmethod
    def _to_document(row: Tuple[Any, ...]) -> Document:
        content, source, page, doc_type, parent_id = row
        return Document(
            page_content=content,
            metadata={"source": source, "page": page, "doc_type": doc_type, "doc_id": str(parent_id)},
        )

    def get_documents(self, doc_type: Optional[str] = None) -> List[Document]:
        """All child chunks in document order, optionally of one document type."""
        with connection() as conn:
            rows = conn.execute(
                """
                SELECT content, source, page, doc_type, parent_id FROM child_chunks
                WHERE index_id = %(index)s AND (%(type)s::text IS NULL OR doc_type = %(type)s)
                ORDER BY position
                """,
                {"index": self.index_id, "type": doc_type},
            ).fetchall()
        return [self._to_document(row) for row in rows]

    def similarity_search(self, query: str, k: int, doc_type: Optional[str] = None) -> List[Document]:
        """The k chunks closest to the query by cosine distance (pgvector's <=> operator)."""
        query_vector = Vector(self.embeddings.embed_query(query))
        with connection() as conn:
            rows = conn.execute(
                """
                SELECT content, source, page, doc_type, parent_id FROM child_chunks
                WHERE index_id = %(index)s AND (%(type)s::text IS NULL OR doc_type = %(type)s)
                ORDER BY embedding <=> %(query)s, position
                LIMIT %(k)s
                """,
                {"index": self.index_id, "type": doc_type, "query": query_vector, "k": k},
            ).fetchall()
        return [self._to_document(row) for row in rows]

    def get_parents(self, parent_ids: Sequence[str]) -> Dict[str, str]:
        """Maps parent chunk ids to their text."""
        with connection() as conn:
            rows = conn.execute(
                "SELECT id, content FROM parent_chunks WHERE id = ANY(%s::uuid[])", (list(parent_ids),)
            ).fetchall()
        return {str(parent_id): content for parent_id, content in rows}
