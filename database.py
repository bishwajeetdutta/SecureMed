"""SQLite binary BLOB storage layer for SecureMed."""

import sqlite3
from pathlib import Path


DEFAULT_DB_PATH = "data/securemed.db"


def _get_connection(db_path=DEFAULT_DB_PATH):
    """Open a SQLite connection with foreign keys enabled and parent dir created."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path=DEFAULT_DB_PATH):
    """Create the contexts and encrypted_chunks tables if they do not exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS contexts (
                context_id TEXT PRIMARY KEY,
                scheme TEXT NOT NULL,
                precision_mode TEXT NOT NULL,
                context_blob BLOB NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS encrypted_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                context_id TEXT NOT NULL,
                attribute_name TEXT NOT NULL,
                scheme TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                total_records INTEGER NOT NULL,
                ciphertext_blob BLOB NOT NULL,
                size_bytes INTEGER NOT NULL,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(batch_id, attribute_name, chunk_index),
                FOREIGN KEY (context_id) REFERENCES contexts(context_id)
            );
            """
        )
        conn.commit()


def save_context(db_path, context_id, scheme, precision_mode, context_blob):
    """Store or replace a public+evaluation TenSEAL context BLOB."""
    blob_bytes = bytes(context_blob)
    size_bytes = len(blob_bytes)
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO contexts (
                context_id, scheme, precision_mode, context_blob, size_bytes
            ) VALUES (?, ?, ?, ?, ?);
            """,
            (context_id, scheme, precision_mode, sqlite3.Binary(blob_bytes), size_bytes),
        )
        conn.commit()
    return {
        "context_id": context_id,
        "scheme": scheme,
        "precision_mode": precision_mode,
        "size_bytes": size_bytes,
    }


def get_context(db_path, context_id):
    """Fetch a single stored context (including raw context_blob) or None."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT context_id, scheme, precision_mode, context_blob, size_bytes, created_at
            FROM contexts
            WHERE context_id = ?;
            """,
            (context_id,),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["context_blob"] = bytes(result["context_blob"])
    return result


def list_contexts(db_path):
    """List registered public context metadata (without raw BLOBs)."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT context_id, scheme, precision_mode, size_bytes, created_at
            FROM contexts
            ORDER BY created_at ASC, context_id ASC;
            """
        ).fetchall()
    return [dict(row) for row in rows]


def save_chunk(
    db_path,
    batch_id,
    context_id,
    attribute_name,
    scheme,
    chunk_index,
    chunk_count,
    total_records,
    ciphertext_blob,
):
    """Store or replace a serialized encrypted ciphertext chunk BLOB."""
    blob_bytes = bytes(ciphertext_blob)
    size_bytes = len(blob_bytes)
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO encrypted_chunks (
                batch_id, context_id, attribute_name, scheme,
                chunk_index, chunk_count, total_records, ciphertext_blob, size_bytes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                batch_id,
                context_id,
                attribute_name,
                scheme,
                int(chunk_index),
                int(chunk_count),
                int(total_records),
                sqlite3.Binary(blob_bytes),
                size_bytes,
            ),
        )
        conn.commit()
    return {
        "batch_id": batch_id,
        "context_id": context_id,
        "attribute_name": attribute_name,
        "scheme": scheme,
        "chunk_index": int(chunk_index),
        "chunk_count": int(chunk_count),
        "total_records": int(total_records),
        "size_bytes": size_bytes,
    }


def get_chunks(db_path, batch_id, attribute_name):
    """Return all ordered ciphertext chunks for a batch and attribute."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, batch_id, context_id, attribute_name, scheme,
                   chunk_index, chunk_count, total_records,
                   ciphertext_blob, size_bytes, uploaded_at
            FROM encrypted_chunks
            WHERE batch_id = ? AND attribute_name = ?
            ORDER BY chunk_index ASC;
            """,
            (batch_id, attribute_name),
        ).fetchall()
    chunks = []
    for row in rows:
        item = dict(row)
        item["ciphertext_blob"] = bytes(item["ciphertext_blob"])
        chunks.append(item)
    return chunks


def get_chunk(db_path, batch_id, attribute_name, chunk_index):
    """Return a single ciphertext chunk by batch, attribute, and chunk_index, or None."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, batch_id, context_id, attribute_name, scheme,
                   chunk_index, chunk_count, total_records,
                   ciphertext_blob, size_bytes, uploaded_at
            FROM encrypted_chunks
            WHERE batch_id = ? AND attribute_name = ? AND chunk_index = ?;
            """,
            (batch_id, attribute_name, int(chunk_index)),
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["ciphertext_blob"] = bytes(item["ciphertext_blob"])
    return item


def list_batches(db_path):
    """Return per-batch summary metadata across all stored encrypted chunks."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                batch_id,
                MAX(total_records) AS total_records,
                COUNT(*) AS total_chunks,
                SUM(size_bytes) AS total_size_bytes,
                GROUP_CONCAT(DISTINCT attribute_name) AS attributes_csv,
                MIN(uploaded_at) AS first_uploaded_at,
                MAX(uploaded_at) AS last_uploaded_at
            FROM encrypted_chunks
            GROUP BY batch_id
            ORDER BY last_uploaded_at DESC, batch_id ASC;
            """
        ).fetchall()
    summaries = []
    for row in rows:
        attr_csv = row["attributes_csv"] or ""
        summaries.append(
            {
                "batch_id": row["batch_id"],
                "attributes": sorted(attr_csv.split(",")) if attr_csv else [],
                "total_records": row["total_records"],
                "total_chunks": row["total_chunks"],
                "total_size_bytes": row["total_size_bytes"],
                "first_uploaded_at": row["first_uploaded_at"],
                "last_uploaded_at": row["last_uploaded_at"],
            }
        )
    return summaries
