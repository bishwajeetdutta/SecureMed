"""FastAPI cloud backend for SecureMed (storage + homomorphic query execution)."""

import base64
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict
import tenseal as ts

from crypto_core import (
    he_bfv_sum,
    he_ckks_mean,
    he_ckks_sum,
    he_ckks_variance,
)
from database import (
    DEFAULT_DB_PATH,
    get_chunk,
    get_chunks,
    get_context,
    init_db,
    list_batches,
    list_contexts,
    save_chunk,
    save_context,
)


VALID_SCHEMES = {"BFV", "CKKS"}
BFV_OPERATIONS = {"sum", "count", "mean"}
CKKS_OPERATIONS = {"sum", "mean", "variance"}
API_TAGS = ["Homomorphic Analytics"]


class QueryRequest(BaseModel):
    """Request payload for running a homomorphic analytics query."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "batch_id": "demo_batch_200",
                "attribute_name": "billing_amount",
                "operation": "variance",
            }
        }
    )

    batch_id: str
    attribute_name: str
    operation: str


def get_db_path():
    """Read the SQLite database path from environment or use default."""
    return os.environ.get("SECUREMED_DB_PATH", DEFAULT_DB_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite tables when the cloud server starts."""
    init_db(get_db_path())
    yield


app = FastAPI(
    title="SecureMed Cloud Analytics Engine",
    description="Zero-Trust Homomorphic Encryption Cloud Storage & Analytics API",
    lifespan=lifespan,
    swagger_ui_parameters={"defaultModelsExpandDepth": -1},
)


@app.get("/", include_in_schema=False)
def root_redirect():
    """Redirect root URL directly to Swagger UI docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", include_in_schema=False)
def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "SecureMed Cloud"}


@app.post("/register_context", tags=API_TAGS)
async def register_context(
    context_id: Annotated[str, Form()],
    scheme: Annotated[str, Form()],
    precision_mode: Annotated[str, Form()],
    context_file: Annotated[UploadFile, File()],
):
    """Register a public+evaluation TenSEAL context after verifying zero secret keys."""
    scheme_upper = scheme.strip().upper()
    if scheme_upper not in VALID_SCHEMES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid scheme '{scheme}'. Must be 'BFV' or 'CKKS'.",
        )

    raw_bytes = await context_file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded context file is empty.")

    # Zero-Trust check: deserialize and reject if invalid or if secret key is attached.
    try:
        ctx = ts.context_from(raw_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid TenSEAL context payload: {exc}",
        ) from exc

    if ctx.is_private():
        raise HTTPException(
            status_code=400,
            detail="Zero-Trust violation: uploaded context contains a private/secret key.",
        )

    meta = save_context(
        db_path=get_db_path(),
        context_id=context_id.strip(),
        scheme=scheme_upper,
        precision_mode=precision_mode.strip().lower(),
        context_blob=raw_bytes,
    )
    return meta


@app.post("/upload", tags=API_TAGS)
async def upload_ciphertext_chunk(
    batch_id: Annotated[str, Form()],
    context_id: Annotated[str, Form()],
    attribute_name: Annotated[str, Form()],
    scheme: Annotated[str, Form()],
    chunk_index: Annotated[int, Form()],
    chunk_count: Annotated[int, Form()],
    total_records: Annotated[int, Form()],
    ciphertext_file: Annotated[UploadFile, File()],
):
    """Persist a serialized TenSEAL ciphertext chunk as a raw binary BLOB."""
    scheme_upper = scheme.strip().upper()
    if scheme_upper not in VALID_SCHEMES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid scheme '{scheme}'. Must be 'BFV' or 'CKKS'.",
        )

    db_path = get_db_path()
    stored_ctx = get_context(db_path, context_id.strip())
    if stored_ctx is None:
        raise HTTPException(
            status_code=404,
            detail=f"Context '{context_id}' is not registered.",
        )

    if stored_ctx["scheme"] != scheme_upper:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Scheme mismatch: context '{context_id}' uses "
                f"{stored_ctx['scheme']}, but chunk specified {scheme_upper}."
            ),
        )

    raw_bytes = await ciphertext_file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded ciphertext file is empty.")

    saved = save_chunk(
        db_path=db_path,
        batch_id=batch_id.strip(),
        context_id=context_id.strip(),
        attribute_name=attribute_name.strip(),
        scheme=scheme_upper,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
        total_records=total_records,
        ciphertext_blob=raw_bytes,
    )
    return {
        "batch_id": saved["batch_id"],
        "attribute_name": saved["attribute_name"],
        "chunk_index": saved["chunk_index"],
        "size_bytes": saved["size_bytes"],
    }


@app.get("/contexts", tags=API_TAGS)
def get_registered_contexts():
    """Return metadata for all registered public contexts (never raw BLOBs)."""
    return {"contexts": list_contexts(get_db_path())}


@app.get("/batches", tags=API_TAGS)
def get_uploaded_batches():
    """Return summary metadata for all uploaded encrypted batches."""
    return {"batches": list_batches(get_db_path())}


@app.get("/batches/{batch_id}/{attribute_name}/chunks/{chunk_index}", include_in_schema=False)
def download_ciphertext_chunk(batch_id: str, attribute_name: str, chunk_index: int):
    """Download raw stored ciphertext bytes for a specific chunk."""
    chunk = get_chunk(get_db_path(), batch_id, attribute_name, chunk_index)
    if chunk is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Chunk not found for batch='{batch_id}', "
                f"attribute='{attribute_name}', chunk_index={chunk_index}."
            ),
        )
    return Response(
        content=chunk["ciphertext_blob"],
        media_type="application/octet-stream",
    )


@app.post("/query", tags=API_TAGS)
def execute_homomorphic_query(req: QueryRequest):
    """Execute a homomorphic aggregation routine directly on stored ciphertext chunks."""
    batch_id = req.batch_id.strip()
    attribute_name = req.attribute_name.strip()
    operation = req.operation.strip().lower()

    db_path = get_db_path()
    chunks = get_chunks(db_path, batch_id, attribute_name)
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail=f"No encrypted chunks found for batch='{batch_id}', attribute='{attribute_name}'.",
        )

    context_id = chunks[0]["context_id"]
    scheme = chunks[0]["scheme"]
    total_records = chunks[0]["total_records"]
    chunk_blobs = [c["ciphertext_blob"] for c in chunks]

    ctx_row = get_context(db_path, context_id)
    if ctx_row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Public context '{context_id}' not found.",
        )
    context_blob = ctx_row["context_blob"]

    # Validate scheme/operation compatibility before starting execution timer.
    if scheme == "BFV":
        if operation not in BFV_OPERATIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported operation '{operation}' for BFV. "
                    "BFV handles exact integer aggregation ('sum', 'count', 'mean'); "
                    "variance requires CKKS."
                ),
            )
        requires_client_division = operation == "mean"
        start = time.perf_counter()
        result_bytes = he_bfv_sum(context_blob, chunk_blobs)
        exec_time_ms = round((time.perf_counter() - start) * 1000.0, 2)
    elif scheme == "CKKS":
        if operation not in CKKS_OPERATIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported operation '{operation}' for CKKS. "
                    "Supported operations: 'sum', 'mean', 'variance'."
                ),
            )
        requires_client_division = False
        start = time.perf_counter()
        if operation == "sum":
            result_bytes = he_ckks_sum(context_blob, chunk_blobs)
        elif operation == "mean":
            result_bytes = he_ckks_mean(context_blob, chunk_blobs, total_records)
        else:
            result_bytes = he_ckks_variance(context_blob, chunk_blobs, total_records)
        exec_time_ms = round((time.perf_counter() - start) * 1000.0, 2)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported scheme '{scheme}'.")

    return {
        "batch_id": batch_id,
        "attribute_name": attribute_name,
        "scheme": scheme,
        "operation": operation,
        "total_records": total_records,
        "chunks_processed": len(chunk_blobs),
        "requires_client_division": requires_client_division,
        "exec_time_ms": exec_time_ms,
        "result_size_bytes": len(result_bytes),
        "result_b64": base64.b64encode(result_bytes).decode("ascii"),
    }
