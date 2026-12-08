"""Seed data/securemed.db via the FastAPI server for Swagger UI & DB Browser demos."""

import base64
import subprocess
import sys
import time
from pathlib import Path

import requests

from crypto_core import (
    BILLING_SCALE,
    create_bfv_context,
    create_ckks_context,
    decrypt_bfv_scalar,
    decrypt_ckks_scalar,
    encrypt_bfv,
    encrypt_ckks,
    export_public_context_bytes,
    get_chunk_size,
    load_context,
    save_secret_context,
)
from data_prep import INTEGER_COLUMNS, generate_sample_csv, load_and_clean_dataset


BASE_URL = "http://127.0.0.1:8000"
BATCH_ID = "demo_batch_200"


def _is_server_up(url):
    try:
        return requests.get(f"{url}/health", timeout=1.0).status_code == 200
    except requests.RequestException:
        return False


def _ensure_server():
    """Return a temporary uvicorn subprocess if port 8000 is not already running."""
    if _is_server_up(BASE_URL):
        print(f"Using running SecureMed server at {BASE_URL}")
        return None

    print(f"No server on {BASE_URL}; starting temporary uvicorn to seed data/securemed.db ...")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "server:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--log-level",
            "warning",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if _is_server_up(BASE_URL):
            return proc
        time.sleep(0.25)

    proc.terminate()
    raise RuntimeError("Temporary uvicorn server failed to start on port 8000.")


def _load_or_create_context(path, create_fn):
    ctx_path = Path(path)
    if ctx_path.exists():
        return load_context(ctx_path)
    ctx = create_fn()
    save_secret_context(ctx, ctx_path)
    return ctx


def main():
    temp_proc = _ensure_server()
    try:
        csv_path = Path("data/healthcare_dataset.csv")
        if not csv_path.exists():
            generate_sample_csv(csv_path, num_rows=200)
        dataset = load_and_clean_dataset(csv_path)
        n_records = len(dataset["headcount"])

        bfv_secret = _load_or_create_context("data/bfv_secret.ctx", create_bfv_context)
        ckks_secret = _load_or_create_context(
            "data/ckks_secret.ctx", lambda: create_ckks_context("standard")
        )

        bfv_ctx_id = "demo_bfv_ctx"
        ckks_ctx_id = "demo_ckks_ctx"

        for ctx_id, scheme, mode, ctx in [
            (bfv_ctx_id, "BFV", "exact", bfv_secret),
            (ckks_ctx_id, "CKKS", "standard", ckks_secret),
        ]:
            resp = requests.post(
                f"{BASE_URL}/register_context",
                data={"context_id": ctx_id, "scheme": scheme, "precision_mode": mode},
                files={
                    "context_file": (
                        f"{ctx_id}.ctx",
                        export_public_context_bytes(ctx),
                        "application/octet-stream",
                    )
                },
                timeout=15,
            )
            resp.raise_for_status()

        bfv_chunk_size = get_chunk_size(bfv_secret, "bfv")
        for col in INTEGER_COLUMNS:
            chunks = encrypt_bfv(bfv_secret, dataset[col])
            for idx, blob in enumerate(chunks):
                chunk_count = min(bfv_chunk_size, n_records - idx * bfv_chunk_size)
                resp = requests.post(
                    f"{BASE_URL}/upload",
                    data={
                        "batch_id": BATCH_ID,
                        "context_id": bfv_ctx_id,
                        "attribute_name": col,
                        "scheme": "BFV",
                        "chunk_index": idx,
                        "chunk_count": chunk_count,
                        "total_records": n_records,
                    },
                    files={"ciphertext_file": (f"{col}_{idx}.bin", blob, "application/octet-stream")},
                    timeout=15,
                )
                resp.raise_for_status()

        ckks_chunk_size = get_chunk_size(ckks_secret, "ckks")
        billing_chunks = encrypt_ckks(ckks_secret, dataset["billing_amount"])
        for idx, blob in enumerate(billing_chunks):
            chunk_count = min(ckks_chunk_size, n_records - idx * ckks_chunk_size)
            resp = requests.post(
                f"{BASE_URL}/upload",
                data={
                    "batch_id": BATCH_ID,
                    "context_id": ckks_ctx_id,
                    "attribute_name": "billing_amount",
                    "scheme": "CKKS",
                    "chunk_index": idx,
                    "chunk_count": chunk_count,
                    "total_records": n_records,
                },
                files={"ciphertext_file": (f"billing_{idx}.bin", blob, "application/octet-stream")},
                timeout=15,
            )
            resp.raise_for_status()

        # Quick sanity query check
        var_resp = requests.post(
            f"{BASE_URL}/query",
            json={"batch_id": BATCH_ID, "attribute_name": "billing_amount", "operation": "variance"},
            timeout=20,
        )
        var_resp.raise_for_status()
        dec_var = decrypt_ckks_scalar(
            ckks_secret, base64.b64decode(var_resp.json()["result_b64"]), BILLING_SCALE**2
        )

        age_resp = requests.post(
            f"{BASE_URL}/query",
            json={"batch_id": BATCH_ID, "attribute_name": "age", "operation": "mean"},
            timeout=20,
        )
        age_resp.raise_for_status()
        age_body = age_resp.json()
        dec_avg_age = (
            decrypt_bfv_scalar(bfv_secret, base64.b64decode(age_body["result_b64"]))
            / age_body["total_records"]
        )

        print(f"Seeded '{BATCH_ID}' ({n_records} records, 10 attributes) into data/securemed.db.")
        print(f"Verified /query -> Average Age={dec_avg_age:.4f}, Billing Variance={dec_var:.2f}")

    finally:
        if temp_proc is not None:
            temp_proc.terminate()
            try:
                temp_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                temp_proc.kill()
                temp_proc.wait()


if __name__ == "__main__":
    main()
