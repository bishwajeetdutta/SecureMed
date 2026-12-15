"""Phase 2 live HTTP end-to-end verification for SecureMed (database + server)."""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
import tenseal as ts

from crypto_core import (
    BILLING_SCALE,
    create_bfv_context,
    create_ckks_context,
    encrypt_bfv,
    encrypt_ckks,
    export_public_context_bytes,
)
from data_prep import generate_sample_csv, load_and_clean_dataset


BASE_URL = "http://127.0.0.1:8001"
TEST_DB_PATH = Path("data/test_phase2.db")


def wait_for_server(url, timeout=15.0):
    """Poll /health until the uvicorn server is ready or timeout expires."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = requests.get(f"{url}/health", timeout=1.0)
            if resp.status_code == 200:
                return resp
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Server at {url} did not become ready within {timeout}s.")


def main():
    for _ in range(20):
        try:
            if TEST_DB_PATH.exists():
                TEST_DB_PATH.unlink()
            break
        except PermissionError:
            time.sleep(0.5)

    env = os.environ.copy()
    env["SECUREMED_DB_PATH"] = str(TEST_DB_PATH)

    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "server:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8001",
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        # 1. Health check
        health_resp = wait_for_server(BASE_URL)
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok", "service": "SecureMed Cloud"}
        print("[PASS] 1. GET /health -> 200 OK")

        # Prepare local secret contexts
        bfv_secret_ctx = create_bfv_context()
        ckks_secret_ctx = create_ckks_context(precision_mode="standard")

        # 2. Zero-Trust Server Guard: secret context must be rejected (HTTP 400)
        secret_bfv_bytes = bfv_secret_ctx.serialize(
            save_secret_key=True,
            save_public_key=True,
            save_galois_keys=True,
            save_relin_keys=True,
        )
        guard_resp = requests.post(
            f"{BASE_URL}/register_context",
            data={
                "context_id": "leaked_secret_ctx",
                "scheme": "BFV",
                "precision_mode": "exact",
            },
            files={"context_file": ("secret.ctx", secret_bfv_bytes, "application/octet-stream")},
            timeout=10,
        )
        assert guard_resp.status_code == 400, f"Expected 400, got {guard_resp.status_code}"

        contexts_after_reject = requests.get(f"{BASE_URL}/contexts", timeout=5).json()["contexts"]
        assert all(c["context_id"] != "leaked_secret_ctx" for c in contexts_after_reject)
        print("[PASS] 2. Zero-Trust guard rejected secret context (HTTP 400, not stored)")

        # 3. Register valid public BFV and CKKS contexts
        bfv_pub_bytes = export_public_context_bytes(bfv_secret_ctx)
        ckks_pub_bytes = export_public_context_bytes(ckks_secret_ctx)

        bfv_ctx_id = "hosp_a_bfv_exact"
        ckks_ctx_id = "hosp_a_ckks_standard"

        for ctx_id, scheme, mode, pub_bytes in [
            (bfv_ctx_id, "BFV", "exact", bfv_pub_bytes),
            (ckks_ctx_id, "CKKS", "standard", ckks_pub_bytes),
        ]:
            resp = requests.post(
                f"{BASE_URL}/register_context",
                data={
                    "context_id": ctx_id,
                    "scheme": scheme,
                    "precision_mode": mode,
                },
                files={"context_file": (f"{ctx_id}.ctx", pub_bytes, "application/octet-stream")},
                timeout=10,
            )
            assert resp.status_code == 200, f"Register failed for {ctx_id}: {resp.text}"
            body = resp.json()
            assert body["context_id"] == ctx_id
            assert body["scheme"] == scheme
            assert body["size_bytes"] == len(pub_bytes)

        registered = requests.get(f"{BASE_URL}/contexts", timeout=5).json()["contexts"]
        registered_ids = {c["context_id"] for c in registered}
        assert bfv_ctx_id in registered_ids and ckks_ctx_id in registered_ids
        assert all("context_blob" not in c for c in registered)
        print("[PASS] 3. Registered public BFV & CKKS contexts and verified GET /contexts")

        # 4. Load 200 rows, encrypt age (BFV) and billing_amount (CKKS), upload chunks
        csv_path = Path("data/healthcare_dataset.csv")
        if not csv_path.exists():
            generate_sample_csv(csv_path, num_rows=200)
        dataset = load_and_clean_dataset(csv_path)
        n_records = len(dataset["headcount"])

        age_chunks = encrypt_bfv(bfv_secret_ctx, dataset["age"])
        billing_chunks = encrypt_ckks(ckks_secret_ctx, dataset["billing_amount"])

        batch_id = "batch_phase2_001"

        # Verify missing context -> 404 and scheme mismatch -> 400
        missing_ctx_resp = requests.post(
            f"{BASE_URL}/upload",
            data={
                "batch_id": batch_id,
                "context_id": "nonexistent_ctx",
                "attribute_name": "age",
                "scheme": "BFV",
                "chunk_index": 0,
                "chunk_count": n_records,
                "total_records": n_records,
            },
            files={"ciphertext_file": ("age_0.bin", age_chunks[0], "application/octet-stream")},
            timeout=10,
        )
        assert missing_ctx_resp.status_code == 404

        mismatch_resp = requests.post(
            f"{BASE_URL}/upload",
            data={
                "batch_id": batch_id,
                "context_id": bfv_ctx_id,
                "attribute_name": "age",
                "scheme": "CKKS",
                "chunk_index": 0,
                "chunk_count": n_records,
                "total_records": n_records,
            },
            files={"ciphertext_file": ("age_0.bin", age_chunks[0], "application/octet-stream")},
            timeout=10,
        )
        assert mismatch_resp.status_code == 400

        # Upload actual BFV age and CKKS billing_amount chunks
        for idx, chunk_bytes in enumerate(age_chunks):
            up_resp = requests.post(
                f"{BASE_URL}/upload",
                data={
                    "batch_id": batch_id,
                    "context_id": bfv_ctx_id,
                    "attribute_name": "age",
                    "scheme": "BFV",
                    "chunk_index": idx,
                    "chunk_count": len(dataset["age"]),
                    "total_records": n_records,
                },
                files={"ciphertext_file": (f"age_{idx}.bin", chunk_bytes, "application/octet-stream")},
                timeout=10,
            )
            assert up_resp.status_code == 200, f"Age upload failed: {up_resp.text}"

        for idx, chunk_bytes in enumerate(billing_chunks):
            up_resp = requests.post(
                f"{BASE_URL}/upload",
                data={
                    "batch_id": batch_id,
                    "context_id": ckks_ctx_id,
                    "attribute_name": "billing_amount",
                    "scheme": "CKKS",
                    "chunk_index": idx,
                    "chunk_count": len(dataset["billing_amount"]),
                    "total_records": n_records,
                },
                files={
                    "ciphertext_file": (
                        f"billing_{idx}.bin",
                        chunk_bytes,
                        "application/octet-stream",
                    )
                },
                timeout=10,
            )
            assert up_resp.status_code == 200, f"Billing upload failed: {up_resp.text}"

        print(f"[PASS] 4. Encrypted & uploaded {n_records} records (BFV age + CKKS billing_amount)")

        # 5. Verify GET /batches summary
        batches_resp = requests.get(f"{BASE_URL}/batches", timeout=5)
        assert batches_resp.status_code == 200
        batches = batches_resp.json()["batches"]
        assert len(batches) == 1
        summary = batches[0]
        assert summary["batch_id"] == batch_id
        assert summary["total_records"] == n_records
        assert summary["attributes"] == ["age", "billing_amount"]
        assert summary["total_chunks"] == len(age_chunks) + len(billing_chunks)
        assert summary["total_size_bytes"] > 0
        print(
            f"[PASS] 5. GET /batches verified: {summary['total_chunks']} chunks, "
            f"{summary['total_size_bytes']} bytes"
        )

        # 6. Download stored raw BLOBs, verify integrity, and decrypt round-trip on client
        dl_age_resp = requests.get(
            f"{BASE_URL}/batches/{batch_id}/age/chunks/0", timeout=10
        )
        assert dl_age_resp.status_code == 200
        assert dl_age_resp.content == age_chunks[0]
        decrypted_ages = ts.bfv_vector_from(bfv_secret_ctx, dl_age_resp.content).decrypt()
        assert decrypted_ages == dataset["age"], "BFV decrypted age mismatch!"

        dl_billing_resp = requests.get(
            f"{BASE_URL}/batches/{batch_id}/billing_amount/chunks/0", timeout=10
        )
        assert dl_billing_resp.status_code == 200
        assert dl_billing_resp.content == billing_chunks[0]
        decrypted_billing = [
            float(v) * BILLING_SCALE
            for v in ts.ckks_vector_from(ckks_secret_ctx, dl_billing_resp.content).decrypt()
        ]
        max_rel_err = float(
            np.max(
                np.abs(np.array(decrypted_billing) - np.array(dataset["billing_amount"]))
                / np.array(dataset["billing_amount"])
            )
        )
        assert max_rel_err < 1e-6, f"CKKS round-trip error too large: {max_rel_err}"

        # Confirm 404 for nonexistent chunk
        missing_chunk_resp = requests.get(
            f"{BASE_URL}/batches/{batch_id}/age/chunks/99", timeout=5
        )
        assert missing_chunk_resp.status_code == 404

        print(
            f"[PASS] 6. Downloaded BLOBs matched byte-for-byte & decrypted cleanly "
            f"(BFV err=0, CKKS max rel_err={max_rel_err:.2e})"
        )
        print("\nALL PHASE 2 VERIFICATIONS PASSED CLEANLY!")

    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait()

        # On Windows the SQLite file can stay locked for a moment after the
        # server stops, so retry briefly instead of crashing after a passing run.
        for _ in range(20):
            try:
                if TEST_DB_PATH.exists():
                    TEST_DB_PATH.unlink()
                break
            except PermissionError:
                time.sleep(0.5)


if __name__ == "__main__":
    main()
