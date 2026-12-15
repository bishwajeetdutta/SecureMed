"""Phase 3 live HTTP verification for SecureMed (/query analytics + multi-chunk)."""

import base64
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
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
)
from data_prep import INTEGER_COLUMNS, generate_sample_csv, load_and_clean_dataset


BASE_URL = "http://127.0.0.1:8002"
TEST_DB_PATH = Path("data/test_phase3.db")
TEST_5K_CSV_PATH = Path("data/test_phase3_5k.csv")
TEST_DIRTY_CSV_PATH = Path("data/test_phase3_dirty.csv")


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


def register_public_context(context_id, scheme, precision_mode, pub_bytes):
    """Register a public+evaluation context on the cloud server."""
    resp = requests.post(
        f"{BASE_URL}/register_context",
        data={
            "context_id": context_id,
            "scheme": scheme,
            "precision_mode": precision_mode,
        },
        files={"context_file": (f"{context_id}.ctx", pub_bytes, "application/octet-stream")},
        timeout=15,
    )
    assert resp.status_code == 200, f"Context registration failed: {resp.text}"


def upload_attribute_chunks(batch_id, context_id, attribute_name, scheme, chunks, chunk_size, total_records):
    """Upload all encrypted ciphertext chunks for one attribute."""
    for idx, chunk_bytes in enumerate(chunks):
        remaining = total_records - (idx * chunk_size)
        chunk_count = min(chunk_size, remaining)
        resp = requests.post(
            f"{BASE_URL}/upload",
            data={
                "batch_id": batch_id,
                "context_id": context_id,
                "attribute_name": attribute_name,
                "scheme": scheme,
                "chunk_index": idx,
                "chunk_count": chunk_count,
                "total_records": total_records,
            },
            files={"ciphertext_file": (f"{attribute_name}_{idx}.bin", chunk_bytes, "application/octet-stream")},
            timeout=15,
        )
        assert resp.status_code == 200, f"Upload failed for {attribute_name}[{idx}]: {resp.text}"


def run_query(batch_id, attribute_name, operation):
    """Call POST /query and return the parsed JSON response."""
    resp = requests.post(
        f"{BASE_URL}/query",
        json={
            "batch_id": batch_id,
            "attribute_name": attribute_name,
            "operation": operation,
        },
        timeout=30,
    )
    return resp


def main():
    for p in (TEST_DB_PATH, TEST_5K_CSV_PATH, TEST_DIRTY_CSV_PATH):
        if p.exists():
            p.unlink()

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
            "8002",
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        wait_for_server(BASE_URL)
        print("[PASS] 0. Server ready at", BASE_URL)

        # Verify data_prep dropna cleanup handles missing values gracefully
        TEST_DIRTY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        TEST_DIRTY_CSV_PATH.write_text(
            "Name,Age,Date of Admission,Discharge Date,Medical Condition,Billing Amount,Admission Type,Test Results\n"
            "Alice,30,2023-01-01,2023-01-05,Asthma,15000.50,Emergency,Normal\n"
            "Bob,,2023-01-02,2023-01-06,Cancer,22000.00,Urgent,Abnormal\n"
            "Carol,45,2023-02-01,2023-02-04,Diabetes,,Elective,Inconclusive\n",
            encoding="utf-8",
        )
        dirty_cleaned = load_and_clean_dataset(TEST_DIRTY_CSV_PATH)
        assert dirty_cleaned["age"] == [30]
        assert dirty_cleaned["length_of_stay"] == [4]
        print("[PASS] 1. data_prep.py dropna handles rows with missing required fields")

        # Initialize client secret keys and register public contexts on cloud
        bfv_secret = create_bfv_context()
        ckks_secret = create_ckks_context(precision_mode="standard")

        bfv_ctx_id = "hosp_phase3_bfv"
        ckks_ctx_id = "hosp_phase3_ckks"
        register_public_context(
            bfv_ctx_id, "BFV", "exact", export_public_context_bytes(bfv_secret)
        )
        register_public_context(
            ckks_ctx_id, "CKKS", "standard", export_public_context_bytes(ckks_secret)
        )

        # ------------------------------------------------------------------
        # Part A: All 14 Analytics Routines on 200 Synthetic Records
        # ------------------------------------------------------------------
        csv_200 = Path("data/healthcare_dataset.csv")
        if not csv_200.exists():
            generate_sample_csv(csv_200, num_rows=200)
        data_200 = load_and_clean_dataset(csv_200)
        n_200 = len(data_200["headcount"])
        batch_200 = "batch_phase3_200"

        bfv_chunk_size = get_chunk_size(bfv_secret, "bfv")
        ckks_chunk_size = get_chunk_size(ckks_secret, "ckks")

        for col in INTEGER_COLUMNS:
            chunks = encrypt_bfv(bfv_secret, data_200[col])
            upload_attribute_chunks(
                batch_200, bfv_ctx_id, col, "BFV", chunks, bfv_chunk_size, n_200
            )

        billing_chunks_200 = encrypt_ckks(ckks_secret, data_200["billing_amount"])
        upload_attribute_chunks(
            batch_200,
            ckks_ctx_id,
            "billing_amount",
            "CKKS",
            billing_chunks_200,
            ckks_chunk_size,
            n_200,
        )

        # Define all 14 routines: (label, attr, op, expected_plaintext, expected_client_div)
        billing_arr = np.array(data_200["billing_amount"], dtype=float)
        routines = [
            ("1. Patient Headcount", "headcount", "count", sum(data_200["headcount"]), False),
            ("2. Total Age", "age", "sum", sum(data_200["age"]), False),
            ("3. Average Age", "age", "mean", sum(data_200["age"]) / n_200, True),
            ("4. Total Length of Stay", "length_of_stay", "sum", sum(data_200["length_of_stay"]), False),
            ("5. Average Length of Stay", "length_of_stay", "mean", sum(data_200["length_of_stay"]) / n_200, True),
            ("6. Test Results: Normal", "test_normal", "count", sum(data_200["test_normal"]), False),
            ("7. Test Results: Abnormal", "test_abnormal", "count", sum(data_200["test_abnormal"]), False),
            ("8. Test Results: Inconclusive", "test_inconclusive", "count", sum(data_200["test_inconclusive"]), False),
            ("9. Admission: Emergency", "adm_emergency", "count", sum(data_200["adm_emergency"]), False),
            ("10. Admission: Urgent", "adm_urgent", "count", sum(data_200["adm_urgent"]), False),
            ("11. Admission: Elective", "adm_elective", "count", sum(data_200["adm_elective"]), False),
            ("12. Total Expenditure ($)", "billing_amount", "sum", float(np.sum(billing_arr)), False),
            ("13. Average Billing ($)", "billing_amount", "mean", float(np.mean(billing_arr)), False),
            ("14. Billing Variance ($^2)", "billing_amount", "variance", float(np.var(billing_arr)), False),
        ]

        print("\n--- 14 Homomorphic Analytics Routines (200 records) ---")
        header = (
            f"{'Metric':<30} | {'Scheme':<6} | {'Op':<8} | "
            f"{'Plaintext':>16} | {'Decrypted HE':>16} | {'Error':>10} | {'Cloud ms':>8}"
        )
        print(header)
        print("-" * len(header))

        for label, attr, op, pt_val, exp_div in routines:
            resp = run_query(batch_200, attr, op)
            assert resp.status_code == 200, f"Query failed ({label}): {resp.text}"
            body = resp.json()

            assert body["batch_id"] == batch_200
            assert body["attribute_name"] == attr
            assert body["operation"] == op
            assert body["total_records"] == n_200
            assert body["chunks_processed"] == 1
            assert body["requires_client_division"] is exp_div
            assert body["exec_time_ms"] >= 0
            raw_result = base64.b64decode(body["result_b64"])
            assert len(raw_result) == body["result_size_bytes"]

            if body["scheme"] == "BFV":
                dec_val = decrypt_bfv_scalar(bfv_secret, raw_result)
                if body["requires_client_division"]:
                    dec_val = dec_val / body["total_records"]
                err = abs(dec_val - pt_val)
                print(
                    f"{label:<30} | {'BFV':<6} | {op:<8} | "
                    f"{pt_val:>16.4f} | {dec_val:>16.4f} | {err:>10.2e} | {body['exec_time_ms']:>8.2f}"
                )
                assert err == 0, f"BFV exactness failed for {label}: err={err}"
            else:
                rescale = BILLING_SCALE**2 if op == "variance" else BILLING_SCALE
                dec_val = decrypt_ckks_scalar(ckks_secret, raw_result, rescale_factor=rescale)
                rel_err = abs(dec_val - pt_val) / abs(pt_val)
                print(
                    f"{label:<30} | {'CKKS':<6} | {op:<8} | "
                    f"{pt_val:>16.4f} | {dec_val:>16.4f} | {rel_err:>10.2e} | {body['exec_time_ms']:>8.2f}"
                )
                max_tol = 5e-6 if op == "variance" else 1e-6
                assert rel_err < max_tol, f"CKKS precision failed for {label}: rel_err={rel_err}"

        print("[PASS] 2. All 14 analytics routines verified over live HTTP!")

        # ------------------------------------------------------------------
        # Part B: Multi-Chunk Cloud Aggregation (5,000 Records > 4,096 slots)
        # ------------------------------------------------------------------
        generate_sample_csv(TEST_5K_CSV_PATH, num_rows=5000, seed=99)
        data_5k = load_and_clean_dataset(TEST_5K_CSV_PATH)
        n_5k = len(data_5k["headcount"])
        assert n_5k == 5000
        batch_5k = "batch_phase3_5000"

        age_chunks_5k = encrypt_bfv(bfv_secret, data_5k["age"])
        billing_chunks_5k = encrypt_ckks(ckks_secret, data_5k["billing_amount"])
        assert len(age_chunks_5k) == 2 and len(billing_chunks_5k) == 2

        upload_attribute_chunks(
            batch_5k, bfv_ctx_id, "age", "BFV", age_chunks_5k, bfv_chunk_size, n_5k
        )
        upload_attribute_chunks(
            batch_5k,
            ckks_ctx_id,
            "billing_amount",
            "CKKS",
            billing_chunks_5k,
            ckks_chunk_size,
            n_5k,
        )

        # Multi-chunk BFV mean
        resp_5k_age = run_query(batch_5k, "age", "mean").json()
        assert resp_5k_age["chunks_processed"] == 2
        assert resp_5k_age["requires_client_division"] is True
        dec_5k_avg_age = (
            decrypt_bfv_scalar(bfv_secret, base64.b64decode(resp_5k_age["result_b64"]))
            / resp_5k_age["total_records"]
        )
        pt_5k_avg_age = sum(data_5k["age"]) / n_5k
        assert dec_5k_avg_age == pt_5k_avg_age

        # Multi-chunk CKKS sum, mean, variance
        billing_5k_arr = np.array(data_5k["billing_amount"], dtype=float)
        for op, pt_val, rescale in [
            ("sum", float(np.sum(billing_5k_arr)), BILLING_SCALE),
            ("mean", float(np.mean(billing_5k_arr)), BILLING_SCALE),
            ("variance", float(np.var(billing_5k_arr)), BILLING_SCALE**2),
        ]:
            resp_5k = run_query(batch_5k, "billing_amount", op)
            assert resp_5k.status_code == 200
            body_5k = resp_5k.json()
            assert body_5k["chunks_processed"] == 2
            assert body_5k["total_records"] == 5000
            assert body_5k["requires_client_division"] is False
            dec_5k = decrypt_ckks_scalar(
                ckks_secret, base64.b64decode(body_5k["result_b64"]), rescale_factor=rescale
            )
            rel_err_5k = abs(dec_5k - pt_val) / abs(pt_val)
            max_tol_5k = 5e-6 if op == "variance" else 1e-6
            assert rel_err_5k < max_tol_5k, f"5k CKKS {op} rel_err={rel_err_5k}"

        print("[PASS] 3. Multi-chunk (5,000 records, 2 chunks) cloud aggregation verified!")

        # ------------------------------------------------------------------
        # Part C: HTTP Error Handling Checks
        # ------------------------------------------------------------------
        assert run_query("missing_batch", "age", "sum").status_code == 404
        assert run_query(batch_200, "age", "variance").status_code == 400
        assert run_query(batch_200, "billing_amount", "count").status_code == 400
        assert run_query(batch_200, "age", "median").status_code == 400
        print("[PASS] 4. Error handling verified (404 missing batch, 400 invalid ops)")

        print("\nALL PHASE 3 VERIFICATIONS PASSED CLEANLY!")

    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait()

        # On Windows the SQLite file can stay locked for a moment after the
        # server stops, so retry briefly instead of crashing after a passing run.
        for p in (TEST_DB_PATH, TEST_5K_CSV_PATH, TEST_DIRTY_CSV_PATH):
            for _ in range(20):
                try:
                    if p.exists():
                        p.unlink()
                    break
                except PermissionError:
                    time.sleep(0.5)


if __name__ == "__main__":
    main()
