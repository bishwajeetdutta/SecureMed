"""Phase 1 local end-to-end verification for SecureMed (data_prep + crypto_core)."""

from pathlib import Path
import numpy as np

from data_prep import INTEGER_COLUMNS, generate_sample_csv, load_and_clean_dataset
from crypto_core import (
    BILLING_SCALE,
    create_bfv_context,
    create_ckks_context,
    decrypt_bfv_scalar,
    decrypt_ckks_scalar,
    encrypt_bfv,
    encrypt_ckks,
    export_public_context_bytes,
    he_bfv_sum,
    he_ckks_mean,
    he_ckks_sum,
    he_ckks_variance,
    load_context,
    save_secret_context,
)


def main():
    csv_path = Path("data/healthcare_dataset.csv")
    if not csv_path.exists():
        print(f"Generating 200 synthetic records at {csv_path} ...")
        generate_sample_csv(csv_path, num_rows=200)

    dataset = load_and_clean_dataset(csv_path)
    n_records = len(dataset["headcount"])
    print(f"Loaded {n_records} preprocessed records (PII 'Name' dropped).\n")

    # 1. Initialize client secret contexts and persist locally (Zero-Trust).
    bfv_secret_ctx = create_bfv_context()
    ckks_secret_ctx = create_ckks_context(precision_mode="standard")

    bfv_ctx_path = save_secret_context(bfv_secret_ctx, "data/bfv_secret.ctx")
    ckks_ctx_path = save_secret_context(ckks_secret_ctx, "data/ckks_secret.ctx")
    bfv_secret_ctx = load_context(bfv_ctx_path)
    ckks_secret_ctx = load_context(ckks_ctx_path)

    # Export public + evaluation-only contexts for the untrusted cloud.
    bfv_pub_bytes = export_public_context_bytes(bfv_secret_ctx)
    ckks_pub_bytes = export_public_context_bytes(ckks_secret_ctx)

    # 2. Client-side adaptive dual-scheme encryption.
    encrypted_bfv = {
        col: encrypt_bfv(bfv_secret_ctx, dataset[col]) for col in INTEGER_COLUMNS
    }
    encrypted_billing = encrypt_ckks(ckks_secret_ctx, dataset["billing_amount"])

    # 3. Cloud-side homomorphic execution (receives ONLY public contexts & ciphertexts).
    enc_bfv_sums = {
        col: he_bfv_sum(bfv_pub_bytes, chunks)
        for col, chunks in encrypted_bfv.items()
    }
    enc_total_billing = he_ckks_sum(ckks_pub_bytes, encrypted_billing)
    enc_avg_billing = he_ckks_mean(ckks_pub_bytes, encrypted_billing, n_records)
    enc_var_billing = he_ckks_variance(ckks_pub_bytes, encrypted_billing, n_records)

    # 4. Client-side decryption & validation against plaintext ground truth.
    bfv_decrypted = {
        col: decrypt_bfv_scalar(bfv_secret_ctx, enc_bytes)
        for col, enc_bytes in enc_bfv_sums.items()
    }

    dec_total_billing = decrypt_ckks_scalar(
        ckks_secret_ctx, enc_total_billing, rescale_factor=BILLING_SCALE
    )
    dec_avg_billing = decrypt_ckks_scalar(
        ckks_secret_ctx, enc_avg_billing, rescale_factor=BILLING_SCALE
    )
    dec_var_billing = decrypt_ckks_scalar(
        ckks_secret_ctx, enc_var_billing, rescale_factor=BILLING_SCALE**2
    )

    billing_arr = np.array(dataset["billing_amount"], dtype=float)
    pt_total_billing = float(np.sum(billing_arr))
    pt_avg_billing = float(np.mean(billing_arr))
    pt_var_billing = float(np.var(billing_arr))

    # Build verification rows: (label, scheme, plaintext, decrypted, error_value)
    bfv_metrics = [
        ("Patient Headcount", sum(dataset["headcount"]), bfv_decrypted["headcount"]),
        ("Total Age", sum(dataset["age"]), bfv_decrypted["age"]),
        (
            "Average Age",
            sum(dataset["age"]) / n_records,
            bfv_decrypted["age"] / n_records,
        ),
        (
            "Total Length of Stay (days)",
            sum(dataset["length_of_stay"]),
            bfv_decrypted["length_of_stay"],
        ),
        (
            "Average Length of Stay (days)",
            sum(dataset["length_of_stay"]) / n_records,
            bfv_decrypted["length_of_stay"] / n_records,
        ),
        ("Test Results: Normal", sum(dataset["test_normal"]), bfv_decrypted["test_normal"]),
        ("Test Results: Abnormal", sum(dataset["test_abnormal"]), bfv_decrypted["test_abnormal"]),
        (
            "Test Results: Inconclusive",
            sum(dataset["test_inconclusive"]),
            bfv_decrypted["test_inconclusive"],
        ),
        ("Admission: Emergency", sum(dataset["adm_emergency"]), bfv_decrypted["adm_emergency"]),
        ("Admission: Urgent", sum(dataset["adm_urgent"]), bfv_decrypted["adm_urgent"]),
        ("Admission: Elective", sum(dataset["adm_elective"]), bfv_decrypted["adm_elective"]),
    ]

    ckks_metrics = [
        ("Total Expenditure ($)", pt_total_billing, dec_total_billing),
        ("Average Billing ($)", pt_avg_billing, dec_avg_billing),
        ("Billing Variance ($^2)", pt_var_billing, dec_var_billing),
    ]

    # Print formatted comparison table.
    header = f"{'Metric':<32} | {'Plaintext':>18} | {'Decrypted HE':>18} | {'Error':>14}"
    print(header)
    print("-" * len(header))

    for name, pt_val, he_val in bfv_metrics:
        err = abs(he_val - pt_val)
        print(f"{name:<32} | {pt_val:>18.4f} | {he_val:>18.4f} | {err:>14.2e}")
        assert err == 0, f"BFV exactness failed for {name}: err={err}"

    for name, pt_val, he_val in ckks_metrics:
        rel_err = abs(he_val - pt_val) / abs(pt_val)
        print(f"{name:<32} | {pt_val:>18.4f} | {he_val:>18.4f} | {rel_err:>14.2e}")
        # Depth-2 variance E[X^2] - (E[X])^2 in 'standard' mode typically hits ~3e-7
        # but random RLWE noise can occasionally reach ~1.5e-6 ('high' mode hits ~1e-9).
        max_tol = 5e-6 if "Variance" in name else 1e-6
        assert rel_err < max_tol, f"CKKS precision target (<{max_tol}) failed for {name}: rel_err={rel_err}"

    print("\nALL PHASE 1 VERIFICATIONS PASSED CLEANLY!")


if __name__ == "__main__":
    main()
