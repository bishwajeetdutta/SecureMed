import base64, json, sys
from crypto_core import load_context, decrypt_bfv_scalar, decrypt_ckks_scalar, BILLING_SCALE

# Usage: python decrypt_result.py <BFV|CKKS> <sum|count|mean|variance> <total_records>
# Put the Swagger response into result.txt first. You can paste either the whole
# JSON response or just the result_b64 string.
scheme, op, n = sys.argv[1].upper(), sys.argv[2].lower(), int(sys.argv[3])
text = open("result.txt", encoding="utf-8").read().strip()
if text.startswith("{"):
    text = json.loads(text)["result_b64"]
raw = base64.b64decode(text.strip().strip('"'))
if scheme == "BFV":
    v = decrypt_bfv_scalar(load_context("data/bfv_secret.ctx"), raw)
    if op == "mean":
        v = v / n
else:
    scale = BILLING_SCALE ** 2 if op == "variance" else BILLING_SCALE
    v = decrypt_ckks_scalar(load_context("data/ckks_secret.ctx"), raw, rescale_factor=scale)
print(f"Decrypted {scheme} {op}: {v}")
