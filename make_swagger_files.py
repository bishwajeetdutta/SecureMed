from pathlib import Path
from crypto_core import load_context, export_public_context_bytes, encrypt_bfv

out = Path("swagger_files"); out.mkdir(exist_ok=True)
bfv = load_context("data/bfv_secret.ctx")
ckks = load_context("data/ckks_secret.ctx")
(out / "bfv_public.ctx").write_bytes(export_public_context_bytes(bfv))
(out / "ckks_public.ctx").write_bytes(export_public_context_bytes(ckks))
(out / "age_chunk.bin").write_bytes(encrypt_bfv(bfv, [30, 40, 50, 60, 70])[0])
print("Created swagger_files/")
