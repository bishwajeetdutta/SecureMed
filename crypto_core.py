"""Dual-scheme TenSEAL cryptographic core (BFV + CKKS) for SecureMed."""

from pathlib import Path
import tenseal as ts


# Client-side scaling factor for CKKS billing amounts to prevent scale overflow
# when summing or squaring thousands of currency values.
BILLING_SCALE = 100000.0

BFV_POLY_MODULUS_DEGREE = 8192

CKKS_CONFIGS = {
    "standard": {
        "poly_modulus_degree": 8192,
        "coeff_mod_bit_sizes": [60, 40, 40, 60],
        "global_scale": 2**40,
    },
    "high": {
        "poly_modulus_degree": 16384,
        "coeff_mod_bit_sizes": [60, 50, 50, 50, 60],
        "global_scale": 2**50,
    },
}


def _is_prime(n):
    """Simple primality test for small modulus verification."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def find_bfv_plain_modulus(poly_modulus_degree=BFV_POLY_MODULUS_DEGREE, min_value=10_000_000):
    """Find a prime plain_modulus > min_value satisfying p % (2 * N) == 1 for BFV batching."""
    step = 2 * poly_modulus_degree
    k = (min_value // step) + 1
    candidate = k * step + 1
    while not _is_prime(candidate):
        k += 1
        candidate = k * step + 1
    return candidate


# Verified prime > 10_000_000 with p % (2 * 8192) == 1 (10027009).
BFV_PLAIN_MODULUS = find_bfv_plain_modulus(BFV_POLY_MODULUS_DEGREE, min_value=10_000_000)


# ---------------------------------------------------------------------------
# Context Creation & Zero-Trust Key Management
# ---------------------------------------------------------------------------

def create_bfv_context(poly_modulus_degree=BFV_POLY_MODULUS_DEGREE):
    """Create a 128-bit security BFV context with Galois and relinearization keys."""
    plain_modulus = find_bfv_plain_modulus(poly_modulus_degree, min_value=10_000_000)
    ctx = ts.context(
        ts.SCHEME_TYPE.BFV,
        poly_modulus_degree=poly_modulus_degree,
        plain_modulus=plain_modulus,
    )
    ctx.generate_galois_keys()
    ctx.generate_relin_keys()
    return ctx


def create_ckks_context(precision_mode="standard"):
    """Create a 128-bit security CKKS context ('standard' or 'high' precision)."""
    if precision_mode not in CKKS_CONFIGS:
        raise ValueError(
            f"Unknown precision_mode '{precision_mode}'. Choose from {list(CKKS_CONFIGS)}."
        )
    cfg = CKKS_CONFIGS[precision_mode]
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg["poly_modulus_degree"],
        coeff_mod_bit_sizes=cfg["coeff_mod_bit_sizes"],
    )
    ctx.global_scale = cfg["global_scale"]
    ctx.generate_galois_keys()
    ctx.generate_relin_keys()
    return ctx


def save_secret_context(ctx, file_path):
    """Save the full TenSEAL context (including secret key) locally on the client."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    secret_bytes = ctx.serialize(
        save_secret_key=True,
        save_public_key=True,
        save_galois_keys=True,
        save_relin_keys=True,
    )
    path.write_bytes(secret_bytes)
    return str(path)


def load_context(file_path):
    """Load a serialized TenSEAL context from disk."""
    return ts.context_from(Path(file_path).read_bytes())


def export_public_context_bytes(ctx):
    """Strip the secret key and return public + evaluation-only context bytes for the cloud."""
    return ctx.serialize(
        save_secret_key=False,
        save_public_key=True,
        save_galois_keys=True,
        save_relin_keys=True,
    )


def _load_public_context(public_ctx_bytes):
    """Load a cloud-safe context and verify that no secret key is attached."""
    ctx = ts.context_from(public_ctx_bytes)
    if ctx.is_private():
        raise ValueError("Zero-Trust violation: cloud context must not contain a secret key.")
    return ctx


# ---------------------------------------------------------------------------
# Dynamic SIMD Chunking Helpers
# ---------------------------------------------------------------------------

def get_poly_modulus_degree(ctx):
    """Read poly_modulus_degree dynamically from a TenSEAL context."""
    return ctx.seal_context().data.key_context_data().parms().poly_modulus_degree()


def get_chunk_size(ctx, scheme):
    """Derive the SIMD chunk size dynamically from the context's poly_modulus_degree.

    Note: CKKS uses poly_modulus_degree // 2 slots. BFV's SEAL BatchEncoder exposes
    poly_modulus_degree total slots as a 2 x (poly_modulus_degree // 2) matrix, and
    TenSEAL's BFVVector.sum() rotates within one row, so chunks > poly_modulus_degree // 2
    raise 'ValueError: step count too large' during homomorphic summation.
    Using poly_modulus_degree // 2 keeps multi-chunk BFV sums safe at 5k/10k+ rows.
    """
    poly_deg = get_poly_modulus_degree(ctx)
    scheme_lower = scheme.lower()
    if scheme_lower == "ckks":
        return poly_deg // 2
    if scheme_lower == "bfv":
        return poly_deg // 2
    raise ValueError(f"Unsupported scheme: {scheme}")


def _chunk_list(values, chunk_size):
    """Split a list into contiguous chunks of at most chunk_size elements."""
    return [values[i : i + chunk_size] for i in range(0, len(values), chunk_size)]


# ---------------------------------------------------------------------------
# Client-Side Encryption & Decryption
# ---------------------------------------------------------------------------

def encrypt_bfv(ctx, int_values):
    """Encrypt an integer list using BFV with dynamic SIMD chunking."""
    chunk_size = get_chunk_size(ctx, "bfv")
    clean_ints = [int(v) for v in int_values]
    chunks = _chunk_list(clean_ints, chunk_size)
    return [ts.bfv_vector(ctx, chunk).serialize() for chunk in chunks]


def decrypt_bfv_scalar(secret_ctx, encrypted_bytes):
    """Decrypt a serialized BFV scalar result using the client secret context."""
    if not secret_ctx.is_private():
        raise ValueError("Secret key is required for BFV decryption.")
    vec = ts.bfv_vector_from(secret_ctx, encrypted_bytes)
    return int(vec.decrypt()[0])


def encrypt_ckks(ctx, float_values, scale_factor=BILLING_SCALE):
    """Scale and encrypt a float list using CKKS with dynamic SIMD chunking."""
    chunk_size = get_chunk_size(ctx, "ckks")
    scaled = [float(v) / scale_factor for v in float_values]
    chunks = _chunk_list(scaled, chunk_size)
    return [ts.ckks_vector(ctx, chunk).serialize() for chunk in chunks]


def decrypt_ckks_scalar(secret_ctx, encrypted_bytes, rescale_factor=BILLING_SCALE):
    """Decrypt a serialized CKKS scalar result and rescale back to original units."""
    if not secret_ctx.is_private():
        raise ValueError("Secret key is required for CKKS decryption.")
    vec = ts.ckks_vector_from(secret_ctx, encrypted_bytes)
    return float(vec.decrypt()[0]) * rescale_factor


# ---------------------------------------------------------------------------
# Cloud-Side Homomorphic Routines (Public + Eval Keys Only)
# ---------------------------------------------------------------------------

def he_bfv_sum(public_ctx_bytes, serialized_chunks):
    """Homomorphically sum all BFV ciphertext chunks using only the public context."""
    if not serialized_chunks:
        raise ValueError("serialized_chunks must not be empty.")
    pub_ctx = _load_public_context(public_ctx_bytes)

    total = None
    for chunk_bytes in serialized_chunks:
        vec = ts.bfv_vector_from(pub_ctx, chunk_bytes)
        chunk_sum = vec.sum()
        total = chunk_sum if total is None else total + chunk_sum

    return total.serialize()


def _sum_ckks_chunks(pub_ctx, serialized_chunks):
    """Sum serialized CKKS ciphertext chunks using an already-loaded public context."""
    if not serialized_chunks:
        raise ValueError("serialized_chunks must not be empty.")

    total = None
    for chunk_bytes in serialized_chunks:
        vec = ts.ckks_vector_from(pub_ctx, chunk_bytes)
        chunk_sum = vec.sum()
        total = chunk_sum if total is None else total + chunk_sum
    return total


def he_ckks_sum(public_ctx_bytes, serialized_chunks):
    """Homomorphically sum all CKKS ciphertext chunks using only the public context."""
    pub_ctx = _load_public_context(public_ctx_bytes)
    total = _sum_ckks_chunks(pub_ctx, serialized_chunks)
    return total.serialize()


def he_ckks_mean(public_ctx_bytes, serialized_chunks, total_count):
    """Homomorphically compute the mean of CKKS chunks via scalar multiplication by 1/N."""
    if total_count <= 0:
        raise ValueError("total_count must be positive.")
    pub_ctx = _load_public_context(public_ctx_bytes)
    total_sum = _sum_ckks_chunks(pub_ctx, serialized_chunks)
    mean_vec = total_sum * (1.0 / float(total_count))
    return mean_vec.serialize()


def he_ckks_variance(public_ctx_bytes, serialized_chunks, total_count):
    """Homomorphically compute population variance E[X^2] - (E[X])^2 on CKKS chunks."""
    if not serialized_chunks:
        raise ValueError("serialized_chunks must not be empty.")
    if total_count <= 0:
        raise ValueError("total_count must be positive.")
    pub_ctx = _load_public_context(public_ctx_bytes)

    sum_x = None
    sum_x_sq = None
    for chunk_bytes in serialized_chunks:
        vec = ts.ckks_vector_from(pub_ctx, chunk_bytes)
        chunk_sum = vec.sum()
        # vec * vec uses relinearization keys from pub_ctx automatically.
        chunk_sq_sum = (vec * vec).sum()

        sum_x = chunk_sum if sum_x is None else sum_x + chunk_sum
        sum_x_sq = chunk_sq_sum if sum_x_sq is None else sum_x_sq + chunk_sq_sum

    inv_n = 1.0 / float(total_count)
    mean_x = sum_x * inv_n
    e_x_sq = sum_x_sq * inv_n
    variance = e_x_sq - (mean_x * mean_x)
    return variance.serialize()
