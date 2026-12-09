"""Pairwise DTW distance matrices: blocked computation, progress, and reuse.

The matrix is computed in row blocks (so progress and a time estimate can be
shown) and the finished matrix can be kept on disk. A saved matrix is reused
only when it was computed from exactly the same sequences and DTW settings, so
changing only the clustering, UMAP or seed settings skips the slow step.

Saved matrices live in ``<cache_dir>/dtw_<route>.npz`` (upper triangle,
float64, so a reused matrix is identical to a fresh one). There is one file per
route and it is replaced when the inputs change, so disk use stays bounded.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

try:
    from dtaidistance import dtw as _dtaidistance_dtw
    from dtaidistance import dtw_ndim
except Exception:  # pragma: no cover - reported by _require_dtaidistance
    _dtaidistance_dtw = None
    dtw_ndim = None

CACHE_FORMAT_VERSION = 1
DEFAULT_MAX_BLOCKS = 20
# Fraction of the CPU count that OpenMP DTW realistically achieves.
_OPENMP_EFFICIENCY = 0.45
_ESTIMATE_SAMPLE_SIZE = 12


def _require_dtaidistance():
    if dtw_ndim is None:
        raise ImportError(
            "dtaidistance is required for DTW distance matrices. "
            "Install the BEHAV3D requirements in the active environment."
        )


def format_seconds(seconds):
    seconds = max(0, int(round(float(seconds))))
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def describe_dtw_backend():
    """Which dtaidistance build is active (C library, OpenMP) and how many CPUs."""
    version = "not installed"
    try:
        import dtaidistance

        version = str(getattr(dtaidistance, "__version__", "unknown"))
    except Exception:
        pass
    return {
        "version": version,
        "c_available": getattr(_dtaidistance_dtw, "dtw_cc", None) is not None,
        "openmp_available": getattr(_dtaidistance_dtw, "dtw_cc_omp", None) is not None,
        "cpus": os.cpu_count() or 1,
    }


def format_backend_line(info, parallel):
    line = (
        f"dtaidistance {info['version']} | C library: {'yes' if info['c_available'] else 'no'}"
        f" | multi-core (OpenMP): {'yes' if info['openmp_available'] else 'no'}"
        f" | CPUs: {info['cpus']} | parallel setting: {'on' if parallel else 'off'}"
    )
    if parallel and not info["openmp_available"]:
        line += (
            " | WARNING: this dtaidistance build has no multi-core support, "
            "so DTW runs on a single core"
        )
    return line


def plan_row_blocks(n, max_blocks=DEFAULT_MAX_BLOCKS):
    """Split rows 0..n-1 into contiguous blocks holding about the same number of pairs.

    Row ``i`` owns ``n - 1 - i`` pairs (columns to its right), so early rows are
    heavy. The pair-free last row always joins the previous block.
    """
    n = int(n)
    max_blocks = max(1, int(max_blocks))
    if n <= 2:
        return [(0, n)]
    total = n * (n - 1) // 2
    target = -(-total // max_blocks)
    blocks = []
    start = 0
    acc = 0
    for row in range(n - 1):
        acc += n - 1 - row
        if acc >= target and row + 1 < n - 1:
            blocks.append((start, row + 1))
            start = row + 1
            acc = 0
    blocks.append((start, n))
    return blocks


def _pairs_in_block(n, r0, r1):
    return sum(n - 1 - i for i in range(r0, min(r1, n - 1)))


def compute_blocked_distance_matrix(
    sequences, *, dtw_kwargs, parallel=True, max_blocks=DEFAULT_MAX_BLOCKS, progress=None
):
    """Full symmetric DTW matrix, computed block by block.

    ``progress(done_pairs, total_pairs, elapsed_seconds)`` is called after each block.
    """
    _require_dtaidistance()
    n = len(sequences)
    if n == 0:
        raise ValueError("No sequences available for distance computation.")
    distances = np.zeros((n, n), dtype=np.double)
    if n == 1:
        return distances
    total = n * (n - 1) // 2
    started = time.perf_counter()
    done = 0
    for r0, r1 in plan_row_blocks(n, max_blocks):
        block = dtw_ndim.distance_matrix_fast(
            sequences, block=((r0, r1), (r0, n)), compact=False, parallel=bool(parallel), **dtw_kwargs
        )
        distances[r0:r1, r0:] = np.triu(np.asarray(block)[r0:r1, r0:], k=1)
        done += _pairs_in_block(n, r0, r1)
        if progress is not None:
            progress(done, total, time.perf_counter() - started)
    for i in range(n - 1):
        distances[i + 1:, i] = distances[i, i + 1:]
    return distances


def estimate_dtw_seconds(sequences, *, dtw_kwargs, parallel=True):
    """Rough total time, extrapolated from timing a few pairs on one core."""
    _require_dtaidistance()
    n = len(sequences)
    if n < 2:
        return 0.0
    k = min(n, _ESTIMATE_SAMPLE_SIZE)
    chosen = np.random.default_rng(0).choice(n, size=k, replace=False)
    sample = [sequences[int(i)] for i in chosen]
    started = time.perf_counter()
    dtw_ndim.distance_matrix_fast(sample, compact=False, parallel=False, **dtw_kwargs)
    per_pair = max(time.perf_counter() - started, 1e-6) / (k * (k - 1) // 2)
    seconds = per_pair * n * (n - 1) / 2
    info = describe_dtw_backend()
    if parallel and info["openmp_available"]:
        seconds /= max(1.0, _OPENMP_EFFICIENCY * info["cpus"])
    return max(seconds, 1e-6)


def fingerprint_params(dtw_kwargs, route):
    """DTW settings that change the distance values (``parallel`` does not)."""
    return {
        "route": str(route),
        "dtaidistance": describe_dtw_backend()["version"],
        "kwargs": {str(k): dtw_kwargs[k] for k in sorted(dtw_kwargs)},
    }


def dtw_fingerprint(sequences, params):
    """Hash of the DTW settings and every sequence's exact values, in order."""
    digest = hashlib.sha256()
    digest.update(
        json.dumps({"format": CACHE_FORMAT_VERSION, "params": params}, sort_keys=True, default=str).encode()
    )
    digest.update(str(len(sequences)).encode())
    for seq in sequences:
        values = np.ascontiguousarray(seq, dtype=np.float64)
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def save_cached_distances(path, fingerprint, distances):
    """Write the upper triangle atomically (temp file, then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(distances.shape[0])
    upper = (
        np.concatenate([distances[i, i + 1:] for i in range(n - 1)])
        if n > 1
        else np.zeros(0, dtype=np.double)
    )
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as handle:
            np.savez(
                handle,
                upper=upper,
                n=np.int64(n),
                fingerprint=np.array(str(fingerprint)),
                version=np.int64(CACHE_FORMAT_VERSION),
            )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_cached_distances(path, fingerprint, n):
    """The saved matrix, or None when missing, unreadable, or for different inputs."""
    path = Path(path)
    n = int(n)
    try:
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["version"]) != CACHE_FORMAT_VERSION:
                return None
            if str(saved["fingerprint"]) != str(fingerprint) or int(saved["n"]) != n:
                return None
            upper = np.asarray(saved["upper"], dtype=np.double)
        if upper.size != n * (n - 1) // 2:
            return None
        distances = np.zeros((n, n), dtype=np.double)
        offset = 0
        for i in range(n - 1):
            width = n - 1 - i
            distances[i, i + 1:] = upper[offset:offset + width]
            distances[i + 1:, i] = upper[offset:offset + width]
            offset += width
        return distances
    except Exception:
        return None


def _describe_sequences(sequences):
    lengths = [len(s) for s in sequences]
    ndim = sequences[0].shape[1] if np.ndim(sequences[0]) > 1 else 1
    span = f"{min(lengths)}" if min(lengths) == max(lengths) else f"{min(lengths)}-{max(lengths)}"
    return f"{span} timepoints x {ndim} features"


def compute_dtw_matrix(
    sequences, *, route, cache_dir, dtw_kwargs, parallel=True, log=print,
    max_blocks=DEFAULT_MAX_BLOCKS,
):
    """DTW matrix for ``sequences``, reusing a saved one when the inputs are unchanged.

    ``route`` names the cache file (``dtaidistance`` or ``original_behav3d``).
    ``cache_dir=None`` turns reuse off. A cache problem never stops the run.
    """
    sequences = list(sequences)
    n = len(sequences)
    log(format_backend_line(describe_dtw_backend(), parallel))
    cache_path = fingerprint = None
    if cache_dir is not None and n > 1:
        cache_path = Path(cache_dir) / f"dtw_{route}.npz"
        fingerprint = dtw_fingerprint(sequences, fingerprint_params(dtw_kwargs, route))
        cached = load_cached_distances(cache_path, fingerprint, n)
        if cached is not None:
            log(f"- Reusing saved DTW distances for {n} tracks (nothing changed since they were calculated): {cache_path}")
            return cached

    total = n * (n - 1) // 2
    log(f"- Calculating DTW for {n} tracks ({total:,} pairs, {_describe_sequences(sequences) if n else 'no data'})")
    if n > 1:
        estimate = estimate_dtw_seconds(sequences, dtw_kwargs=dtw_kwargs, parallel=parallel)
        log(f"  Rough time estimate: about {format_seconds(estimate)} (updated as it runs)")

    def _report(done, pairs, elapsed):
        remaining = elapsed * (pairs - done) / done if done else 0.0
        log(
            f"  DTW {int(100 * done / pairs):3d}% | {done:,}/{pairs:,} pairs | "
            f"elapsed {format_seconds(elapsed)} | about {format_seconds(remaining)} left"
        )

    started = time.perf_counter()
    distances = compute_blocked_distance_matrix(
        sequences, dtw_kwargs=dtw_kwargs, parallel=parallel, max_blocks=max_blocks, progress=_report,
    )
    log(f"- DTW finished in {format_seconds(time.perf_counter() - started)}")
    if cache_path is not None:
        try:
            save_cached_distances(cache_path, fingerprint, distances)
            size_mb = cache_path.stat().st_size / 1e6
            log(f"  Saved DTW distances for reuse ({size_mb:,.0f} MB): {cache_path}")
        except Exception as exc:  # a cache problem must never lose a finished DTW run
            log(f"  Warning: could not save the DTW distances for reuse ({exc}).")
    return distances
