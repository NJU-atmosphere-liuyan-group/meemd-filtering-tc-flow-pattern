"""Paired-noise CEEMD and sequential spatial MEEMD.

Supports two EMD backends: the default fixed_sift backend (fixed sifting
iterations with endpoint-constrained cubic envelopes) and the optional
pyemd backend (PyEMD.EMD). CEEMD here is complementary ensemble EMD, not
CEEMDAN. Arrays use (longitude, latitude) axis order.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
import platform

import numpy as np
from PyEMD import EMD
from .fixed_sift import (
    HAS_NUMBA,
    ceemd_batch_fast,
    ceemd_profile_fast,
    decompose as fixed_sift_decompose,
)


@dataclass(frozen=True)
class Config:
    noise_std: float = 0.2
    pairs: int = 200
    sift_iterations: int = 10
    seed: int = 173
    latitude_imfs: int | None = None
    longitude_imfs: int | None = None
    backend: str = "fixed_sift"

    def __post_init__(self):
        if self.backend not in ("pyemd", "fixed_sift"):
            raise ValueError("backend must be 'pyemd' or 'fixed_sift'")
        if not np.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and nonnegative")
        for key in ("pairs", "sift_iterations", "seed"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{key} must be an integer")
            if value < (0 if key == "seed" else 1):
                raise ValueError(f"invalid {key}")
        for key in ("latitude_imfs", "longitude_imfs"):
            value = getattr(self, key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1):
                raise ValueError(f"{key} must be a positive integer or None")


def imf_count(length):
    """Default requested IMF count, excluding the residual."""
    if length < 4:
        raise ValueError("at least four samples are required")
    return int(np.floor(np.log2(length))) - 1


def _real_array(value):
    if np.iscomplexobj(value):
        raise ValueError("complex input is not supported")
    data = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError("input contains NaN or infinity; handle missing data explicitly")
    return data


def _generate_standard_noise(pairs, length, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    noise = np.empty((pairs, length), dtype=np.float64)
    for pair in range(pairs):
        noise[pair] = rng.standard_normal(length)
    return noise


def ceemd(signal, config=Config(), num_imfs=None, standard_noise=None):
    """Return (N x [original, IMF1..IMFm, residual], diagnostics).

    Uses the fixed_sift backend by default; Config(backend='pyemd') switches
    the base EMD solver while keeping paired-noise averaging unchanged.
    Each pair uses the SAME noise vector with opposite signs. The PyEMD
    backend zero-fills missing IMFs before the residual. The fixed_sift
    backend always runs the requested number of sifting stages.
    Optional standard_noise has shape (pairs, N) for reproducible custom noise.
    A private PCG64 stream leaves NumPy's global RNG unchanged; same-length
    profiles share the same stream for a given seed.
    """
    x = _real_array(signal)
    if x.ndim != 1:
        raise ValueError("signal must be a one-dimensional array")
    default_count = imf_count(x.size)
    m = default_count if num_imfs is None else num_imfs
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("num_imfs must be a positive integer")
    if standard_noise is not None:
        standard_noise = _real_array(standard_noise)
        if standard_noise.shape != (config.pairs, x.size):
            raise ValueError("standard_noise must have shape (pairs, signal length)")

    sigma = float(np.std(x, ddof=1))  # Sample standard deviation (ddof=1).
    out = np.zeros((x.size, m + 2))
    out[:, 0] = x
    counts = np.zeros(m + 1, dtype=np.int64)
    if sigma == 0:
        out[:, -1] = x
        counts[m if config.backend == "fixed_sift" else 0] = 2 * config.pairs
    elif config.backend == "fixed_sift" and HAS_NUMBA:
        noise_matrix = (_generate_standard_noise(config.pairs, x.size, config.seed)
                        if standard_noise is None else standard_noise)
        out[:, 1:] = ceemd_profile_fast(x, noise_matrix, config.noise_std, m, config.sift_iterations)
        counts[m] = 2 * config.pairs
    else:
        rng = np.random.Generator(np.random.PCG64(config.seed))
        if config.backend == "pyemd":
            center = float(np.mean(x))
            normalized = (x - center) / sigma
            # Extrema exhaustion still terminates EMD despite FIXE.
            engine = EMD(FIXE=config.sift_iterations,
                         MAX_ITERATION=config.sift_iterations + 2,
                         spline_kind="cubic", extrema_detection="simple",
                         nbsym=2, range_thr=0.0, total_power_thr=0.0)
        accumulated = np.zeros((x.size, m + 1))
        for pair in range(config.pairs):
            z = rng.standard_normal(x.size) if standard_noise is None else standard_noise[pair]
            noise = ((config.noise_std * sigma) * z if config.backend == "fixed_sift"
                     else config.noise_std * z)
            for sign in (1, -1):
                if config.backend == "pyemd":
                    engine.emd(normalized + sign * noise, max_imf=m)
                    imfs, residual = engine.get_imfs_and_residue()
                    found = imfs.shape[0]
                    if found > m:
                        raise RuntimeError("backend returned more IMFs than requested")
                    if found:
                        accumulated[:, :found] += imfs.T
                    accumulated[:, -1] += residual
                else:
                    accumulated += fixed_sift_decompose(x + sign * noise, m,
                                                          config.sift_iterations)
                    found = m
                counts[found] += 1
        out[:, 1:] = accumulated * ((sigma if config.backend == "pyemd" else 1) / (2 * config.pairs))
        if config.backend == "pyemd":
            out[:, -1] += center
    error = float(np.max(np.abs(out[:, 1:].sum(axis=1) - x)))
    if not np.all(np.isfinite(out)):
        raise RuntimeError("nonfinite decomposition produced by backend")
    if error > 1e-10 * max(1.0, float(np.max(np.abs(x)))):
        raise RuntimeError(f"paired decomposition failed reconstruction: {error}")
    return out, {"requested_imfs": int(m), "imf_count_histogram": counts.tolist(),
                 "shortfall_trials": int(counts[:-1].sum()),
                 "max_reconstruction_error": error}


def reconstruct_scales(data):
    """Partition ALL A x B components by min(first_index, second_index).

    A and B include each direction's residual. In particular a 6 x 7
    decomposition retains the seventh component of the second direction.
    Returns shape (longitude, latitude, min(A, B)).
    """
    data = _real_array(data)
    if data.ndim != 4 or min(data.shape) < 1:
        raise ValueError("expected a nonempty 4D decomposition")
    a, b = data.shape[2:]
    return np.stack([data[:, :, k, k:].sum(axis=2)
                     + data[:, :, k + 1:, k].sum(axis=2)
                     for k in range(min(a, b))], axis=2)


def metadata(config):
    fixed = config.backend == "fixed_sift"
    return {"algorithm": "sequential-spatial-paired-CEEMD",
            "backend": "fixed_sift" if fixed else "PyEMD.EMD",
            "EMD_signal": None if fixed else version("EMD-signal"),
            "numpy": np.__version__, "scipy": version("scipy"),
            "python": platform.python_version(), "config": asdict(config),
            "rng": "PCG64 by default; custom standard_noise optional",
            "boundary": ("endpoints included and slope-constrained; not-a-knot cubic"
                         if fixed else "PyEMD mirrored extrema, nbsym=2, cubic spline"),
            "normalization": ("raw amplitude" if fixed else "center and divide by sample std (ddof=1)"),
            "shortfall_policy": ("fixed requested iterations and IMF columns; residual last"
                                 if fixed else "zero-fill missing IMFs; residual always last"),
            "axis_order": "longitude,latitude,latitude_component,longitude_component"}


def _profile_task(task):
    values, config, num_imfs, noise = task
    out, diag = ceemd(values, config, num_imfs=num_imfs, standard_noise=noise)
    return out[:, 1:], diag


def decompose_field(field, config=Config(), workers=1, progress=None,
                    standard_noise_lat=None, standard_noise_lon=None):
    """Decompose latitude first, then longitude; no nested parallelism.

    workers controls independent profile processes. Results are collected in
    input order; accumulation within an ensemble is always sequential.
    """
    field = _real_array(field)
    if field.ndim != 2:
        raise ValueError("field must have shape (longitude, latitude)")
    nx, ny = field.shape
    latitude_imfs = config.latitude_imfs or imf_count(ny)
    longitude_imfs = config.longitude_imfs or imf_count(nx)
    a, b = latitude_imfs + 1, longitude_imfs + 1
    for label, noise, length in (("latitude", standard_noise_lat, ny),
                                  ("longitude", standard_noise_lon, nx)):
        if noise is not None:
            checked = _real_array(noise)
            if checked.shape != (config.pairs, length):
                raise ValueError(f"{label} noise must have shape (pairs, axis length)")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    first_counts = np.zeros(a, dtype=np.int64)
    second_counts = np.zeros(b, dtype=np.int64)
    if config.backend == "fixed_sift" and HAS_NUMBA:
        lat_noise = (_generate_standard_noise(config.pairs, ny, config.seed)
                     if standard_noise_lat is None else _real_array(standard_noise_lat))
        first = ceemd_batch_fast(field, lat_noise, config.noise_std,
                                 latitude_imfs, config.sift_iterations, workers=workers)
        first_counts[latitude_imfs] = nx * 2 * config.pairs
        if progress:
            progress("latitude pass complete")
        lon_noise = (_generate_standard_noise(config.pairs, nx, config.seed)
                     if standard_noise_lon is None else _real_array(standard_noise_lon))
        lon_profiles = np.ascontiguousarray(first.transpose(2, 1, 0)).reshape(a * ny, nx)
        lon_out = ceemd_batch_fast(lon_profiles, lon_noise, config.noise_std,
                                   longitude_imfs, config.sift_iterations, workers=workers)
        result = np.ascontiguousarray(lon_out.reshape(a, ny, nx, b).transpose(2, 1, 0, 3))
        second_counts[longitude_imfs] = a * ny * 2 * config.pairs
        if progress:
            progress("longitude pass complete")
        if not np.all(np.isfinite(result)):
            raise RuntimeError("nonfinite decomposition produced by backend")
        max_error = float(np.max(np.abs(result.sum(axis=(2, 3)) - field)))
        if max_error > 1e-10 * max(1.0, float(np.max(np.abs(field)))):
            raise RuntimeError(f"paired decomposition failed reconstruction: {max_error}")
    else:
        first = np.empty((nx, ny, a))
        result = np.empty((nx, ny, a, b))
        pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        mapper = pool.map if pool else map
        try:
            for i, (parts, diag) in enumerate(mapper(_profile_task,
                                                    ((field[i, :], config, latitude_imfs, standard_noise_lat) for i in range(nx)))):
                first[i] = parts
                first_counts += diag["imf_count_histogram"]
                if progress and (i + 1) % 25 == 0:
                    progress(f"latitude profiles {i + 1}/{nx}")
            if progress:
                progress("latitude pass complete")
            tasks = ((first[:, j, k], config, longitude_imfs, standard_noise_lon) for k in range(a) for j in range(ny))
            for index, (parts, diag) in enumerate(mapper(_profile_task, tasks)):
                k, j = divmod(index, ny)
                result[:, j, k, :] = parts
                second_counts += diag["imf_count_histogram"]
                if progress and (index + 1) % 25 == 0:
                    progress(f"longitude profiles {index + 1}/{a * ny}")
                if progress and j == ny - 1:
                    progress(f"longitude pass {k + 1}/{a} complete")
        finally:
            if pool:
                pool.shutdown(wait=True)
        max_error = float(np.max(np.abs(result.sum(axis=(2, 3)) - field)))
    info = metadata(config)
    if standard_noise_lat is not None or standard_noise_lon is not None:
        info["rng"] = {"latitude": "supplied standard-normal samples" if standard_noise_lat is not None else "PCG64",
                       "longitude": "supplied standard-normal samples" if standard_noise_lon is not None else "PCG64"}
    info.update({"shape": list(result.shape), "workers": workers,
                 "requested_imfs": {"latitude": latitude_imfs, "longitude": longitude_imfs},
                 "first_imf_count_histogram": first_counts.tolist(),
                 "second_imf_count_histogram": second_counts.tolist(),
                 "shortfall_fraction": {"latitude": float(first_counts[:-1].sum()/first_counts.sum()),
                                        "longitude": float(second_counts[:-1].sum()/second_counts.sum())},
                 "max_reconstruction_error": max_error})
    return result, info
