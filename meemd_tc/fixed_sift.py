"""Fixed-count EMD with endpoint-constrained cubic envelopes.

Uses optional Numba JIT compilation (with tridiagonal not-a-knot cubic spline
solvers and thread-level parallelism across independent profiles) when Numba is
installed, falling back automatically to SciPy's CubicSpline otherwise.
"""
import numpy as np
from scipy.interpolate import CubicSpline

try:
    from numba import config as _nb_config
    from numba import get_num_threads, njit, prange, set_num_threads

    HAS_NUMBA = True
except Exception:  # pragma: no cover - optional accelerator fallback
    HAS_NUMBA = False


def _envelope_scipy(values, upper):
    middle = ((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])
              if upper else
              (values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:]))
    indices = np.concatenate(([0], np.flatnonzero(middle) + 1, [values.size - 1]))
    levels = values[indices].copy()
    if indices.size >= 4:
        left_slope = (levels[2] - levels[1]) / (indices[2] - indices[1])
        right_slope = (levels[-2] - levels[-3]) / (indices[-2] - indices[-3])
        left_estimate = levels[1] + left_slope * (indices[0] - indices[1])
        right_estimate = levels[-2] + right_slope * (indices[-1] - indices[-2])
        levels[0] = max(levels[0], left_estimate) if upper else min(levels[0], left_estimate)
        levels[-1] = max(levels[-1], right_estimate) if upper else min(levels[-1], right_estimate)
    if indices.size == 3:
        # A three-knot not-a-knot spline is one quadratic, not two separately
        # evaluated pieces. Direct divided differences preserve its symmetry.
        h0 = indices[1] - indices[0]
        h1 = indices[2] - indices[1]
        slope0 = (levels[1] - levels[0]) / h0
        slope1 = (levels[2] - levels[1]) / h1
        curvature = (slope1 - slope0) / (indices[2] - indices[0])
        slope = slope0 - curvature * h0
        t = np.arange(values.size) - indices[0]
        return (curvature * t + slope) * t + levels[0]
    return CubicSpline(indices, levels)(np.arange(values.size))


if HAS_NUMBA:
    @njit
    def _envelope_into(values, upper, idx_buf, y_buf, h_buf, d_buf,
                       sub_buf, diag_buf, sup_buf, rhs_buf, s_buf, out_buf):
        n = values.size
        idx_buf[0] = 0
        y_buf[0] = values[0]
        m = 1
        if upper:
            for i in range(1, n - 1):
                v = values[i]
                if v >= values[i - 1] and v >= values[i + 1]:
                    idx_buf[m] = i
                    y_buf[m] = v
                    m += 1
        else:
            for i in range(1, n - 1):
                v = values[i]
                if v <= values[i - 1] and v <= values[i + 1]:
                    idx_buf[m] = i
                    y_buf[m] = v
                    m += 1
        idx_buf[m] = n - 1
        y_buf[m] = values[n - 1]
        m += 1

        if m >= 4:
            left_slope = (y_buf[2] - y_buf[1]) / (idx_buf[2] - idx_buf[1])
            right_slope = (y_buf[m - 2] - y_buf[m - 3]) / (idx_buf[m - 2] - idx_buf[m - 3])
            left_est = y_buf[1] + left_slope * (idx_buf[0] - idx_buf[1])
            right_est = y_buf[m - 2] + right_slope * (idx_buf[m - 1] - idx_buf[m - 2])
            if upper:
                if left_est > y_buf[0]:
                    y_buf[0] = left_est
                if right_est > y_buf[m - 1]:
                    y_buf[m - 1] = right_est
            else:
                if left_est < y_buf[0]:
                    y_buf[0] = left_est
                if right_est < y_buf[m - 1]:
                    y_buf[m - 1] = right_est

        if m == 2:
            slope = (y_buf[1] - y_buf[0]) / float(idx_buf[1] - idx_buf[0])
            y0 = y_buf[0]
            for t in range(n):
                out_buf[t] = y0 + slope * t
            return

        if m == 3:
            h0 = float(idx_buf[1] - idx_buf[0])
            h1 = float(idx_buf[2] - idx_buf[1])
            slope0 = (y_buf[1] - y_buf[0]) / h0
            slope1 = (y_buf[2] - y_buf[1]) / h1
            curvature = (slope1 - slope0) / float(idx_buf[2] - idx_buf[0])
            slope = slope0 - curvature * h0
            y0 = y_buf[0]
            for t in range(n):
                out_buf[t] = (curvature * t + slope) * t + y0
            return

        # Not-a-knot cubic spline solved via O(m) tridiagonal Thomas algorithm.
        for k in range(m - 1):
            hk = float(idx_buf[k + 1] - idx_buf[k])
            h_buf[k] = hk
            d_buf[k] = (y_buf[k + 1] - y_buf[k]) / hk

        d_left = h_buf[0] + h_buf[1]
        diag_buf[0] = h_buf[1]
        sup_buf[0] = d_left
        rhs_buf[0] = ((h_buf[0] + 2.0 * d_left) * h_buf[1] * d_buf[0]
                      + h_buf[0] * h_buf[0] * d_buf[1]) / d_left

        for k in range(1, m - 1):
            sub_buf[k] = h_buf[k]
            diag_buf[k] = 2.0 * (h_buf[k - 1] + h_buf[k])
            sup_buf[k] = h_buf[k - 1]
            rhs_buf[k] = 3.0 * (h_buf[k] * d_buf[k - 1] + h_buf[k - 1] * d_buf[k])

        ha = h_buf[m - 3]
        hb = h_buf[m - 2]
        d_right = ha + hb
        sub_buf[m - 1] = d_right
        diag_buf[m - 1] = ha
        rhs_buf[m - 1] = (hb * hb * d_buf[m - 3]
                          + (2.0 * d_right + hb) * ha * d_buf[m - 2]) / d_right

        for k in range(1, m):
            w = sub_buf[k] / diag_buf[k - 1]
            diag_buf[k] -= w * sup_buf[k - 1]
            rhs_buf[k] -= w * rhs_buf[k - 1]

        s_buf[m - 1] = rhs_buf[m - 1] / diag_buf[m - 1]
        for k in range(m - 2, -1, -1):
            s_buf[k] = (rhs_buf[k] - sup_buf[k] * s_buf[k + 1]) / diag_buf[k]

        for k in range(m - 1):
            x0 = idx_buf[k]
            x1 = idx_buf[k + 1]
            hk = h_buf[k]
            dk = d_buf[k]
            sk = s_buf[k]
            sk1 = s_buf[k + 1]
            yk = y_buf[k]
            c2 = (3.0 * dk - 2.0 * sk - sk1) / hk
            c3 = (sk + sk1 - 2.0 * dk) / (hk * hk)
            end = x1 + 1 if k == m - 2 else x1
            for t in range(x0, end):
                u = float(t - x0)
                out_buf[t] = ((c3 * u + c2) * u + sk) * u + yk

    @njit
    def _decompose_into(x, num_imfs, sift_iterations, acc,
                        rem, cand, env_u, env_l,
                        idx_buf, y_buf, h_buf, d_buf,
                        sub_buf, diag_buf, sup_buf, rhs_buf, s_buf):
        n = x.size
        for i in range(n):
            rem[i] = x[i]
        for comp in range(num_imfs):
            for i in range(n):
                cand[i] = rem[i]
            for _ in range(sift_iterations):
                _envelope_into(cand, True, idx_buf, y_buf, h_buf, d_buf,
                               sub_buf, diag_buf, sup_buf, rhs_buf, s_buf, env_u)
                _envelope_into(cand, False, idx_buf, y_buf, h_buf, d_buf,
                               sub_buf, diag_buf, sup_buf, rhs_buf, s_buf, env_l)
                for i in range(n):
                    cand[i] -= 0.5 * (env_u[i] + env_l[i])
            for i in range(n):
                acc[i, comp] += cand[i]
                rem[i] -= cand[i]
        for i in range(n):
            acc[i, num_imfs] += rem[i]

    @njit
    def _ceemd_profile_nb(x, standard_noise, noise_std, num_imfs, sift_iterations):
        n = x.size
        pairs = standard_noise.shape[0]
        acc = np.zeros((n, num_imfs + 1), dtype=np.float64)

        mean = 0.0
        for i in range(n):
            mean += x[i]
        mean /= n
        var = 0.0
        for i in range(n):
            diff = x[i] - mean
            var += diff * diff
        sigma = np.sqrt(var / (n - 1)) if n > 1 else 0.0

        if sigma == 0.0:
            for i in range(n):
                acc[i, num_imfs] = x[i]
            return acc

        scale = noise_std * sigma
        perturbed = np.empty(n, dtype=np.float64)
        rem = np.empty(n, dtype=np.float64)
        cand = np.empty(n, dtype=np.float64)
        env_u = np.empty(n, dtype=np.float64)
        env_l = np.empty(n, dtype=np.float64)
        idx_buf = np.empty(n, dtype=np.int64)
        y_buf = np.empty(n, dtype=np.float64)
        h_buf = np.empty(n, dtype=np.float64)
        d_buf = np.empty(n, dtype=np.float64)
        sub_buf = np.empty(n, dtype=np.float64)
        diag_buf = np.empty(n, dtype=np.float64)
        sup_buf = np.empty(n, dtype=np.float64)
        rhs_buf = np.empty(n, dtype=np.float64)
        s_buf = np.empty(n, dtype=np.float64)

        for p in range(pairs):
            for i in range(n):
                perturbed[i] = x[i] + scale * standard_noise[p, i]
            _decompose_into(perturbed, num_imfs, sift_iterations, acc,
                            rem, cand, env_u, env_l,
                            idx_buf, y_buf, h_buf, d_buf,
                            sub_buf, diag_buf, sup_buf, rhs_buf, s_buf)
            for i in range(n):
                perturbed[i] = x[i] - scale * standard_noise[p, i]
            _decompose_into(perturbed, num_imfs, sift_iterations, acc,
                            rem, cand, env_u, env_l,
                            idx_buf, y_buf, h_buf, d_buf,
                            sub_buf, diag_buf, sup_buf, rhs_buf, s_buf)

        inv = 1.0 / (2.0 * pairs)
        for i in range(n):
            for k in range(num_imfs + 1):
                acc[i, k] *= inv
        return acc

    @njit
    def _ceemd_batch_serial(profiles, standard_noise, noise_std, num_imfs, sift_iterations):
        count, n = profiles.shape
        out = np.empty((count, n, num_imfs + 1), dtype=np.float64)
        for p in range(count):
            out[p] = _ceemd_profile_nb(profiles[p], standard_noise, noise_std, num_imfs, sift_iterations)
        return out

    @njit(parallel=True)
    def _ceemd_batch_parallel(profiles, standard_noise, noise_std, num_imfs, sift_iterations):
        count, n = profiles.shape
        out = np.empty((count, n, num_imfs + 1), dtype=np.float64)
        for p in prange(count):
            out[p] = _ceemd_profile_nb(profiles[p], standard_noise, noise_std, num_imfs, sift_iterations)
        return out

    @njit
    def _envelope_nb_single(values, upper):
        n = values.size
        idx_buf = np.empty(n, dtype=np.int64)
        y_buf = np.empty(n, dtype=np.float64)
        h_buf = np.empty(n, dtype=np.float64)
        d_buf = np.empty(n, dtype=np.float64)
        sub_buf = np.empty(n, dtype=np.float64)
        diag_buf = np.empty(n, dtype=np.float64)
        sup_buf = np.empty(n, dtype=np.float64)
        rhs_buf = np.empty(n, dtype=np.float64)
        s_buf = np.empty(n, dtype=np.float64)
        out_buf = np.empty(n, dtype=np.float64)
        _envelope_into(values, upper, idx_buf, y_buf, h_buf, d_buf,
                       sub_buf, diag_buf, sup_buf, rhs_buf, s_buf, out_buf)
        return out_buf

    @njit
    def _decompose_nb_single(x, num_imfs, sift_iterations):
        n = x.size
        acc = np.zeros((n, num_imfs + 1), dtype=np.float64)
        rem = np.empty(n, dtype=np.float64)
        cand = np.empty(n, dtype=np.float64)
        env_u = np.empty(n, dtype=np.float64)
        env_l = np.empty(n, dtype=np.float64)
        idx_buf = np.empty(n, dtype=np.int64)
        y_buf = np.empty(n, dtype=np.float64)
        h_buf = np.empty(n, dtype=np.float64)
        d_buf = np.empty(n, dtype=np.float64)
        sub_buf = np.empty(n, dtype=np.float64)
        diag_buf = np.empty(n, dtype=np.float64)
        sup_buf = np.empty(n, dtype=np.float64)
        rhs_buf = np.empty(n, dtype=np.float64)
        s_buf = np.empty(n, dtype=np.float64)
        _decompose_into(x, num_imfs, sift_iterations, acc,
                        rem, cand, env_u, env_l,
                        idx_buf, y_buf, h_buf, d_buf,
                        sub_buf, diag_buf, sup_buf, rhs_buf, s_buf)
        return acc


def envelope(signal, upper):
    """Cubic envelope through interior extrema and both constrained endpoints."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError('signal must be one-dimensional with at least two points')
    if HAS_NUMBA:
        return _envelope_nb_single(np.ascontiguousarray(values), bool(upper))
    return _envelope_scipy(values, upper)


def decompose(signal, num_imfs, sift_iterations=10):
    """Always perform the requested number of fixed-length sifting stages."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size < 4 or not np.all(np.isfinite(x)):
        raise ValueError('signal must be finite, one-dimensional, length >= 4')
    if num_imfs < 1 or sift_iterations < 1:
        raise ValueError('num_imfs and sift_iterations must be positive')
    if HAS_NUMBA:
        return _decompose_nb_single(np.ascontiguousarray(x), int(num_imfs), int(sift_iterations))
    parts = np.empty((x.size, num_imfs + 1), dtype=float)
    remainder = x.copy()
    for component in range(num_imfs):
        candidate = remainder.copy()
        for _ in range(sift_iterations):
            candidate = candidate - 0.5 * (envelope(candidate, True) + envelope(candidate, False))
        parts[:, component] = candidate
        remainder = remainder - candidate
    parts[:, -1] = remainder
    return parts


def ceemd_profile_fast(signal, standard_noise, noise_std, num_imfs, sift_iterations):
    """Run paired-noise fixed_sift CEEMD on one 1D profile using Numba."""
    if not HAS_NUMBA:
        raise RuntimeError('Numba is not available')
    return _ceemd_profile_nb(
        np.ascontiguousarray(signal, dtype=np.float64),
        np.ascontiguousarray(standard_noise, dtype=np.float64),
        float(noise_std),
        int(num_imfs),
        int(sift_iterations),
    )


def ceemd_batch_fast(profiles, standard_noise, noise_std, num_imfs, sift_iterations, workers=1):
    """Run paired-noise fixed_sift CEEMD on a batch of 1D profiles using Numba threads."""
    if not HAS_NUMBA:
        raise RuntimeError('Numba is not available')
    arr = np.ascontiguousarray(profiles, dtype=np.float64)
    noise = np.ascontiguousarray(standard_noise, dtype=np.float64)
    if workers <= 1:
        return _ceemd_batch_serial(arr, noise, float(noise_std), int(num_imfs), int(sift_iterations))
    previous = get_num_threads()
    target = max(1, min(int(workers), int(_nb_config.NUMBA_NUM_THREADS)))
    set_num_threads(target)
    try:
        return _ceemd_batch_parallel(arr, noise, float(noise_std), int(num_imfs), int(sift_iterations))
    finally:
        set_num_threads(previous)
