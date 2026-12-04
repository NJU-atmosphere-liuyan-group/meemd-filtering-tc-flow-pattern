"""Explicit selection of reconstructed spatial scales.

Indices reproduce a chosen scientific convention. Wavelength selection is an
optional spectral heuristic on the *reconstructed* two-dimensional scales;
it is not an IMF period supplied by EMD.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ScaleSelection:
    mode: str = "indices"
    indices: tuple[int, ...] = (4, 5, 6)  # one-based default scale indices
    min_wavelength_km: float | None = None
    min_long_energy_fraction: float = 0.5

    def __post_init__(self):
        if self.mode not in ("indices", "wavelength"):
            raise ValueError("mode must be 'indices' or 'wavelength'")
        if self.mode == "indices":
            if not self.indices or any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in self.indices):
                raise ValueError("indices must be positive one-based integers")
            if len(set(self.indices)) != len(self.indices):
                raise ValueError("indices must be unique")
        else:
            if self.min_wavelength_km is None or not np.isfinite(self.min_wavelength_km) or self.min_wavelength_km <= 0:
                raise ValueError("wavelength mode requires a positive min_wavelength_km")
            if not np.isfinite(self.min_long_energy_fraction) or not 0 <= self.min_long_energy_fraction <= 1:
                raise ValueError("min_long_energy_fraction must be between zero and one")


def _spacing_km(grid, name):
    values = np.asarray(grid, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite one-dimensional coordinate")
    steps = np.diff(values)
    if np.any(steps == 0) or not np.allclose(steps, steps[0], rtol=1e-4, atol=1e-8):
        raise ValueError(f"{name} must have regular spacing")
    return abs(float(steps[0]))


def scale_spectrum(components, longitude, latitude, cutoff_km=None):
    """Return per-scale Fourier diagnostics on a regular lon/lat grid.

    Uses 111.195 km/degree and mean-latitude longitude spacing. The finite
    rectangular domain and projection approximation limit physical precision.
    DC power is treated as infinitely long wavelength.
    """
    parts = np.asarray(components, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    lat = np.asarray(latitude, dtype=float)
    if parts.ndim != 3 or parts.shape[:2] != (lon.size, lat.size) or not np.all(np.isfinite(parts)):
        raise ValueError("components must have shape (longitude, latitude, scale) and be finite")
    dx = _spacing_km(lon, "longitude") * 111.195 * np.cos(np.deg2rad(np.mean(lat)))
    dy = _spacing_km(lat, "latitude") * 111.195
    if dx <= 0 or dy <= 0:
        raise ValueError("invalid physical grid spacing")
    kx = np.fft.fftfreq(lon.size, d=dx)[:, None]
    ky = np.fft.fftfreq(lat.size, d=dy)[None, :]
    wavenumber = np.hypot(kx, ky)
    stats = []
    for index in range(parts.shape[2]):
        power = np.abs(np.fft.fft2(parts[:, :, index])) ** 2
        total = float(power.sum())
        if total:
            mean_wavenumber = float((power * wavenumber).sum() / total)
            dominant_wavelength = None if mean_wavenumber == 0 else 1 / mean_wavenumber
            long_fraction = (float(power[wavenumber <= 1 / cutoff_km].sum() / total)
                             if cutoff_km is not None else None)
            dc_fraction = float(power[0, 0] / total)
        else:
            dominant_wavelength = None
            long_fraction = 0.0 if cutoff_km is not None else None
            dc_fraction = 0.0
        stats.append({"scale": index + 1, "energy": float(np.sum(parts[:, :, index] ** 2)),
                      "spectral_centroid_wavelength_km": dominant_wavelength,
                      "dc_energy_fraction": dc_fraction,
                      "long_energy_fraction": long_fraction})
    return stats


def select_background(components, selection, longitude=None, latitude=None):
    """Select scales and return (background, metadata); never silently clip indices."""
    parts = np.asarray(components, dtype=float)
    if parts.ndim != 3 or parts.shape[2] == 0 or not np.all(np.isfinite(parts)):
        raise ValueError("components must be a finite 3D array")
    if (longitude is None) != (latitude is None):
        raise ValueError("provide both longitude and latitude")
    stats = (scale_spectrum(parts, longitude, latitude, selection.min_wavelength_km)
             if longitude is not None else None)
    if selection.mode == "indices":
        if max(selection.indices) > parts.shape[2]:
            raise ValueError(f"requested scale {max(selection.indices)} exceeds {parts.shape[2]} available scales")
        chosen = list(selection.indices)
    else:
        if stats is None:
            raise ValueError("wavelength selection requires longitude and latitude")
        chosen = [row["scale"] for row in stats
                  if row["energy"] > 0 and row["long_energy_fraction"] >= selection.min_long_energy_fraction]
        if not chosen:
            raise ValueError("no scale meets the wavelength criterion")
    background = parts[:, :, np.array(chosen) - 1].sum(axis=2)
    info = {"mode": selection.mode, "selected_scales": chosen,
            "available_scales": parts.shape[2],
            "min_wavelength_km": selection.min_wavelength_km,
            "min_long_energy_fraction": selection.min_long_energy_fraction if selection.mode == "wavelength" else None,
            "scale_spectrum": stats}
    return background, info
