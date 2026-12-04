# MEEMD 2D Spatial Filtering & Tropical Cyclone Classification

[中文](README.md) | English

A Python library for **Multi-Dimensional Ensemble Empirical Mode Decomposition (MEEMD) spatial filtering** and **objective tropical cyclone (TC) genesis flow-pattern classification**.

This repository provides the open-source Python implementation of the methodology published in *Journal of Geophysical Research: Atmospheres*:

> **Tan, J.-L., Liu, Y., Wu, S., & Qiu, X. (2026).** Reexamine the large-scale flow pattern associated with tropical cyclogenesis using multi-dimensional ensemble empirical mode decomposition. *Journal of Geophysical Research: Atmospheres*, 131, e2026JD046551. https://doi.org/10.1029/2026JD046551

---

## Architecture

The project is organized into two decoupled layers—a general 2D regular-grid filtering library and a TC genesis classification application:

```text
meemd_filtering_tc_classification/
├── meemd_tc/
│   ├── fixed_sift.py        # Fixed-sift EMD kernel (tridiagonal not-a-knot cubic splines + Numba)
│   ├── decomposition.py     # 1D CEEMD, sequential lat→lon 2D decomposition, and scale reconstruction
│   ├── selection.py         # Background scale selection (explicit indices / 2D FFT wavelength fraction)
│   ├── api.py               # General array-level filtering entry point (filter_field)
│   ├── field_cli.py         # General NPZ filtering CLI (meemd-filter)
│   ├── data.py              # ERA-style NetCDF, genesis record, and IBTrACS track adapters
│   ├── classification.py    # Five-pattern TC scoring (SL/CR/EW/PTC/GY) and batch normalization
│   ├── pipeline.py          # Batch execution, SHA-256 checkpoint caching, and aggregation
│   └── cli.py               # TC classification CLI (meemd-tc)
├── examples/
│   ├── demo_tc_filtering_and_classification.py   # End-to-end filtering, classification, and plotting demo
│   ├── data/2023_06_KHANUN_case.npz              # Sample case: Typhoon KHANUN (2023) fields & track
│   └── outputs/                                  # Cached filtered output, classification JSON, and figures
├── pyproject.toml           # Package configuration and CLI entry points
└── requirements.txt         # Core dependencies
```

---

## Core Features & Decomposition Backends

### 1. CEEMD Adaptation & Dual EMD Backends

Building upon the open-source [`EMD-signal` (`PyEMD`)](https://github.com/laszukdawid/PyEMD) library, this project implements **Complementary Ensemble Empirical Mode Decomposition (CEEMD)**: each Gaussian white-noise realization is added in opposite-sign pairs ($x + n$ and $x - n$), and all `2 × pairs` decompositions are averaged to suppress mode mixing while guaranteeing exact signal reconstruction. Two-dimensional MEEMD applies 1D CEEMD sequentially along latitude and then longitude, grouping components into 2D spatial scales by the minimum directional index.

Two base EMD backends are provided (selectable via `Config(backend=...)` or `--backend`):

| Feature | `fixed_sift` (**Default, Recommended**) | `pyemd` (Original `PyEMD` Solver) |
|---|---|---|
| Base EMD Solver | Standalone fixed-sift tridiagonal cubic-spline solver | Public `PyEMD.EMD` API |
| Boundary Envelopes | Endpoints included and slope-constrained; not-a-knot cubic spline | Mirrored extrema (`nbsym=2`) cubic spline |
| Stopping & Columns | Fixed sifting iterations and requested IMF count (no early stop) | Stops early when extrema are exhausted; zero-fills missing IMFs (residual last) |
| Amplitude Scaling | Decomposes raw signal amplitude | Centers and divides by sample std before decomposition |
| Acceleration | **Numba multi-threaded JIT batching** (automatic SciPy fallback) | `ProcessPoolExecutor` multiprocessing |
| Intended Use | Paper methodology reproduction & fast large-batch spatial filtering | Direct comparison against standard `PyEMD` behavior |

### 2. Numba Multi-Threaded Acceleration (Strongly Recommended)

**Installing and enabling `numba` is strongly recommended for the default `fixed_sift` backend.** Filtering a `200×100` field with `pairs=200` involves tens of millions of 1D spline evaluations; Numba compiles the entire sifting and ensemble loop into native multi-threaded machine code with ~180× speedup while maintaining near-identical output (`r > 0.99994` vs. SciPy, bitwise deterministic across thread counts):

| Execution Mode (`200×100` grid, `pairs=200`) | Filtering / Field (`u` / `v` / `slp`) | Filtering Total (3 Fields) | Speedup |
|---|---:|---:|---:|
| Without Numba (SciPy + 28 processes) | `255–263 s` | `~778 s` (~13 min) | 1× |
| **With Numba (24-thread JIT batching)** | **`1.37–1.45 s`** (`~4.5 s` cold JIT) | **`~4.2 s`** (`~7.4 s` cold) | **~180×** |

### 3. Background Selection & TC Classification

- **Background Scale Selection (`select_background` / `scale_spectrum`)**: Supports explicit 1-based scale index summation (`indices`, e.g., `4,5,6` as used in the paper) or spectral long-wave energy thresholding via 2D FFT (`wavelength`).
- **TC Genesis Classification (`classify_case` / `normalize_scores`)**: Identifies and scores five large-scale flow patterns on filtered 850 hPa wind and sea-level pressure (SLP) fields—**SL** (Shear Line), **CR** (Confluence Region), **EW** (Easterly Wave), **PTC** (Pre-existing TC), and **GY** (Monsoon Gyre)—normalizing per pattern across the batch and assigning all-zero cases to type 6 (`UCF / unclassified`).
- **Batch Processing & Caching (`meemd-tc`)**: Supports single-case, single-year, and multi-year runs with SHA-256 checkpoint reuse and full-year / June–October aggregation.

---

## Full 1981–2023 Benchmark vs. the Paper's MATLAB Implementation

The original research computations in Tan et al. (2026) were carried out in **MATLAB**. This open-source repository is an independent Python refactoring:

- **Identical Classification Logic**: Given identical filtered background fields, the Python implementation reproduces MATLAB's raw SL, CR, EW, and GY scores to machine precision (`gy_scale=0.85`, corresponding to the filtered $V_{\min}=6.8\text{ m/s}$ threshold; PTC shows minor spline-boundary differences).
- **Highly Consistent Spatial Filtering**: Because Python (PCG64) and MATLAB use different default random-number streams and cubic-spline rounding, minor numerical differences occur and can occasionally flip rare near-tie or steep-shear-line boundary cases.

Full-dataset validation across all **1,101 western North Pacific TC genesis cases (1981–2023)** (`90–189.5°E`, `−5.5–44.0°N`, `pairs=200`, scales 4–6):

1. **Large-Scale Filtered Background Field Consistency (1,099 non-skipped cases)**

| Filtered Background Field (Scales 4–6) | Mean Pattern Corr. ($r$) | Min Corr. | Mean RMSE | Mean $\text{RMSE}/\sigma$ |
|---|---:|---:|---:|---:|
| **850 hPa Zonal Wind (`u`)** | `0.99973` | `0.99873` | `0.129 m/s` | `0.0226` |
| **850 hPa Meridional Wind (`v`)** | `0.99933` | `0.99660` | `0.115 m/s` | `0.0355` |
| **Sea-Level Pressure (`slp`)** | `0.99986` | `0.99882` | `0.074 hPa` | `0.0158` |

2. **TC Classification Agreement (`97.00%` full-year; `95.45%` JJASO peak season)**

| Dataset & Implementation | Cases | SL | CR | EW | PTC | GY | UCF |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1981–2023 All (MATLAB / Paper Table 1)** | 1101 | 610 (55.4%) | 215 (19.5%) | 117 (10.6%) | 54 (4.9%) | 55 (5.0%) | 50 (4.5%) |
| **1981–2023 All (Python Refactored)** | 1101 | 609 (55.3%) | 213 (19.3%) | 127 (11.5%) | 53 (4.8%) | 51 (4.6%) | 48 (4.4%) |
| **1981–2023 JJASO (MATLAB / Paper Table 1)** | 836 | 374 (44.7%) | 188 (22.5%) | 138 (16.5%) | 46 (5.5%) | 48 (5.7%) | 42 (5.0%) |
| **1981–2023 JJASO (Python Refactored)** | 836 | 377 (45.1%) | 183 (21.9%) | 145 (17.3%) | 46 (5.5%) | 45 (5.4%) | 40 (4.8%) |

---

## Environment Setup & Usage

### 1. Conda Environment Setup (Recommended)

Requires Python >= 3.10. Using `conda` is recommended to install scientific dependencies, `numba` acceleration, and optional plotting libraries:

```powershell
conda create -n meemd python=3.10 -y
conda activate meemd
conda install -c conda-forge numpy scipy h5py pyproj numba matplotlib cartopy -y
pip install -e ".[fast]"
```

> If plotting or Numba is not needed, `pip install -e .` installs core dependencies only (automatically falling back to SciPy).

### 2. Run the Bundled Typhoon Demo

A self-contained sample dataset for Typhoon KHANUN (2023) is included under `examples/data/`:

```powershell
python examples/demo_tc_filtering_and_classification.py --pairs 200 --workers 24
# Reuse cached filtered fields to re-render figures only:
python examples/demo_tc_filtering_and_classification.py --pairs 200 --reuse-cache
```

Sample outputs (`examples/outputs/`):

![MEEMD Filtering Comparison](examples/outputs/2023_06_KHANUN_filtering_comparison.png)
![TC Pattern Identification](examples/outputs/2023_06_KHANUN_classification.png)

### 3. General 2D Field Filtering (Python API / CLI)

Input arrays must have shape `(n_lon, n_lat)` with 1D regularly spaced coordinate arrays:

```python
from meemd_tc import Config, ScaleSelection, filter_field

result = filter_field(
    field, longitude, latitude,
    config=Config(pairs=200, backend="fixed_sift"),  # optional backend="pyemd"
    selection=ScaleSelection(mode="wavelength", min_wavelength_km=1000, min_long_energy_fraction=0.5),
    workers=16,
)
background = result["background"]
```

CLI (input `.npz` must contain `field`, `longitude`, and `latitude`):

```powershell
meemd-filter --input field.npz --output filtered.npz --min-wavelength-km 1000 --min-long-fraction 0.5 --pairs 200 --workers 16
# Or select explicit scale indices: --scales 4,5,6
```

**Available Filtering Options (`Config` / `ScaleSelection` / `filter_field` & CLI flags):**

| Python Parameter | CLI Flag | Default | Description |
|---|---|---|---|
| `Config(backend=...)` | `--backend` | `"fixed_sift"` | Base EMD backend: `"fixed_sift"` (default) or `"pyemd"` |
| `Config(pairs=...)` | `--pairs` | `200` | Number of opposite-sign white-noise pairs (`2 × pairs` total trials) |
| `Config(noise_std=...)` | `--noise-std` | `0.2` | Added noise std relative to each profile's sample std |
| `Config(sift_iterations=...)` | `--sift-iterations` | `10` | Sifting iterations per IMF |
| `Config(seed=...)` | `--seed` | `173` | Private PCG64 RNG seed (leaves global NumPy RNG unchanged) |
| `Config(latitude_imfs=..., longitude_imfs=...)` | `--latitude-imfs`, `--longitude-imfs` | `None` | Requested IMF counts per axis; defaults to `floor(log2(N)) - 1` |
| `filter_field(..., workers=...)` | `--workers` | `1` (`8` in `meemd-tc`) | Parallel threads (`fixed_sift` + Numba) or processes; 16–24 recommended |
| `ScaleSelection(mode="indices", indices=...)` | `--scales` | `(4, 5, 6)` | 1-based reconstructed scale indices summed into the background |
| `ScaleSelection(mode="wavelength", min_wavelength_km=..., min_long_energy_fraction=...)` | `--min-wavelength-km`, `--min-long-fraction` | `None`, `0.5` | Spectral cutoff wavelength (km) and minimum long-wave energy fraction |

### 4. Batch TC Classification (`meemd-tc`)

Both 850 hPa wind (`u`, `v`) and SLP (`msl`) are averaged over **72 h and 66 h prior to genesis**; IBTrACS pre-existing TC candidates are sampled at **69 h prior to genesis**:

```powershell
# Single case or multi-year batch (omit --case-index for a full year; add --end-year for a range)
meemd-tc --tc-root E:\TC_data --ibtracs D:\data\IBTrACS.WP.v04r01.nc `
  --genesis-root D:\data\genesis --output .\outputs `
  --start-year 2023 --case-index 6 --pairs 200 --workers 16 --aggregate

# Aggregate existing completed cases only
meemd-tc --output .\outputs --aggregate-only
```

Use `--lon-min`, `--lon-max`, `--lat-min`, `--lat-max`, and `--stride` to adjust the domain/resolution, and `--scales` or `--min-wavelength-km` to configure background scale selection.

---

## Notes & Limitations

- **Grid & Input Requirements**: Fields must be finite real arrays (no `NaN`, `Inf`, or complex values) on 1D regularly spaced longitude/latitude grids with at least **4 points per axis**. Non-uniform grids and discontinuous longitude wraps (e.g., `180°` to `-180°`) are not supported directly; convert coordinates to monotonic spacing first.
- **Scale Indices & Wavelength Mode**: Reconstructed scale numbers depend on grid dimensions and resolution, so identical scale indices do not correspond to identical physical wavelengths across different grids. `wavelength` mode uses a finite-domain 2D FFT with mean-latitude spacing approximation; inspect `scale_spectrum` in the output to validate thresholds.
- **Classifier Grid Assumptions**: `meemd-tc` scoring assumes **increasing longitude, decreasing latitude, and equal lon/lat degree spacing**, with sufficient spatial extent to enclose synoptic features and PTC paths.
- **Caching & Aggregation Guards**: Changing only scale selection reuses saved decompositions automatically; changing grid bounds, stride, or decomposition parameters requires a separate output directory. Aggregation rejects directories mixing incompatible configurations.
- **Data & Licensing**: Aside from the bundled single-case example, reanalysis and IBTrACS datasets are not distributed with this package. `PyEMD-LICENSE.txt` is included for the `EMD-signal` dependency.

---

## Citation

If you use this codebase or methodology in your research, please cite:

```bibtex
@article{Tan2026MEEMD,
  author  = {Tan, Jin-Lin and Liu, Yan and Wu, Shenglan and Qiu, Xin},
  title   = {Reexamine the Large-Scale Flow Pattern Associated With Tropical Cyclogenesis Using Multi-Dimensional Ensemble Empirical Mode Decomposition},
  journal = {Journal of Geophysical Research: Atmospheres},
  volume  = {131},
  pages   = {e2026JD046551},
  year    = {2026},
  doi     = {10.1029/2026JD046551}
}
```
