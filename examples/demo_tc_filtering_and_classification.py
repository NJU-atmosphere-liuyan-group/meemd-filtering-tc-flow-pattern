"""端到端演示脚本：MEEMD 二维空间滤波、大尺度流型绘制与台风生成分类识别。

默认读取项目自带的 2023 年台风 KHANUN（卡努）空间场个例数据
(`examples/data/2023_06_KHANUN_case.npz`)，依次演示：
1. 使用 `meemd_tc.filter_field` 对 850 hPa 风场 (u, v) 与海平面气压 (SLP) 做 MEEMD 滤波；
2. 使用 `meemd_tc.classify_case` 在滤波后的大尺度背景场上识别五类生成流型并评分；
3. 绘制两张图像：
   - 滤波前原场 vs 滤波后大尺度背景场的 850 hPa 风场矢量与 SLP 填色对比图；
   - 大尺度流型叠加台风分类特征与五类得分的识别结果图。

运行示例：
    python examples/demo_tc_filtering_and_classification.py
    python examples/demo_tc_filtering_and_classification.py --pairs 200 --workers 8
    python examples/demo_tc_filtering_and_classification.py --reuse-cache
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np

# 允许直接从源码仓库根目录运行而无需先 pip install
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meemd_tc import Config, ScaleSelection, classify_case, filter_field
from meemd_tc.classification import TYPES

TYPE_LABELS = {
    "SL": "SL (切变线)",
    "CR": "CR (汇合区)",
    "EW": "EW (东风波)",
    "PTC": "PTC (已有气旋)",
    "GY": "GY (季风涡旋)",
}
TYPE_COLORS = {
    "SL": "#1565C0",
    "CR": "#E69F00",
    "EW": "#2E7D32",
    "PTC": "#C2185B",
    "GY": "#212121",
}


def configure_fonts() -> None:
    """Configure clean sans-serif fonts for publication-style English figures."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False


def load_case(case_path: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    """加载自包含台风个例 `.npz` 文件。"""
    with np.load(case_path) as data:
        fields = {
            "u": data["u"].astype(np.float64),
            "v": data["v"].astype(np.float64),
            "slp": data["slp"].astype(np.float64),
        }
        lon = data["longitude"].astype(np.float64)
        lat = data["latitude"].astype(np.float64)
        meta = json.loads(str(data["case_json"]))
    return fields, lon, lat, meta


def run_filtering(
    fields: dict[str, np.ndarray],
    lon: np.ndarray,
    lat: np.ndarray,
    config: Config,
    selection: ScaleSelection,
    workers: int,
    cache_path: Path,
    reuse_cache: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    """对 u、v、slp 依次执行 MEEMD 空间滤波，支持缓存复用。"""
    if reuse_cache and cache_path.exists():
        with np.load(cache_path) as saved:
            backgrounds = {k: saved[f"{k}_bg"].copy() for k in ("u", "v", "slp")}
            summary = json.loads(str(saved["summary_json"]))
        print(f"[缓存] 已复用滤波结果: {cache_path}")
        return backgrounds, summary

    backgrounds: dict[str, np.ndarray] = {}
    summary: dict[str, dict] = {}
    for name in ("u", "v", "slp"):
        t0 = perf_counter()
        result = filter_field(
            fields[name],
            lon,
            lat,
            config=config,
            selection=selection,
            workers=workers,
        )
        elapsed = perf_counter() - t0
        backgrounds[name] = result["background"]
        summary[name] = {
            "elapsed_seconds": round(elapsed, 2),
            "requested_imfs": result["decomposition"]["requested_imfs"],
            "max_reconstruction_error": result["decomposition"]["max_reconstruction_error"],
            "selected_scales": result["selection"]["selected_scales"],
            "available_scales": result["selection"]["available_scales"],
        }
        print(
            f"[滤波] {name.upper():3s} 完成 ({elapsed:.1f}s) | "
            f"选用尺度: {result['selection']['selected_scales']}/"
            f"{result['selection']['available_scales']} | "
            f"重建最大误差: {result['decomposition']['max_reconstruction_error']:.2e}",
            flush=True,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        u_bg=backgrounds["u"],
        v_bg=backgrounds["v"],
        slp_bg=backgrounds["slp"],
        longitude=lon,
        latitude=lat,
        summary_json=json.dumps(summary, ensure_ascii=False),
    )
    return backgrounds, summary


def add_coastlines(ax) -> None:
    """绘制海岸线：优先使用 Cartopy 内置 GSHHS 或 Natural Earth，缺失时静默跳过。"""
    try:
        import cartopy
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        from cartopy.io.shapereader import Reader
    except Exception:
        return

    # 优先使用 Cartopy 随包附带的离线 GSHHS 海岸线，确保离线与沙盒环境均可稳定绘制
    bundled = Path(cartopy.__file__).parent / "data" / "shapefiles" / "gshhs" / "c" / "GSHHS_c_L1.shp"
    if bundled.exists():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            geoms = list(Reader(str(bundled)).geometries())
        ax.add_geometries(
            geoms,
            crs=ccrs.PlateCarree(),
            facecolor="none",
            edgecolor="#3A3A3A",
            linewidth=0.95,
            zorder=4,
        )
        return

    try:
        ax.add_feature(
            cfeature.COASTLINE.with_scale("50m"),
            edgecolor="#4A4A4A",
            linewidth=0.9,
            zorder=4,
        )
    except Exception:
        pass


def create_map_axis(fig, pos, central_longitude: float = 140.0):
    """创建地理坐标轴（设置中心经度避免跨 180° 经线折返）。"""
    try:
        import cartopy.crs as ccrs

        ax = fig.add_subplot(pos, projection=ccrs.PlateCarree(central_longitude=central_longitude))
        return ax, True
    except Exception:
        ax = fig.add_subplot(pos)
        return ax, False


def _format_lon(val: float) -> str:
    lon = ((val + 180.0) % 360.0) - 180.0
    if abs(lon - 180.0) < 1e-6 or abs(lon + 180.0) < 1e-6:
        return "180°"
    if abs(lon) < 1e-6:
        return "0°"
    return f"{int(round(lon))}°E" if lon > 0 else f"{int(round(abs(lon)))}°W"


def format_map_axis(ax, lon: np.ndarray, lat: np.ndarray, use_cartopy: bool) -> None:
    """统一设置西北太平洋经纬度范围、刻度和网格线。"""
    lon_min, lon_max = float(lon.min()), float(lon.max())
    lat_min, lat_max = float(lat.min()), float(lat.max())
    xticks = np.arange(100, 181, 20)
    yticks = np.arange(0, 41, 10)

    if use_cartopy:
        import cartopy.crs as ccrs

        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        add_coastlines(ax)
        ax.set_xticks(xticks, crs=ccrs.PlateCarree())
        ax.set_yticks(yticks, crs=ccrs.PlateCarree())
    else:
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)

    ax.set_xticklabels([_format_lon(x) for x in xticks], fontsize=10)
    ax.set_yticklabels(
        [f"{int(y)}°N" if y > 0 else ("0°" if y == 0 else f"{abs(int(y))}°S") for y in yticks],
        fontsize=10,
    )
    ax.grid(color="#666666", linestyle=":", linewidth=0.55, alpha=0.5)
    ax.tick_params(direction="in", top=True, right=True)


def draw_slp_and_wind(
    ax,
    lon: np.ndarray,
    lat: np.ndarray,
    u_field: np.ndarray,
    v_field: np.ndarray,
    slp_pa: np.ndarray,
    use_cartopy: bool,
    levels: np.ndarray,
    quiver_step: int = 5,
    quiver_scale: float = 210.0,
    show_quiverkey: bool = True,
):
    """在指定坐标轴绘制 SLP 填色图（hPa）与 850 hPa 风场矢量。"""
    # 输入数组为 (lon, lat)，绘图网格 (lat, lon) 需转置
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    u_plot = u_field.T
    v_plot = v_field.T
    slp_hpa = slp_pa.T / 100.0

    kwargs = {}
    if use_cartopy:
        import cartopy.crs as ccrs

        kwargs["transform"] = ccrs.PlateCarree()

    cf = ax.contourf(
        lon_2d,
        lat_2d,
        slp_hpa,
        levels=levels,
        cmap="RdBu_r",
        extend="both",
        zorder=1,
        **kwargs,
    )
    cs = ax.contour(
        lon_2d,
        lat_2d,
        slp_hpa,
        levels=np.arange(996, 1025, 4),
        colors="#555555",
        linewidths=0.55,
        alpha=0.65,
        zorder=2,
        **kwargs,
    )
    ax.clabel(cs, inline=True, fontsize=8, fmt="%d", inline_spacing=4)

    sl = (slice(None, None, quiver_step), slice(None, None, quiver_step))
    q = ax.quiver(
        lon_2d[sl],
        lat_2d[sl],
        u_plot[sl],
        v_plot[sl],
        color="#1A1A1A",
        scale=quiver_scale,
        width=0.0020,
        headwidth=3.6,
        headlength=4.5,
        headaxislength=4.0,
        zorder=5,
        **kwargs,
    )
    if show_quiverkey:
        ax.quiverkey(
            q,
            X=0.91,
            Y=1.045,
            U=10,
            label="10 m/s",
            labelpos="E",
            coordinates="axes",
            fontproperties={"size": 10},
        )
    return cf


def plot_filtering_comparison(
    raw_fields: dict[str, np.ndarray],
    bg_fields: dict[str, np.ndarray],
    lon: np.ndarray,
    lat: np.ndarray,
    meta: dict,
    selected_scales: list[int],
    config: Config,
    out_path: Path,
) -> None:
    """绘制图 1：滤波前原场 vs 滤波后大尺度背景场对比图。"""
    fig = plt.figure(figsize=(11.5, 9.4), dpi=180, facecolor="white")
    gs = GridSpec(2, 2, width_ratios=[1.0, 0.032], height_ratios=[1, 1], wspace=0.04, hspace=0.26)
    levels = np.arange(994, 1027, 2)
    scale_text = ",".join(str(s) for s in selected_scales)
    gen_lon, gen_lat = meta["gen_lon"], meta["gen_lat"]

    panels = [
        (
            gs[0, 0],
            raw_fields,
            f"(a) Raw Field — {meta['name']} ({meta['time'][:16].replace('T', ' ')} UTC)",
        ),
        (
            gs[1, 0],
            bg_fields,
            f"(b) MEEMD Large-Scale Background (Scales {scale_text}, pairs={config.pairs})",
        ),
    ]

    last_cf = None
    for grid_pos, fld, title in panels:
        ax, use_cartopy = create_map_axis(fig, grid_pos, central_longitude=float(np.mean(lon)))
        last_cf = draw_slp_and_wind(
            ax,
            lon,
            lat,
            fld["u"],
            fld["v"],
            fld["slp"],
            use_cartopy=use_cartopy,
            levels=levels,
            quiver_step=6,
            quiver_scale=240.0,
            show_quiverkey=True,
        )
        format_map_axis(ax, lon, lat, use_cartopy)
        plot_kwargs = {}
        if use_cartopy:
            import cartopy.crs as ccrs

            plot_kwargs["transform"] = ccrs.PlateCarree()
        ax.scatter(
            [gen_lon],
            [gen_lat],
            marker="*",
            s=230,
            color="#D32F2F",
            edgecolor="white",
            linewidth=1.0,
            zorder=8,
            label=f"TC Genesis ({gen_lon:.1f}°E, {gen_lat:.1f}°N)",
            **plot_kwargs,
        )
        ax.legend(loc="upper right", fontsize=9.5, framealpha=0.92)
        ax.set_title(title, loc="left", fontsize=12.0, fontweight="bold", pad=10)

    cax = fig.add_subplot(gs[:, 1])
    cbar = fig.colorbar(last_cf, cax=cax)
    cbar.set_label("Sea-Level Pressure (hPa)", fontsize=11)
    cbar.ax.tick_params(labelsize=9.5)

    fig.suptitle(
        f"Typhoon {meta['name']} ({meta['year']}): MEEMD Spatial Filtering (850 hPa Wind & SLP)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.06, right=0.91, top=0.90, bottom=0.05)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[出图] 滤波对比图已保存: {out_path}")


def plot_classification_result(
    bg_fields: dict[str, np.ndarray],
    lon: np.ndarray,
    lat: np.ndarray,
    meta: dict,
    classified: dict,
    selected_scales: list[int],
    out_path: Path,
) -> None:
    """绘制图 2：大尺度流型背景场叠加台风分类识别特征（仅展示识别结果，不含评分）。"""
    fig = plt.figure(figsize=(11.8, 5.6), dpi=180, facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.0, 0.032], wspace=0.04)

    ax_map, use_cartopy = create_map_axis(fig, gs[0, 0], central_longitude=float(np.mean(lon)))
    levels = np.arange(994, 1027, 2)
    cf = draw_slp_and_wind(
        ax_map,
        lon,
        lat,
        bg_fields["u"],
        bg_fields["v"],
        bg_fields["slp"],
        use_cartopy=use_cartopy,
        levels=levels,
        quiver_step=6,
        quiver_scale=240.0,
        show_quiverkey=True,
    )
    format_map_axis(ax_map, lon, lat, use_cartopy)

    plot_kwargs = {}
    if use_cartopy:
        import cartopy.crs as ccrs

        plot_kwargs["transform"] = ccrs.PlateCarree()

    features = classified["features"]
    gen_lon, gen_lat = meta["gen_lon"], meta["gen_lat"]
    legend_handles = []
    detected_names = []

    # 1. SL 切变线
    sl_pts = np.asarray(features["SL"]["points"], dtype=float)
    if sl_pts.size and features["SL"]["score"] > 0:
        ax_map.plot(
            sl_pts[:, 0],
            sl_pts[:, 1],
            color=TYPE_COLORS["SL"],
            linewidth=2.8,
            marker="o",
            markersize=4.5,
            zorder=7,
            **plot_kwargs,
        )
        legend_handles.append(
            Line2D([0], [0], color=TYPE_COLORS["SL"], lw=2.8, marker="o", ms=5, label="SL (Shear Line)")
        )
        detected_names.append("SL")

    # 2. CR 汇合区
    cr_pts = np.asarray(features["CR"]["points"], dtype=float)
    if cr_pts.size and features["CR"]["score"] > 0:
        ax_map.plot(
            cr_pts[:, 0],
            cr_pts[:, 1],
            color=TYPE_COLORS["CR"],
            linewidth=2.8,
            marker="D",
            markersize=4.5,
            zorder=7,
            **plot_kwargs,
        )
        legend_handles.append(
            Line2D([0], [0], color=TYPE_COLORS["CR"], lw=2.8, marker="D", ms=5, label="CR (Confluence Region)")
        )
        detected_names.append("CR")

    # 3. EW 东风波
    ew_pts = np.asarray(features["EW"]["points"], dtype=float)
    if ew_pts.size and features["EW"]["score"] > 0:
        ax_map.scatter(
            ew_pts[:, 0],
            ew_pts[:, 1],
            color=TYPE_COLORS["EW"],
            marker="s",
            s=28,
            alpha=0.75,
            zorder=7,
            **plot_kwargs,
        )
        if features["EW"].get("endpoint") is not None:
            ep = features["EW"]["endpoint"]
            ax_map.scatter(
                [ep[0]],
                [ep[1]],
                color=TYPE_COLORS["EW"],
                edgecolor="white",
                marker="s",
                s=110,
                zorder=8,
                **plot_kwargs,
            )
        legend_handles.append(
            Line2D([0], [0], color="none", marker="s", mfc=TYPE_COLORS["EW"], mec="white", ms=8, label="EW (Easterly Wave)")
        )
        detected_names.append("EW")

    # 4. PTC 已有热带气旋及其路径连线
    ptc_pts = np.asarray(features["PTC"]["points"], dtype=float)
    if ptc_pts.size and features["PTC"]["score"] > 0:
        px, py = ptc_pts[0, 0], ptc_pts[0, 1]
        ax_map.plot(
            [gen_lon, px],
            [gen_lat, py],
            color=TYPE_COLORS["PTC"],
            linestyle="--",
            linewidth=1.8,
            zorder=7,
            **plot_kwargs,
        )
        ax_map.scatter(
            [px],
            [py],
            color=TYPE_COLORS["PTC"],
            edgecolor="white",
            linewidth=0.9,
            marker="*",
            s=240,
            zorder=9,
            **plot_kwargs,
        )
        legend_handles.append(
            Line2D([0], [0], color=TYPE_COLORS["PTC"], ls="--", lw=1.8, marker="*", ms=11, label="PTC (Pre-existing TC)")
        )
        detected_names.append("PTC")

    # 5. GY 季风涡旋中心
    gy_pts = np.asarray(features["GY"]["points"], dtype=float)
    if gy_pts.size and features["GY"]["score"] > 0:
        gx, gy = gy_pts[0, 0], gy_pts[0, 1]
        ax_map.scatter(
            [gx],
            [gy],
            color=TYPE_COLORS["GY"],
            edgecolor="white",
            linewidth=0.9,
            marker="^",
            s=160,
            zorder=9,
            **plot_kwargs,
        )
        legend_handles.append(
            Line2D([0], [0], color="none", marker="^", mfc=TYPE_COLORS["GY"], mec="white", ms=9, label="GY (Monsoon Gyre Center)")
        )
        detected_names.append("GY")

    # 台风生成点（置于最顶层）
    ax_map.scatter(
        [gen_lon],
        [gen_lat],
        color="#D32F2F",
        edgecolor="white",
        linewidth=1.0,
        marker="*",
        s=280,
        zorder=10,
        **plot_kwargs,
    )
    legend_handles.insert(
        0,
        Line2D(
            [0],
            [0],
            color="none",
            marker="*",
            mfc="#D32F2F",
            mec="white",
            ms=12,
            label=f"Genesis: {meta['name']} ({gen_lon:.1f}°E, {gen_lat:.1f}°N)",
        ),
    )

    ax_map.legend(handles=legend_handles, loc="upper left", fontsize=9.0, framealpha=0.93, ncol=2)
    scale_text = ",".join(str(s) for s in selected_scales)
    detected_text = " / ".join(detected_names) if detected_names else "None"
    ax_map.set_title(
        f"{meta['name']} ({meta['time'][:16].replace('T', ' ')} UTC) — Identified Patterns (Scales {scale_text}: {detected_text})",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        pad=11,
    )

    cax = fig.add_subplot(gs[0, 1])
    cbar = fig.colorbar(cf, cax=cax)
    cbar.set_label("Filtered Large-Scale SLP (hPa)", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9.5)

    fig.subplots_adjust(left=0.06, right=0.91, top=0.88, bottom=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[出图] 台风分类识别图已保存: {out_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MEEMD 空间滤波与台风分类可视化演示")
    parser.add_argument(
        "--case",
        type=Path,
        default=REPO_ROOT / "examples" / "data" / "2023_06_KHANUN_case.npz",
        help="个例空间场 .npz 路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "examples" / "outputs",
        help="输出目录（保存滤波缓存、分类 JSON 与图像）",
    )
    parser.add_argument("--pairs", type=int, default=200, help="CEEMD 配对噪声组数（默认 200）")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(24, os.cpu_count() or 8),
        help="并行进程数（默认自动取不超过 24 的可用核心数）",
    )
    parser.add_argument("--backend", choices=("fixed_sift", "pyemd"), default="fixed_sift")
    scale_group = parser.add_mutually_exclusive_group()
    scale_group.add_argument("--scales", default="4,5,6", help="1-based 尺度编号，默认 4,5,6")
    scale_group.add_argument("--min-wavelength-km", type=float, help="按物理波长阈值自动选尺度")
    parser.add_argument("--min-long-fraction", type=float, default=0.5)
    parser.add_argument("--reuse-cache", action="store_true", help="若已有滤波缓存则直接复用并重绘")
    args = parser.parse_args(argv)

    configure_fonts()

    # 1. 加载个例空间场与元信息
    raw_fields, lon, lat, meta = load_case(args.case)
    print(
        f"[加载] 台风 {meta['name']} ({meta['time'][:16].replace('T', ' ')} UTC) | "
        f"生成点: ({meta['gen_lon']:.1f}°E, {meta['gen_lat']:.1f}°N) | "
        f"网格: {raw_fields['u'].shape} ({lon[0]}–{lon[-1]}°E, {lat[0]}–{lat[-1]}°N)"
    )

    # 2. 配置并执行 MEEMD 空间滤波
    config = Config(pairs=args.pairs, backend=args.backend)
    if args.min_wavelength_km is not None:
        selection = ScaleSelection(
            mode="wavelength",
            min_wavelength_km=args.min_wavelength_km,
            min_long_energy_fraction=args.min_long_fraction,
        )
    else:
        indices = tuple(int(item.strip()) for item in args.scales.split(","))
        selection = ScaleSelection(mode="indices", indices=indices)

    stem = f"{meta['year']}_{meta['case_index']:02d}_{meta['name']}"
    cache_path = args.output_dir / f"{stem}_filtered_p{args.pairs}_{args.backend}.npz"
    bg_fields, filter_summary = run_filtering(
        raw_fields,
        lon,
        lat,
        config=config,
        selection=selection,
        workers=args.workers,
        cache_path=cache_path,
        reuse_cache=args.reuse_cache,
    )

    # 3. 执行台风生成环流型分类（注意 classify_case 接收 lat x lon 转置数组）
    classified = classify_case(
        bg_fields["u"].T,
        bg_fields["v"].T,
        bg_fields["slp"].T,
        lon,
        lat,
        meta["gen_lon"],
        meta["gen_lat"],
        track=meta.get("track", []),
    )

    raw_scores = np.asarray(classified["scores"], dtype=float)
    ref_maxima = np.asarray(meta["reference_score_maxima"], dtype=float)
    norm_scores = np.divide(raw_scores, ref_maxima, out=np.zeros_like(raw_scores), where=ref_maxima > 0)
    dominant_type = int(np.argmax(norm_scores)) + 1 if norm_scores.max() > 0 else 6

    print("[分类] 五类得分明细：")
    for idx, t in enumerate(TYPES):
        dist = classified["features"][t].get("distance_km")
        dist_msg = f" (距生成点 {dist:.1f} km)" if dist is not None else ""
        print(f"  - {t:3s}: raw = {raw_scores[idx]:10.4g} | ref_norm = {norm_scores[idx]:.4f}{dist_msg}")
    print(f"[结论] 主导环流型: Type {dominant_type} ({TYPES[dominant_type - 1] if dominant_type <= 5 else 'unclassified'})")

    result_json = args.output_dir / f"{stem}_classification.json"
    result_json.parent.mkdir(parents=True, exist_ok=True)
    result_json.write_text(
        json.dumps(
            {
                "case": meta,
                "filtering": filter_summary,
                "raw_scores": dict(zip(TYPES, classified["scores"])),
                "reference_normalized_scores": dict(zip(TYPES, norm_scores.tolist())),
                "dominant_type": dominant_type,
                "dominant_label": TYPES[dominant_type - 1] if dominant_type <= 5 else "unclassified",
                "features": classified["features"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[保存] 分类结果 JSON: {result_json}")

    # 4. 绘制两张可视化图像
    selected_scales = filter_summary["u"]["selected_scales"]
    plot_filtering_comparison(
        raw_fields,
        bg_fields,
        lon,
        lat,
        meta,
        selected_scales=selected_scales,
        config=config,
        out_path=args.output_dir / f"{stem}_filtering_comparison.png",
    )
    plot_classification_result(
        bg_fields,
        lon,
        lat,
        meta,
        classified=classified,
        selected_scales=selected_scales,
        out_path=args.output_dir / f"{stem}_classification.png",
    )


if __name__ == "__main__":
    main()
