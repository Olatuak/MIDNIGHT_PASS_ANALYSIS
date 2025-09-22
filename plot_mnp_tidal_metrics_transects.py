#!/usr/bin/env python3
"""
Compare transect metrics between two simulations.

For each cycle (up to min cycles across both sims) and each transect in an
Excel file, creates a 2x2 panel with distance-vs-value profiles comparing:
  - z_range
  - ovel_amp
  - masym
  - flow_speed (computed from flow_u, flow_v)

Additionally computes the mean profile across all compared cycles for each
metric and saves a 'mean_profiles.png' for each transect.

Outputs per transect:
  compare_transects/transect_<idx>/frame_<cycle:03d>.png
  compare_transects/transect_<idx>/mean_profiles.png
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import cartopy.crs as ccrs
from cartopy.io.img_tiles import OSM


# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
metrics_file_A = "./tidal_metrics/tidal_metrics_zoom.nc"      # ← Sim A (Pre)
metrics_file_B = "./tidal_metrics_post2/tidal_metrics_zoom.nc"  # ← Sim B (Post)

transect_path  = "little_sarasota_transect.xlsx"   # Excel with Latitude/Longitude
out_root       = "compare_transects"

# Manual y-limits (set to None for auto)
manual_limits = {
    "z_range":    (0.0, 0.4),
    "ovel_amp":   (0.0, 0.15),
    "masym":      (-2.0, 2.0),
    "flow_speed": (0.0, 0.0075),
}

# Plot style / labels
SIM_A_LABEL = "Without Pass"
SIM_B_LABEL = "With Pass"
SIM_A_COLOR  = "steelblue"
SIM_B_COLOR  = "tomato"
MEAN_A_COLOR = SIM_A_COLOR     # keep identical to avoid confusion
MEAN_B_COLOR = SIM_B_COLOR
ALPHA_SIGMA  = 0.15
LINEWIDTH    = 2.2

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def save_transect_cartopy_map(tr, out_png, lon_grid=None, lat_grid=None, title=None, step_km=2.5):
    """
    Save a Cartopy map showing the transect, end points, and distance ticks every `step_km`.
    If lon_grid/lat_grid are provided (2D arrays), the map uses that extent; otherwise it pads.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    import cartopy.crs as ccrs
    from cartopy.io.img_tiles import OSM

    # --- helpers ---
    def haversine_m(lat1, lon1, lat2, lon2):
        R = 6371000.0
        lat1 = np.radians(lat1); lon1 = np.radians(lon1)
        lat2 = np.radians(lat2); lon2 = np.radians(lon2)
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
        return 2*R*np.arcsin(np.sqrt(a))

    def cumulative_dist_m(lats, lons):
        s = np.zeros(len(lats), dtype=float)
        for i in range(1, len(lats)):
            s[i] = s[i-1] + haversine_m(lats[i-1], lons[i-1], lats[i], lons[i])
        return s  # meters

    def interp_point_along_polyline(lats, lons, s, d):
        """Return (lat, lon) at distance d (meters) along the polyline."""
        if d <= 0:  return lats[0], lons[0]
        if d >= s[-1]: return lats[-1], lons[-1]
        k = np.searchsorted(s, d) - 1
        k = max(0, min(k, len(s)-2))
        frac = (d - s[k]) / (s[k+1] - s[k])
        lat = lats[k]*(1-frac) + lats[k+1]*frac
        lon = lons[k]*(1-frac) + lons[k+1]*frac
        return lat, lon

    # --- base map ---
    tiler = OSM()
    proj  = tiler.crs
    fig   = plt.figure(figsize=(7.5, 6))
    ax    = plt.axes(projection=proj)
    ax.add_image(tiler, 12)

    # choose extent
    if (lon_grid is not None) and (lat_grid is not None):
        xmin, xmax = float(np.nanmin(lon_grid)), float(np.nanmax(lon_grid))
        ymin, ymax = float(np.nanmin(lat_grid)-0.01), float(np.nanmax(lat_grid))
    else:
        xmin, xmax = float(np.nanmin(tr["lon"])), float(np.nanmax(tr["lon"]))
        ymin, ymax = float(np.nanmin(tr["lat"])), float(np.nanmax(tr["lat"]))
        dx = max(1e-3, 0.05 * (xmax - xmin))
        dy = max(1e-3, 0.05 * (ymax - ymin))
        xmin, xmax = xmin - dx, xmax + dx
        ymin, ymax = ymin - dy, ymax + dy
    ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())

    # draw transect (dashed)
    ax.plot(tr["lon"], tr["lat"],
            transform=ccrs.PlateCarree(),
            color="black", lw=1.5, alpha=0.95,
            ls="--", dash_capstyle="round", zorder=5)

    # end markers
    ax.scatter([tr["lon"][0], tr["lon"][-1]],
               [tr["lat"][0], tr["lat"][-1]],
               transform=ccrs.PlateCarree(),
               s=40, c=["red", "red"], edgecolors="black", linewidths=0.6, zorder=6)

    # distances along transect
    s = cumulative_dist_m(np.asarray(tr["lat"]), np.asarray(tr["lon"]))  # meters
    total_km = s[-1] / 1000.0

    # start/end labels
    ax.text(tr["lon"][0], tr["lat"][0], f"start: 0.0 km",
            transform=ccrs.PlateCarree(),
            fontsize=9, color="red", weight="bold", zorder=7,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    ax.text(tr["lon"][-1], tr["lat"][-1], f"end: {total_km:.1f} km",
            transform=ccrs.PlateCarree(),
            fontsize=9, color="red", weight="bold", zorder=7,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")])

    # tick markers every step_km
    step_m = float(step_km) * 1000.0
    if step_m > 0 and s[-1] >= step_m:
        ticks_m = np.arange(step_m, s[-1], step_m)  # exclude 0 and end
        for d in ticks_m:
            tlat, tlon = interp_point_along_polyline(np.asarray(tr["lat"]), np.asarray(tr["lon"]), s, d)
            # dot
            ax.scatter([tlon], [tlat], transform=ccrs.PlateCarree(),
                       s=18, c="black", edgecolors="white", linewidths=0.4, zorder=7)
            # label (slight offset)
            ax.annotate(f"{d/1000.0:.1f} km",
                        xy=(tlon, tlat), xycoords=ccrs.PlateCarree(),
                        xytext=(5, 5), textcoords="offset points",
                        fontsize=8, color="black", zorder=8,
                        bbox=dict(facecolor="white", edgecolor="0.7", boxstyle="round,pad=0.15"))

    # gridlines with labels
    gl = ax.gridlines(draw_labels=True, linestyle="--", linewidth=0.5, color="white", alpha=0.7)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 9}
    gl.ylabel_style = {"size": 9}

    if title:
        ax.set_title(title, fontsize=12)

    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance (deg) → meters."""
    R = 6371000.0
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    return 2*R*np.arcsin(np.sqrt(a))

def cumulative_dist_m(lat, lon):
    """Cumulative distance along a polyline of lat/lon points (meters)."""
    if len(lat) < 2:
        return np.array([0.0])
    ds = [0.0]
    for i in range(1, len(lat)):
        ds.append(haversine_m(lat[i-1], lon[i-1], lat[i], lon[i]))
    return np.cumsum(ds)

def build_kdtree(lon2d, lat2d):
    P = np.column_stack([lon2d.ravel(), lat2d.ravel()])
    return cKDTree(P)

def sample_field_nearest(field2d, lon2d, lat2d, tree, lons, lats):
    """Nearest-neighbor sampling of a 2D field at lon/lat points."""
    q = np.column_stack([lons, lats])
    _, idx = tree.query(q, k=1)
    ny, nx = lon2d.shape
    jj = idx % nx
    ii = idx // nx
    vals = field2d[ii, jj]
    return vals

def find_lat_lon_cols(df):
    cols = {c.lower(): c for c in df.columns}
    lat_col = next((cols[k] for k in cols if k.startswith("lat") or "latitude" in k), None)
    lon_col = next((cols[k] for k in cols if k.startswith("lon") or "longitude" in k), None)
    return lat_col, lon_col

def load_transects_from_excel(path):
    """
    Excel loaders:
      - single sheet with Latitude/Longitude → one transect
      - sheet with Latitude/Longitude and 'Transect' column → multiple transects
      - multiple sheets, each with Latitude/Longitude → each is a transect
    Returns list of dicts: [{'lon': array, 'lat': array, 'name': 'Transect N'}, ...]
    """
    transects = []
    xls = pd.ExcelFile(path)
    for sheet in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet)
        if df.empty:
            continue
        lat_col, lon_col = find_lat_lon_cols(df)
        if lat_col is None or lon_col is None:
            continue
        df = df[[lon_col, lat_col] + [c for c in df.columns if c.lower() == "transect"]].dropna()
        tcol = next((c for c in df.columns if c.lower() == "transect"), None)
        if tcol:
            for tname, g in df.groupby(tcol):
                transects.append({
                    "lon": g[lon_col].to_numpy(),
                    "lat": g[lat_col].to_numpy(),
                    "name": str(tname),
                })
        else:
            transects.append({
                "lon": df[lon_col].to_numpy(),
                "lat": df[lat_col].to_numpy(),
                "name": sheet,
            })
    if len(transects) == 1 and transects[0]["name"] in (None, "Sheet1"):
        transects[0]["name"] = "Transect 1"
    return transects

def load_metrics_bundle(path):
    """
    Open a metrics file and return a dict:
      {
        'ds': xarray.Dataset,
        'lon': 2D array,
        'lat': 2D array,
        'ncycles': int,
        'has_flow': bool
      }
    """
    ds = xr.open_dataset(path)
    lon = ds["lon_rho"].values
    lat = ds["lat_rho"].values

    for req in ["z_range", "ovel_amp", "masym"]:
        if req not in ds:
            raise ValueError(f"Missing variable '{req}' in {path}")

    has_flow = ("flow_u" in ds) and ("flow_v" in ds)
    ncycles = int(ds["z_range"].sizes.get("cycle", ds["z_range"].shape[0]))

    return {"ds": ds, "lon": lon, "lat": lat, "ncycles": ncycles, "has_flow": has_flow}

def compute_flow_speed(ds, k):
    """Compute sqrt(u^2+v^2) for cycle k. Expect dims (cycle, eta, xi)."""
    u = ds["flow_u"].isel(cycle=k).values
    v = ds["flow_v"].isel(cycle=k).values
    return np.sqrt(u*u + v*v)

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(out_root, exist_ok=True)

    # Load simulations
    simA = load_metrics_bundle(metrics_file_A)
    simB = load_metrics_bundle(metrics_file_B)

    # Cycle count to compare
    ncy = min(simA["ncycles"], simB["ncycles"])
    print(f"Comparing {ncy} cycles (A={simA['ncycles']}, B={simB['ncycles']}).")

    # KD-trees (grids may differ)
    treeA = build_kdtree(simA["lon"], simA["lat"])
    treeB = build_kdtree(simB["lon"], simB["lat"])

    # Load transects
    transects = load_transects_from_excel(transect_path)
    if not transects:
        raise RuntimeError(
            f"No transects found in {transect_path}. Expect columns named Latitude/Longitude."
        )

    for ti, tr in enumerate(transects, start=1):

        t_out = os.path.join(out_root, f"transect_{ti:02d}")
        os.makedirs(t_out, exist_ok=True)

        # Save a Cartopy map of this transect
        map_png = os.path.join(t_out, "transect_map.png")
        # Use Sim A grid extent for context (works even if grids differ between sims)
        save_transect_cartopy_map(
            tr,
            map_png,
            lon_grid=simA["lon"],
            lat_grid=simA["lat"],
            title=f'{tr.get("name", f"Transect {ti}")}'
        )

        # Distance along this transect (common x for both sims)
        d = cumulative_dist_m(tr["lat"], tr["lon"])

        # Accumulators for mean profiles across cycles
        accA = {"z_range": [], "ovel_amp": [], "masym": []}
        accB = {"z_range": [], "ovel_amp": [], "masym": []}
        flow_included = False
        if simA["has_flow"] and simB["has_flow"]:
            accA["flow_speed"] = []
            accB["flow_speed"] = []
            flow_included = True

        for k in range(ncy):
            rows = [
                ("z_range",   "Tidal Range (m)"),
                ("ovel_amp",  "Tidal Velocity Amp (m/s)"),
                ("masym",     "Tidal Asymmetry"),
                ("flow_speed","Subtidal Flow Speed (m/s)"),
            ]

            fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
            axes = axes.ravel()

            for ax, (var_key, title) in zip(axes, rows):
                # Prepare fields
                if var_key == "flow_speed":
                    if not flow_included:
                        ax.set_visible(False)
                        continue
                    A_field = compute_flow_speed(simA["ds"], k)
                    B_field = compute_flow_speed(simB["ds"], k)
                else:
                    A_field = simA["ds"][var_key].isel(cycle=k).values
                    B_field = simB["ds"][var_key].isel(cycle=k).values

                # Sample along transect
                A_vals = sample_field_nearest(A_field, simA["lon"], simA["lat"], treeA, tr["lon"], tr["lat"])
                B_vals = sample_field_nearest(B_field, simB["lon"], simB["lat"], treeB, tr["lon"], tr["lat"])

                # Accumulate for means
                if var_key in accA:
                    accA[var_key].append(A_vals)
                    accB[var_key].append(B_vals)

                # Plot cycle profiles
                ax.plot(d, A_vals, color=SIM_A_COLOR, lw=LINEWIDTH, label=SIM_A_LABEL)
                ax.plot(d, B_vals, color=SIM_B_COLOR, lw=LINEWIDTH, label=SIM_B_LABEL, alpha=0.9)
                ax.set_title(title, fontsize=11)
                ax.grid(True, ls="--", lw=0.5, color="lightgray")
                if manual_limits.get(var_key) is not None:
                    ymin, ymax = manual_limits[var_key]
                    ax.set_ylim(ymin, ymax)

            for ax in axes[2:]:
                ax.set_xlabel("Distance along transect (m)")
            axes[0].legend(loc="upper right", ncols=2, frameon=True, fontsize=9)

            fig.suptitle(f"{tr.get('name','Transect '+str(ti))}  •  Cycle {k}", fontsize=12)
            fig.tight_layout(rect=[0, 0, 1, 0.96])

            # Save per-cycle
            fname = os.path.join(t_out, f"frame_{k:03d}.png")
            fig.savefig(fname, dpi=150, bbox_inches="tight")
            plt.close(fig)

        # ── Mean profiles across all compared cycles ───────────────────────────
        def _stack_and_stats(lst):
            arr = np.vstack(lst) if len(lst) else None
            if arr is None:
                return None, None
            return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)

        meanA = {}; stdA = {}; meanB = {}; stdB = {}
        for key in accA.keys():
            meanA[key], stdA[key] = _stack_and_stats(accA[key])
            meanB[key], stdB[key] = _stack_and_stats(accB[key])

        rows_mean = [
            ("z_range",   "Tidal Range (m)"),
            ("ovel_amp",  "Velocity Amp (m/s)"),
            ("masym",     "Tidal Asymmetry"),
        ]
        if flow_included:
            rows_mean.append(("flow_speed","Subtidal Flow Speed (m/s)"))

        # ── Mean profiles across all compared cycles ───────────────────────────
        def _stack_and_stats(lst):
            arr = np.vstack(lst) if len(lst) else None
            if arr is None:
                return None, None
            return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)

        meanA = {}; stdA = {}; meanB = {}; stdB = {}
        for key in accA.keys():
            meanA[key], stdA[key] = _stack_and_stats(accA[key])
            meanB[key], stdB[key] = _stack_and_stats(accB[key])

        rows_mean = [
            ("z_range",   "Tidal Range (m)"),
            ("ovel_amp",  "Tidal Velocity Amp (m/s)"),
            ("masym",     "Tidal Asymmetry"),
        ]
        if flow_included:
            rows_mean.append(("flow_speed","Subtidal Flow Speed (m/s)"))

        figM, axesM = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        axesM = axesM.ravel()

        for ax, (var_key, title) in zip(axesM, rows_mean):
            mA = meanA[var_key]; sA = stdA[var_key]
            mB = meanB[var_key]; sB = stdB[var_key]
            if mA is None or mB is None:
                ax.set_visible(False)
                continue

            # Mean lines (Pre/Post)
            ax.plot(d, mA, color=MEAN_A_COLOR, lw=LINEWIDTH+0.3, label=f"{SIM_A_LABEL}")
            ax.plot(d, mB, color=MEAN_B_COLOR, lw=LINEWIDTH+0.3, label=f"{SIM_B_LABEL}")

            # ±1σ shading (optional)
            #if sA is not None:
            #    ax.fill_between(d, mA - sA, mA + sA, color=MEAN_A_COLOR, alpha=ALPHA_SIGMA, linewidth=0)
            #if sB is not None:
            #    ax.fill_between(d, mB - sB, mB + sB, color=MEAN_B_COLOR, alpha=ALPHA_SIGMA, linewidth=0)

            # Difference (Post − Pre) and average variation ⟨|Δ|⟩
            #delta = mB - mA
            #avg_abs_delta = float(np.nanmean(np.abs(delta)))

            #ax.plot(d, delta, ls="--", color="0.2", lw=1.5, label="Post − Pre (Δ)")
            #ax.axhline(0.0, color="0.5", lw=0.8)

            # Annotate average variation
            #ax.text(
            #    0.99, 0.02,
            #    f"Avg |Δ| = {avg_abs_delta:.3g}",
            #    transform=ax.transAxes,
            #    ha="right", va="bottom",
            #    fontsize=9,
            #    bbox=dict(facecolor="white", edgecolor="0.8", boxstyle="round,pad=0.25")
            #)

            ax.set_title(title, fontsize=11)
            ax.grid(True, ls="--", lw=0.5, color="lightgray")
            if manual_limits.get(var_key) is not None:
                ymin, ymax = manual_limits[var_key]
                # Expand y-limits a bit to show Δ; if your limits are tight, comment this next line out.
                ax.set_ylim(ymin, ymax)

        for ax in axesM[2:]:
            ax.set_xlabel("Distance along transect (m)")
        axesM[0].legend(loc="upper right", ncols=2, frameon=True, fontsize=9)

        figM.suptitle(f"{tr.get('name','Transect '+str(ti))}  •  Mean over {ncy} cycles", fontsize=12)
        figM.tight_layout(rect=[0, 0, 1, 0.96])

        mean_path = os.path.join(t_out, "mean_profiles.png")
        figM.savefig(mean_path, dpi=150, bbox_inches="tight")
        plt.close(figM)


    print(f"Done! Figures in: {out_root}")

if __name__ == "__main__":
    main()
