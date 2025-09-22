#!/usr/bin/env python3
"""
Compare zeta time series at two fixed points between two simulations.

Inputs:
  - ocean_qck.nc         (Pre)
  - ocean_qck_post2.nc   (Post)

Points:
  1) Center:  27.2210652, -82.5101189
  2) Breach:  27.208056,  -82.511389

Output:
  compare_points/point_Center.png
  compare_points/point_Breach.png
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# -------------------- USER SETTINGS --------------------
qck_file_A = "ocean_qck.nc"         # Pre
qck_file_B = "ocean_qck_post2.nc"   # Post
out_dir    = "compare_points"

# Points to compare (name, lat, lon)
POINTS = [
    ("Center", 27.2210652, -82.5101189),
    ("Breach", 27.208056,  -82.511389),
]

# Appearance
SIM_A_LABEL = "Pre"
SIM_B_LABEL = "Post"
SIM_A_COLOR = "steelblue"
SIM_B_COLOR = "tomato"
LINEWIDTH   = 1.8
# -------------------------------------------------------

def to_datetime_index(ds):
    """
    Convert ds['ocean_time'] numeric to pandas.DatetimeIndex using the 'units'
    attribute if available, else fall back to seconds since 1858-11-17.
    """
    ot = ds["ocean_time"].values
    units = str(ds["ocean_time"].attrs.get("units", "")).lower()
    if "since" in units:
        try:
            unit, base = units.split("since")
            unit = unit.strip()
            base = base.strip()
            base_dt = pd.to_datetime(base)
            if unit.startswith("sec"):
                deltat = pd.to_timedelta(ot, unit="s")
            elif unit.startswith("day"):
                deltat = pd.to_timedelta(ot, unit="D")
            elif unit.startswith("hour"):
                deltat = pd.to_timedelta(ot, unit="h")
            else:
                deltat = pd.to_timedelta(ot, unit="s")
            return pd.DatetimeIndex(base_dt + deltat)
        except Exception:
            pass
    # fallback used in your prior scripts
    return pd.to_datetime(ot.astype(float), unit="s", origin="1858-11-17")

def nearest_series(ds, lat_pt, lon_pt):
    """
    Return zeta time series at the nearest (rho) cell to (lat_pt, lon_pt).
    Uses wetdry_mask_rho if present to mask dry cells.
    """
    lon2d = ds["lon_rho"].values
    lat2d = ds["lat_rho"].values
    dist = np.hypot(lon2d - lon_pt, lat2d - lat_pt)
    ii, jj = np.unravel_index(np.nanargmin(dist), dist.shape)

    if "wetdry_mask_rho" in ds:
        wet = ds["wetdry_mask_rho"] > 0
        zeta = ds["zeta"].where(wet).values[:, ii, jj]
    else:
        zeta = ds["zeta"].values[:, ii, jj]

    return zeta, (ii, jj), (lat2d[ii, jj], lon2d[ii, jj])

def main():
    os.makedirs(out_dir, exist_ok=True)

    # Open datasets (we'll handle time conversion ourselves)
    dsA = xr.open_dataset(qck_file_A, decode_times=False)
    dsB = xr.open_dataset(qck_file_B, decode_times=False)

    tA = to_datetime_index(dsA)
    tB = to_datetime_index(dsB)

    for name, lat, lon in POINTS:
        # Extract nearest series from each sim
        zA, (iA,jA), (platA, plonA) = nearest_series(dsA, lat, lon)
        zB, (iB,jB), (platB, plonB) = nearest_series(dsB, lat, lon)

        # Build series for plotting (native time axes)
        sA = pd.Series(zA, index=tA, name=SIM_A_LABEL)
        sB = pd.Series(zB, index=tB, name=SIM_B_LABEL)

        # Figure: single axis, simple overlay
        fig, ax = plt.subplots(figsize=(11, 4))

        ax.plot(sA.index, sA.values, color=SIM_A_COLOR, lw=LINEWIDTH, label=SIM_A_LABEL)
        ax.plot(sB.index, sB.values, color=SIM_B_COLOR, lw=LINEWIDTH, label=SIM_B_LABEL, alpha=0.95)

        ax.set_ylabel("Zeta (m)")
        ax.grid(True, ls="--", lw=0.5, color="lightgray")

        loc = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))

        ax.set_title(
            f"{name}  (target {lat:.5f}, {lon:.5f})  |  "
            f"Pre→(i,j)=({iA},{jA}) @ ({platA:.5f},{plonA:.5f})  •  "
            f"Post→(i,j)=({iB},{jB}) @ ({platB:.5f},{plonB:.5f})",
            fontsize=11
        )
        ax.legend(loc="upper right", frameon=True)

        # Save
        out_png = os.path.join(out_dir, f"point_{name}.png".replace(" ", "_"))
        fig.tight_layout()
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_png}")

    print(f"Done! Figures in: {out_dir}")

if __name__ == "__main__":
    main()

