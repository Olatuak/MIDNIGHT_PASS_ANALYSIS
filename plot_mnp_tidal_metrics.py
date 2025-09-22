#!/usr/bin/env python3
"""
Make a movie (or multiple movies) of tidal metrics + water‐level time series,
using ocean_qck.nc for the series and tidal_metrics_zoom_ref.nc
for spatial metrics (range, velocity amp, asymmetry, subtidal flow),
with OSM background.

Adds ability to plot two zeta time series at the top: the default reference
point and a user-selected lon/lat point.
"""

import os
import shutil
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from cartopy.io.img_tiles import OSM
import cartopy.crs as ccrs
from cmocean import cm as cmo
import moviepy.editor as mpy
import matplotlib as mpl
import matplotlib.colors as mcolors
import cartopy.crs as ccrs

# 1) Create colormap for asymmetry
vmin, vmax = -1.5,  1.5    # for example; adjust to your actual bounds
neg_frac = (-1 - vmin) / (vmax - vmin)
pos_frac = ( 1 - vmin) / (vmax - vmin)

cmap_assy = mcolors.LinearSegmentedColormap.from_list(
    "blue_white_red_flat",
    [
        (0.0,       "darkblue"),  # deepest blue at the minimum
        (neg_frac,  "white"),     # jump up to white at -1
        (pos_frac,  "white"),     # stay white until +1
        (1.0,       "darkred"),   # deepest red at the maximum
    ]
)

# ──────────────────────────────────────────────────────────────────────────────
# 1) USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
qck_file      = 'ocean_qck_post2.nc'
USE_ZOOM     = True               # True → zoomed domain, False → full grid
metrics_file  = './tidal_metrics_post2/tidal_metrics_zoom.nc'
out_folder    = 'tidal_cycles_plots_post'
plot_mode     = 'separate'   # 'grouped' or 'separate'
FPS           = 2   # frames per second for the movie

# reference center for default series
latc, lonc    = 27.2210652, -82.5101189
# second point for additional series (user selects)
#lat_pt2, lon_pt2 = 27.206111, -82.507222  # interior channel
#
lat_pt2, lon_pt2 = 27.208056, -82.511389 # breach center

ddeg          = 0.03
skip          = (slice(None,None,5), slice(None,None,5))
tiler         = OSM()

# Manual vmin/vmax for each metric (use new variable names)
manual_limits = {
    'z_range': (0.0, 1.0),
    'ovel_amp':   (0.0, 0.2),
    'masym':      (-1.5, 1.5),
    'flow_speed': (0.0, 0.05),
}

# Metric definitions: var → (title, colormap)
metrics = {
    'z_range': ('Tidal Range (m)',      cmo.amp),
    'ovel_amp':   ('Velocity Amp (m/s)',   cmo.speed),
    'masym':      ('Tidal Asymmetry',      cmap_assy), #cmo.balance),
    'flow_speed': ('Subtidal Flow Speed (m/s)',  cmo.speed),
}

# ──────────────────────────────────────────────────────────────────────────────
# 1a) Prepare output directories & clear old frames
# ──────────────────────────────────────────────────────────────────────────────
if os.path.isdir(out_folder):
    shutil.rmtree(out_folder)
if plot_mode == 'grouped':
    os.makedirs(out_folder)
else:
    for key in metrics:
        os.makedirs(os.path.join(out_folder, key))

# Build Normalize objects for fixed scales
norms = {
    key: mpl.colors.Normalize(vmin=v0, vmax=v1)
    for key,(v0,v1) in manual_limits.items()
}

# ──────────────────────────────────────────────────────────────────────────────
# 2) LOAD QCK & EXTRACT TIMESERIES
# ──────────────────────────────────────────────────────────────────────────────
ds_q = xr.open_dataset(qck_file, decode_times=False)
times = ds_q['ocean_time'].values
lon2d = ds_q['lon_rho']
lat2d = ds_q['lat_rho']

if USE_ZOOM:
    mask_zoom = (
        (lon2d >= lonc - ddeg) & (lon2d <= lonc + ddeg) &
        (lat2d >= latc - ddeg) & (lat2d <= latc + ddeg)
    ).values
    rows, cols = np.where(mask_zoom)
    imin, imax = rows.min(), rows.max()
    jmin, jmax = cols.min(), cols.max()
    dsz = ds_q.isel(
        eta_rho=slice(imin, imax+1),
        xi_rho = slice(jmin, jmax+1)
    )
else:
    dsz = ds_q

lon_z = dsz['lon_rho']
lat_z = dsz['lat_rho']
eta_z, xi_z = dsz.sizes['eta_rho'], dsz.sizes['xi_rho']

tvals     = dsz['ocean_time'].values.astype(float)
dates     = pd.to_datetime(tvals, unit='s', origin='1858-11-17')
lon2d     = dsz['lon_rho'].values
lat2d     = dsz['lat_rho'].values
wetmask   = dsz['wetdry_mask_rho'] > 0
zeta_full = dsz['zeta'].where(wetmask)

# default (center) point series
dist      = np.hypot(lon2d-lonc, lat2d-latc)
y_c, x_c  = np.unravel_index(np.nanargmin(dist), dist.shape)
zeta_series = zeta_full[:, y_c, x_c].values
print(y_c,x_c)

# user-selected second point series
dist2     = np.hypot(lon2d-lon_pt2, lat2d-lat_pt2)
y2, x2    = np.unravel_index(np.nanargmin(dist2), dist2.shape)
zeta_series2 = zeta_full[:, y2, x2].values
print(y2,x2)

# define tidal cycles (reference cell)
#mean_z = np.nanmean(zeta_series)
#cross  = np.where((zeta_series[:-1]< mean_z)&(zeta_series[1:]>=mean_z))[0]
#ncycles = len(cross) - 1

# ──────────────────────────────────────────────────────────────────────────────
# 3) LOAD SPATIAL METRICS
# ──────────────────────────────────────────────────────────────────────────────
ds_m  = xr.open_dataset(metrics_file)
ncycles, ny, nx = ds_m['z_range'].shape
lon_z = ds_m['lon_rho'].values
lat_z = ds_m['lat_rho'].values
cross = ds_m['start_cycle'].values.astype(int)

# ──────────────────────────────────────────────────────────────────────────────
# 4) FRAME FUNCTION
# ──────────────────────────────────────────────────────────────────────────────
proj = tiler.crs

def make_frame(k, var_key=''):
    start, end = cross[k], cross[k+1] + 1
    # layout based on mode
    if var_key == '':
        fig = plt.figure(figsize=(10, 6))
        gs  = gridspec.GridSpec(2,1, height_ratios=[1,4], hspace=0.1)
    else:
        fig = plt.figure(figsize=(8, 8))
        gs  = gridspec.GridSpec(3,1, height_ratios=[0.75,0.25,4], hspace=0.1)

    # Top: zeta time series for two points
    ax_ts = fig.add_subplot(gs[0,0])
    ax_ts.plot(dates, zeta_series,  '-', color='gray', lw=1, label='Little Sarasota')
    ax_ts.plot(dates, zeta_series2, '-', color='C0',   lw=1, label='Offshore')
    ax_ts.axvspan(dates[start], dates[end], color='yellow', alpha=0.3)
    ax_ts.set_xlim(dates[0], dates[-1])
    ax_ts.set_ylabel('Zeta (m)')
    ax_ts.xaxis.set_major_locator(mdates.DayLocator())
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax_ts.tick_params(axis='x', rotation=45)
    ax_ts.grid(True, color='lightgray', linestyle='--', linewidth=0.5)
    ax_ts.legend(loc='upper right')

    # Bottom: metrics
    if var_key == '':
        gs2 = gridspec.GridSpecFromSubplotSpec(
            1, len(metrics),
            subplot_spec=gs[1,0],
            wspace=0.3
        )
        for i,key in enumerate(metrics):
            if key=='flow_speed':
                u = ds_m['flow_u'].isel(cycle=k).values
                v = ds_m['flow_v'].isel(cycle=k).values
                flow_speed = (u ** 2 + v ** 2) ** 0.5

            title,cmap = metrics[key]
            ax = fig.add_subplot(gs2[0,i], projection=proj)
            ax.set_title(title)
            ax.set_extent(
                [lonc-ddeg,lonc+ddeg,latc-ddeg,latc+ddeg],
                crs=ccrs.PlateCarree()
            )
            ax.add_image(tiler,12)
            data = ds_m[key].isel(cycle=k).values

            pcm = ax.pcolormesh(
                lon_z, lat_z, data,
                transform=ccrs.PlateCarree(),
                cmap=cmap, norm=norms[key], alpha=0.7
            )
            if key=='flow_speed':
                ax.quiver(
                    lon_z[skip], lat_z[skip],
                    u[skip], v[skip],
                    transform=ccrs.PlateCarree(),
                    color='white',
                    scale=0.7, scale_units='inches',
                    width=0.0015, headwidth=6
                )
            cb = plt.colorbar(
                pcm, ax=ax,
                orientation='vertical',
                pad=0.02, fraction=0.05
            )
            cb.set_label(title)
            gl = ax.gridlines(
                draw_labels=True,
                linestyle='--',
                linewidth=0.5,
                color='gray',
                alpha=0.7
            )
            gl.top_labels = False  # turn off labels on top and right
            gl.right_labels = False
            gl.xlabel_style = {'size': 8}
            gl.ylabel_style = {'size': 8}

    else:
        # single-metric frame
        title,cmap = metrics[var_key]
        ax = fig.add_subplot(gs[2,0], projection=proj)
        ax.set_extent(
            [lonc-ddeg,lonc+ddeg,latc-ddeg,latc+ddeg],
            crs=ccrs.PlateCarree()
        )
        ax.add_image(tiler,12)
        data = ds_m[var_key].isel(cycle=k).values
        pcm = ax.pcolormesh(
            lon_z, lat_z, data,
            transform=ccrs.PlateCarree(),
            cmap=cmap, norm=norms[var_key], alpha=0.7
        )
        if var_key=='flow_speed':
            u = ds_m['flow_u'].isel(cycle=k).values
            v = ds_m['flow_v'].isel(cycle=k).values
            ax.quiver(
                lon_z[skip], lat_z[skip],
                u[skip], v[skip],
                transform=ccrs.PlateCarree(),
                color='black',
                scale=0.05, scale_units='inches',
                width=0.003, headwidth=3
            )
        cb = plt.colorbar(
            pcm, ax=ax,
            orientation='vertical',
            pad=0.02
        )
        cb.set_label(title)

        gl = ax.gridlines(
            draw_labels=True,
            linestyle='--',
            linewidth=0.5,
            color='gray',
            alpha=0.7
        )
        gl.top_labels = False  # turn off labels on top and right
        gl.right_labels = False
        gl.xlabel_style = {'size': 8}
        gl.ylabel_style = {'size': 8}

    # Save frame
    sub = var_key if var_key else ''
    directory = os.path.join(out_folder, sub)
    fname     = os.path.join(directory, f'frame_{k:03d}.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)

# ──────────────────────────────────────────────────────────────────────────────
# 5) GENERATE FRAMES & MOVIES
# ──────────────────────────────────────────────────────────────────────────────
if plot_mode=='grouped':
    for k in range(ncycles):
        make_frame(k,'')
    frames = sorted(f for f in os.listdir(out_folder) if f.startswith('frame_'))
    clip   = mpy.ImageSequenceClip(
        [os.path.join(out_folder,f) for f in frames],
        fps=FPS
    )
    clip.write_videofile(
        os.path.join(out_folder,'tidal_metrics_grouped.mp4'),
        codec='libx264'
    )

else:
    for key in metrics:
        sub = os.path.join(out_folder, key)
        for k in range(ncycles):
            make_frame(k, key)
        frames = sorted(f for f in os.listdir(sub) if f.startswith('frame_'))
        clip   = mpy.ImageSequenceClip(
            [os.path.join(sub,f) for f in frames],
            fps=FPS
        )
        clip.write_videofile(
            os.path.join(sub,f'tidal_metrics_{key}.mp4'),
            codec='libx264'
        )

print("Done! All movies in", out_folder)
