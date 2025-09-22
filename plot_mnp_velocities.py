#!/usr/bin/env python3
"""
Make a movie of tidal velocities + water‐level time series,
using ocean_qck.nc for both fields and OSM tiles as background.
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from cartopy.io.img_tiles import OSM
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cmocean import cm as cmo
import moviepy.editor as mpy


# ──────────────────────────────────────────────────────────────────────────────
# 1) USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
qck_file   = 'ocean_qck_post2.nc'
out_folder = 'movie_frames_post2'
os.makedirs(out_folder, exist_ok=True)

# Zoom center & half-width
latc, lonc = 27.2210652, -82.5101189
ddeg       = 0.03

# Quiver skip for arrows
skip = (slice(None,None,5), slice(None,None,5))

# Frames per second
FPS = 6

# OSM tiler (street‐view background)
tiler = OSM()

# ──────────────────────────────────────────────────────────────────────────────
# 2) LOAD QCK & CONVERT TIME
# ──────────────────────────────────────────────────────────────────────────────
ds = xr.open_dataset(qck_file, decode_times=False)
tvals = ds['ocean_time'].values.astype(float)
dates = pd.to_datetime(tvals, unit='s', origin='1858-11-17')

# ──────────────────────────────────────────────────────────────────────────────
# 3) EXTRACT & MASK FIELDS
# ──────────────────────────────────────────────────────────────────────────────
wet   = ds['wetdry_mask_rho'] > 0
zeta  = ds['zeta'].where(wet)
u_all = ds['ubar_eastward'].where(wet)
v_all = ds['vbar_northward'].where(wet)
lon2d = ds['lon_rho'].values
lat2d = ds['lat_rho'].values

# ──────────────────────────────────────────────────────────────────────────────
# 4) FIND ZOOM BOX INDICES
# ──────────────────────────────────────────────────────────────────────────────
mask_zoom = (
    (lon2d >= lonc-ddeg) & (lon2d <= lonc+ddeg) &
    (lat2d >= latc-ddeg) & (lat2d <= latc+ddeg)
)
I, J = np.where(mask_zoom)
imin, imax = I.min(), I.max()
jmin, jmax = J.min(), J.max()

# ──────────────────────────────────────────────────────────────────────────────
# 5) SUBSET TO ZOOM REGION
# ──────────────────────────────────────────────────────────────────────────────
dsz   = ds.isel(eta_rho=slice(imin,imax+1), xi_rho=slice(jmin,jmax+1))
lon_z = dsz['lon_rho'].values
lat_z = dsz['lat_rho'].values
u_z   = dsz['ubar_eastward'].where(dsz['wetdry_mask_rho']>0)
v_z   = dsz['vbar_northward'].where(dsz['wetdry_mask_rho']>0)

# ──────────────────────────────────────────────────────────────────────────────
# 6) FIND CENTER CELL FOR ZETA TIMESERIES
# ──────────────────────────────────────────────────────────────────────────────
dist_full    = np.hypot(lon2d-lonc, lat2d-latc)
y_c, x_c     = np.unravel_index(np.nanargmin(dist_full), dist_full.shape)
zeta_series  = zeta[:, y_c, x_c].values

# ──────────────────────────────────────────────────────────────────────────────
# 7) COLOR LIMITS
# ──────────────────────────────────────────────────────────────────────────────
zmin, zmax = float(zeta_series.min()), float(zeta_series.max())
speed_z  = np.hypot(u_z, v_z)
smin, smax = 0.0, float(speed_z.max())

# ──────────────────────────────────────────────────────────────────────────────
# 8) MAKE FRAMES
# ──────────────────────────────────────────────────────────────────────────────
proj = tiler.crs
for idx, dt in enumerate(dates):
    # current fields
    zt    = zeta_series[idx]
    u_cur = u_z.isel(ocean_time=idx).values
    v_cur = v_z.isel(ocean_time=idx).values
    speed = np.hypot(u_cur, v_cur)

    fig = plt.figure(figsize=(8,8))
    gs  = gridspec.GridSpec(3,1, height_ratios=[0.75,0.25,4], hspace=0.1)

    # ─ Top: zeta time series ────────────────────────────────────────────────
    ax_ts = fig.add_subplot(gs[0,0])
    ax_ts.plot(dates, zeta_series, '-', color='gray', lw=1)
    ax_ts.scatter(dt, zt, c=[zt], cmap=cmo.tempo, vmin=-0.2, vmax=0.4, s=80)
    ax_ts.set_xlim(dates[0], dates[-1])
    ax_ts.set_ylim(-0.2, 0.4)
    ax_ts.xaxis.set_major_locator(mdates.DayLocator())
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter('%d'))
    ax_ts.tick_params(axis='x', rotation=0)
    ax_ts.grid(True, color='lightgray', linestyle='--', linewidth=0.5)
    ax_ts.set_ylabel('Zeta (m)')
    ax_ts.set_xlabel('October 2024 (Days)')

    # ─ Bottom: velocity map with OSM background ──────────────────────────────
    ax = fig.add_subplot(gs[2,0], projection=proj)
    ax.set_extent([lonc-ddeg, lonc+ddeg, latc-ddeg, latc+ddeg],
                  crs=ccrs.PlateCarree())
    ax.add_image(tiler, 12)  # street-level zoom
    pcm = ax.pcolormesh(
        lon_z, lat_z, speed,
        transform=ccrs.PlateCarree(), shading='auto',
        cmap=cmo.speed, vmin=smin, vmax=smax, alpha=0.7
    )
    cbar = plt.colorbar(pcm, ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label('Speed (m/s)')

    Q = ax.quiver(
        lon_z[skip], lat_z[skip], u_cur[skip], v_cur[skip],
        transform=ccrs.PlateCarree(), color='black',
        scale=0.25, scale_units='inches',
        width=0.002, headwidth=3
    )
    #ax.quiverkey(Q, 0.9, 0.05, 0.5, '0.5 m/s', labelpos='E', color='black')

    # save and close
    fname = os.path.join(out_folder, f'frame_{idx:04d}.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)

print("Frames saved to", out_folder)

# ──────────────────────────────────────────────────────────────────────────────
# 9) BUILD MOVIE
# ──────────────────────────────────────────────────────────────────────────────
images = sorted([
    os.path.join(out_folder,f)
    for f in os.listdir(out_folder) if f.endswith('.png')
])
clip = mpy.ImageSequenceClip(images, fps=FPS)
clip.write_videofile(
    os.path.join(out_folder,'velocity_movie.mp4'),
    codec='libx264'
)
print("Movie saved:", os.path.join(out_folder,'velocity_movie.mp4'))

# Write out a GIF
gif_path = os.path.join(out_folder, 'velocity_movie.gif')
clip.write_gif(gif_path, fps=FPS)

print("GIF saved:", gif_path)
