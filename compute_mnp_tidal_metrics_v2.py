#!/usr/bin/env python3
"""
Compute tidal metrics (range, orbital amplitude, asymmetry) cycle-by-cycle for each ROMS grid cell,
merging short cycles and writing results directly into a NetCDF file to minimize memory overhead.
Also plots reference-cell time series with detected cycle boundaries for verification.
"""

import netCDF4
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import time
import sys

# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
qck_file     = 'ocean_qck.nc'
out_dir      = 'tidal_metrics'
movavg_h     = 150.0               # hours for subtidal filter
latc, lonc   = 27.2210652, -82.5101189
ddeg         = 0.03                # half-width of zoom box (degrees)
USE_ZOOM     = True             # True → zoomed domain, False → full grid
READ_FILTERS = False                # True → read filtered TS, False → re-filter

os.makedirs(out_dir, exist_ok=True)


# ─── FUNCTIONS ─────────────────────────────────────────────────────────────────

def cycle_idx(ts):
    m = np.nanmean(ts)
    crossings = (ts[:-1] < m) & (ts[1:] >= m)
    return np.where(crossings)[0] + 1


def merge_short_cycles(ci, times, threshold_hours=12):
    """
    Merge any cycles shorter than `threshold_hours` by dropping their boundary.
    `ci` are indices of cycle starts; `times` matches original ts array.
    """
    # threshold in same units as times
    if np.issubdtype(times.dtype, np.datetime64):
        thr = np.timedelta64(int(threshold_hours), 'h')
    else:
        thr = threshold_hours

    merged = [ci[0]]
    for boundary in ci[1:]:
        dur = times[boundary] - times[merged[-1]]
        if dur < thr:
            continue
        merged.append(boundary)
    return np.array(merged, dtype=int)

# ─── LOAD INPUT DATA ───────────────────────────────────────────────────────────
print('reading qck file')
ds = xr.open_dataset(qck_file, decode_times=True)
times = ds['ocean_time'].values
lon2d = ds['lon_rho']
lat2d = ds['lat_rho']

# suffix for file names
suffix = 'zoom' if USE_ZOOM else 'full'

# ──────────────────────────────────────────────────────────────────────────────
# 2) SUBSET TO ZOOM BOX OR USE FULL GRID
# ──────────────────────────────────────────────────────────────────────────────
if USE_ZOOM:
    mask_zoom = (
        (lon2d >= lonc - ddeg) & (lon2d <= lonc + ddeg) &
        (lat2d >= latc - ddeg) & (lat2d <= latc + ddeg)
    ).values
    rows, cols = np.where(mask_zoom)
    imin, imax = rows.min(), rows.max()
    jmin, jmax = cols.min(), cols.max()
    dsz = ds.isel(
        eta_rho=slice(imin, imax+1),
        xi_rho = slice(jmin, jmax+1)
    )
else:
    dsz = ds

lon_z = dsz['lon_rho']
lat_z = dsz['lat_rho']
eta_z, xi_z = dsz.sizes['eta_rho'], dsz.sizes['xi_rho']

# ──────────────────────────────────────────────────────────────────────────────
# 3) OPTION: READ OR FILTER TIME SERIES
# ──────────────────────────────────────────────────────────────────────────────
filtered_file = os.path.join(out_dir, f'filtered_ts_{suffix}.nc')

if READ_FILTERS and os.path.exists(filtered_file):
    print('reading filtered file')
    dsf = xr.open_dataset(filtered_file)
    zr = dsf['zeta_ts']
    zeta_lf = dsf['zeta_lf']
    zs = dsf['zeta_hf']
    ur = dsf['ubar_ts']
    ubar_lf = dsf['ubar_lf']
    us = dsf['ubar_hf']
    vr = dsf['vbar_ts']
    vbar_lf = dsf['vbar_lf']
    vs = dsf['vbar_hf']
    print(f"✅ Loaded filtered time series from {filtered_file}")
else:
    print('filtering roms file')
    times  = dsz['ocean_time'].values
    dt_h   = (times[1] - times[0]) / np.timedelta64(1, 'h')
    window = int(round(movavg_h / dt_h))

    zr = dsz['zeta']
    ur = dsz['ubar_eastward']
    vr = dsz['vbar_northward']

    zeta_lf = dsz['zeta'].rolling(ocean_time=window, center=True, min_periods=1).mean()
    ubar_lf = dsz['ubar_eastward'].rolling(ocean_time=window, center=True, min_periods=1).mean()
    vbar_lf = dsz['vbar_northward'].rolling(ocean_time=window, center=True, min_periods=1).mean()

    zs = dsz['zeta'] - zeta_lf
    us = dsz['ubar_eastward'] - ubar_lf
    vs = dsz['vbar_northward'] - vbar_lf

    dsf = xr.Dataset({
        'zeta_ts': zr,
        'zeta_lf': zeta_lf,
        'zeta_hf': zs,
        'ubar_ts': ur,
        'ubar_lf': ubar_lf,
        'ubar_hf': us,
        'vbar_ts': vr,
        'vbar_lf': vbar_lf,
        'vbar_hf': vs
    })
    dsf.to_netcdf(filtered_file, format='NETCDF4', encoding={v:{'zlib':True,'complevel':4} for v in dsf.data_vars})
    dsf.close()
    print(f"✅ Saved filtered time series to {filtered_file}")

nt, ny, nx = zr.shape

# ──────────────────────────────────────────────────────────────────────────────
# 4) STATIC 2D WET MASK
# ──────────────────────────────────────────────────────────────────────────────
mask2d   = (dsz['mask_rho'] == 1)
wet_always = (dsz['wetdry_mask_rho'].min(dim='ocean_time') == 1)
wet_mask = (mask2d & wet_always).values
dsz.close()

# ─── DETECT & MERGE CYCLES AT REFERENCE CELL ─────────────────────────────────
if USE_ZOOM:
    dist2 = (lon_z - lonc)**2 + (lat_z - latc)**2
    y_ref, x_ref = np.unravel_index(np.nanargmin(dist2.values), dist2.shape)
else:
    y_ref, x_ref = 0, 0

ci  = cycle_idx(zr[:, y_ref, x_ref].values)
ci = merge_short_cycles(ci, times=zr['ocean_time'].values, threshold_hours=11.5)
ncy = len(ci) - 1
print(f"Reference cell ({y_ref},{x_ref}) → {ncy} cycles")

# ─── PLOT FOR VERIFICATION ────────────────────────────────────────────────────
plt.figure(figsize=(10,4))
plt.plot(times, zr[:,0,0], '-k', label='zeta')
for b in ci:
    plt.axvline(times[b], color='r', linestyle='--')
plt.xlabel('Time')
plt.ylabel('Zeta (m)')
plt.title('Reference-cell zeta and cycle boundaries')
plt.legend()
plt.tight_layout()
plt.show()

# ─── SET UP OUTPUT NETCDF ────────────────────────────────────────────────────
if USE_ZOOM:
    outfile = os.path.join(out_dir, f'tidal_metrics_zoom.nc')
else:
    outfile = os.path.join(out_dir, f'tidal_metrics_full.nc')

ds_out = netCDF4.Dataset(outfile, 'w', format='NETCDF4')
ds_out.createDimension('cycle1',   ncy+1)
ds_out.createDimension('cycle',   ncy)
ds_out.createDimension('eta_rho', ny)
ds_out.createDimension('xi_rho',  nx)

start_cycle_var  = ds_out.createVariable('start_cycle',  'f4', ('cycle1'))
lon_rho_var  = ds_out.createVariable('lon_rho',  'f4', ('eta_rho','xi_rho'))
lat_rho_var = ds_out.createVariable('lat_rho', 'f4', ('eta_rho','xi_rho'))
z_range_var  = ds_out.createVariable('z_range',  'f4', ('cycle','eta_rho','xi_rho'))
ovel_amp_var = ds_out.createVariable('ovel_amp', 'f4', ('cycle','eta_rho','xi_rho'))
masym_var    = ds_out.createVariable('masym',    'f4', ('cycle','eta_rho','xi_rho'))
flow_u_var    = ds_out.createVariable('flow_u',    'f4', ('cycle','eta_rho','xi_rho'))
flow_v_var    = ds_out.createVariable('flow_v',    'f4', ('cycle','eta_rho','xi_rho'))
flow_speed_var    = ds_out.createVariable('flow_speed',    'f4', ('cycle','eta_rho','xi_rho'))

lon_rho_var [:, :] = lon_z
lat_rho_var [:, :] = lat_z
start_cycle_var [:] = ci

ds_out.sync()

print('Starting computation...')
#trial_i_range =  [347, 159]
#trial_j_range =  [617, 644]
trial_k_range =  [0,1]

# ─── MAIN COMPUTATION LOOPS ─────────────────────────────────────────────────
for k in range(ncy):
    start = time.perf_counter()
    for i in range(ny):
        for j in range(nx):
            if not wet_mask[i, j]:
                z_range_var[k, i, j] = np.nan
                masym_var[k, i, j] = np.nan
                flow_speed_var[k, i, j] = np.nan
                flow_u_var[k, i, j] = np.nan
                flow_v_var[k, i, j] = np.nan
                ovel_amp_var[k, i, j] = np.nan
                continue

            print('computing cell', 'i', i, 'j', j, 'k', k)
            s, e = ci[k], ci[k + 1] + 1
            segz = zs[s:e,i,j].values
            segu = ur[s:e,i,j].values
            segv = vr[s:e,i,j].values
            segus = us[s:e,i,j].values
            segvs = vs[s:e,i,j].values

            # tidal range
            z_range_var[k, i, j] = np.nanmax(segz) - np.nanmin(segz)

            # 1) build your zero-mean HF segment:
            z = segus + 1j * segvs

            # 2) compute the complex second moment and its angle
            c2 = np.nanmean(z * z)  # a complex number
            φ = 0.5 * np.angle(c2)  # principal‐axis angle, in (–π/2,π/2]
            # 3) build the real unit vector along that direction
            ee = np.array([np.cos(φ), np.sin(φ)])
            # 4) project your instantaneous velocities onto it
            proj = segus * ee[0] + segvs * ee[1]
            # 5) Compute the Orbital Velocity Amplitude
            ovel_amp_var[k, i, j] = (np.nanmax(proj) - np.nanmin(proj)) / 2

            # 6) peak‐velocity ratio asymmetry
            proj = abs(proj)
            dz = np.diff(segz)
            sign_dz = np.sign(dz)
            # pad to match proj length
            sign_dz = np.concatenate([sign_dz, sign_dz[-1:]])
            flood = sign_dz > 0
            ebb = sign_dz < 0

            # maximum flood velocity (proj is positive on flood)
            if np.any(flood):
                mf = np.nanmax(proj[flood])
            else:
                mf = np.nan

            # maximum ebb velocity (proj is negative on ebb → take absolute)
            if np.any(ebb):
                me = np.nanmax(proj[ebb])
            else:
                me = np.nan

            # form ratio >1, sign indicates dominant direction
            if np.isfinite(mf) and np.isfinite(me) and mf > 0 and me > 0:
                ratio = max(mf, me) / min(mf, me)
                # positive if flood dominates, negative if ebb
                masym_var[k, i, j] = ratio if mf >= me else -ratio
            else:
                masym_var[k, i, j] = np.nan

            # mean subtidal flow
            flow_u_var[k, i, j] = np.nanmean(segu)
            flow_v_var[k, i, j] = np.nanmean(segv)
            flow_speed_var[k, i, j] = (flow_u_var[k, i, j] ** 2 + flow_v_var[k, i, j] ** 2) **0.5

            '''
            if k < 1:
                if j == 617 and i ==347:
                    # Plot zeta
                    fig1, ax1 = plt.subplots(figsize=(10, 3))
                    ax1.plot(times[s:e], segz, '-k')
                    ax1.xaxis.set_major_locator(mdates.HourLocator(interval=6))
                    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%D-%H'))
                    ax1.set_xlabel('Time (hours)')
                    ax1.set_ylabel('Zeta (m)')
                    ax1.set_title("tidal range: {}".format(z_range_var[k, i, j]))
                    ax1.grid(True, which='major', linestyle='--', color='gray', alpha=0.7)
                    fig1.tight_layout()
                    fig1.show()
                if j == 644 and i == 159:
                    # Plot zeta
                    fig2, ax2 = plt.subplots(figsize=(10, 3))
                    ax2.plot(times[s:e], segz, '-k')
                    ax2.xaxis.set_major_locator(mdates.HourLocator(interval=6))
                    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%D-%H'))
                    ax2.set_xlabel('Time (hours)')
                    ax2.set_ylabel('Zeta (m)')
                    ax2.set_title("tidal range: {}".format(z_range_var[k, i, j]))
                    ax2.grid(True, which='major', linestyle='--', color='gray', alpha=0.7)
                    fig2.tight_layout()
                    fig2.show()
                if j == 617 and i == 347:
                    fig3, ax3 = plt.subplots(figsize=(10, 3))
                    ax3.plot(times[s:e], segu, '-k',label='tidal u')
                    ax3.plot(times[s:e], segus, '-g',label='total u')
                    ax3.plot(times[s:e], segv, '-r',label='tidal v')
                    ax3.plot(times[s:e], segvs, '-c',label='total v')
                    ax3.plot(times[s:e], proj * sign_dz, '-b', label='proj tidal')
                    ax3.xaxis.set_major_locator(mdates.HourLocator(interval=6))
                    # Format ticks as HH:MM
                    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%D-%H'))
                    ax3.set_xlabel('Time (hours)')
                    ax3.set_ylabel('U(m/s)')
                    ax3.set_title("Orb Amp: {}  Asymm: {}".format(ovel_amp_var[k, i, j], masym_var[k, i, j]))
                    ax3.grid(True, which='major', linestyle='--', color='gray', alpha=0.7)
                    fig3.tight_layout()
                    fig3.show()
                if j == 644 and i == 159:
                    fig4, ax4 = plt.subplots(figsize=(10, 3))
                    ax4.plot(times[s:e], segu, '-k',label='tidal u')
                    ax4.plot(times[s:e], segus, '-g',label='total u')
                    ax4.plot(times[s:e], segv, '-r',label='tidal v')
                    ax4.plot(times[s:e], segvs, '-c',label='total v')
                    ax4.plot(times[s:e], proj * sign_dz, '-b', label='proj tidal')
                    ax4.xaxis.set_major_locator(mdates.HourLocator(interval=6))
                    # Format ticks as HH:MM
                    ax4.xaxis.set_major_formatter(mdates.DateFormatter('%D-%H'))
                    ax4.set_xlabel('Time (hours)')
                    ax4.set_ylabel('U(m/s)')
                    ax4.set_title("Orb Amp: {}  Asymm: {}".format(ovel_amp_var[k, i, j], masym_var[k, i, j]))
                    ax4.grid(True, which='major', linestyle='--', color='gray', alpha=0.7)
                    fig4.tight_layout()
                    fig4.show()
                '''
    end = time.perf_counter()
    print(f"Elapsed: {end - start:.4f} seconds")

# ─── CLEAN UP ────────────────────────────────────────────────────────────────
#masym_var[:, :, :] = masym_var
#flow_u_var[:, :, :] = flow_u_var
#flow_v_var[:, :, :] = flow_v_var
#z_range_var[:, :, :] = z_range_var
#ovel_amp_var[:, :, :] = ovel_amp_var


ds_out.sync()
ds_out.close()
print("Done! Outputs written to tidal_metrics.nc")