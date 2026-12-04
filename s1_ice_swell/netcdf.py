"""NetCDF-4 product of an s1_ice_swell run (format described in docs/netcdf_product.md).

One file per Sentinel-1 IW scene, CF-1.8 / ACDD-1.3, built from the files a run writes
(summary.json, tiles.csv, rays.csv, swell_maps.npz, quicklook.npz). The binned ray
profiles, which a run only plots, are recomputed from swell_maps.npz with the same
parameters (deterministic, identical to rays.csv).

usage: python -m s1_ice_swell.netcdf RUN_DIR [-o out.nc] [run options as in python -m s1_ice_swell]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
from scipy import ndimage

from . import __version__

F4 = np.float32
NAN = np.float32(np.nan)
ZLIB = dict(zlib=True, complevel=4)
SWELL_FLAGS = ("no_data", "swell", "low_snr", "out_of_band", "not_radially_peaked",
               "small_cluster", "outside_dir_window")


def _num(v):
    if v in (None, "", "None", "nan"):
        return np.nan
    if v in ("True", "False"):
        return float(v == "True")
    try:
        return float(v)
    except ValueError:
        return np.nan


def _read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _centres(c):
    """Cell centres from a corner grid (shape + 1); longitudes averaged on the circle."""
    return 0.25 * (c[:-1, :-1] + c[1:, :-1] + c[:-1, 1:] + c[1:, 1:])


def _lon_centres(c):
    z = np.exp(1j * np.radians(c))
    return np.degrees(np.angle(z[:-1, :-1] + z[1:, :-1] + z[:-1, 1:] + z[1:, 1:]))


def _bounds(c):
    """(y, x, 4) corners of each cell from a corner grid, counter-clockwise in (col, row)."""
    return np.stack([c[:-1, :-1], c[:-1, 1:], c[1:, 1:], c[1:, :-1]], axis=-1)


def swell_flags(maps, snr_threshold, min_cluster):
    """Swell classification flag (see SWELL_FLAGS), reconstructed from the saved fields.

    The run keeps only the final mask; cells with SNR and wavelength in range that are not
    swell were rejected by the radial-peakedness / bank-border test or the cluster-size
    test. Those passing both thresholds but lying in a connected patch smaller than
    ``min_cluster`` cells of such candidates are flagged small_cluster, the others
    not_radially_peaked.
    """
    lo, hi = maps.config.wavelength_range
    e, s, w, m = maps.energy, maps.snr, maps.wavelength, maps.mask
    flag = np.zeros(e.shape, np.int8)
    have = np.isfinite(e)
    with np.errstate(invalid="ignore"):
        low = have & ~(s >= snr_threshold)
        oob = have & ~low & ~((w >= lo) & (w <= hi))
    rest = have & ~low & ~oob & ~m
    lab, n = ndimage.label(have & ~low & ~oob)
    small = np.zeros_like(rest)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        small = rest & np.isin(lab, 1 + np.flatnonzero(sizes < min_cluster))
    flag[low] = 2
    flag[oob] = 3
    flag[rest] = 4
    flag[small] = 5
    flag[m] = 1
    return flag


def _var(nc, name, dims, data, dtype="f4", fill=True, chunks=None, **attrs):
    kw = dict(ZLIB)
    if fill and dtype == "f4":
        kw["fill_value"] = NAN
    if chunks and len(dims) == 2:
        kw["chunksizes"] = tuple(min(c, n) for c, n in zip(chunks, np.shape(data)))
    v = nc.createVariable(name, dtype, dims, **kw)
    if dtype == "f4":
        data = np.asarray(data, dtype=F4)
    v[...] = data
    for k, a in attrs.items():
        if a is not None:
            v.setncattr(k, a)
    return v


def write_netcdf(run_dir, path, opts):
    from netCDF4 import Dataset

    from .rays import rays_from_maps
    from .replot import load_maps

    summ = json.load(open(os.path.join(run_dir, "summary.json")))
    meta = summ.get("meta", {})
    tiles = _read_csv(os.path.join(run_dir, "tiles.csv"))
    rays_csv = _read_csv(os.path.join(run_dir, "rays.csv")) \
        if os.path.exists(os.path.join(run_dir, "rays.csv")) else []
    mpath = os.path.join(run_dir, "swell_maps.npz")
    maps = load_maps(mpath) if os.path.exists(mpath) else None
    qpath = os.path.join(run_dir, "quicklook.npz")
    ql = np.load(qpath) if os.path.exists(qpath) else None

    t0 = datetime.fromisoformat(meta["start_time"]).replace(tzinfo=timezone.utc)
    t1 = datetime.fromisoformat(meta["stop_time"]).replace(tzinfo=timezone.utc)
    tmid = t0 + (t1 - t0) / 2

    nc = Dataset(path, "w", format="NETCDF4")
    try:
        # ---------------- coordinates
        nc.createDimension("nv", 4)
        tv = nc.createVariable("time", "f8", ())
        tv[...] = tmid.timestamp()
        tv.setncatts(dict(standard_name="time", long_name="mid-acquisition time",
                          units="seconds since 1970-01-01 00:00:00", calendar="standard"))
        crs = nc.createVariable("crs", "i4", ())
        crs.setncatts(dict(grid_mapping_name="latitude_longitude", long_name="WGS84 (EPSG:4326)",
                           epsg_code="EPSG:4326", semi_major_axis=6378137.0,
                           inverse_flattening=298.257223563))

        # ---------------- swell maps
        if maps is not None:
            gh, gw = maps.energy.shape
            dy, dx = maps.spacing
            nc.createDimension("y", gh)
            nc.createDimension("x", gw)
            _var(nc, "y", ("y",), (np.arange(gh) + 0.5) * maps.step * dy, fill=False,
                 long_name="distance of the cell centre from the first image row (azimuth)",
                 units="m", axis="Y")
            _var(nc, "x", ("x",), (np.arange(gw) + 0.5) * maps.step * dx, fill=False,
                 long_name="distance of the cell centre from the first image column (ground range)",
                 units="m", axis="X")
            ch = (256, 256)
            if maps.lat is not None:
                _var(nc, "lat", ("y", "x"), _centres(maps.lat), chunks=ch, standard_name="latitude",
                     long_name="latitude of the cell centre", units="degree_north", bounds="lat_bnds")
                _var(nc, "lon", ("y", "x"), _lon_centres(maps.lon), chunks=ch,
                     standard_name="longitude", long_name="longitude of the cell centre",
                     units="degree_east", bounds="lon_bnds")
                _var(nc, "lat_bnds", ("y", "x", "nv"), _bounds(maps.lat), units="degree_north")
                _var(nc, "lon_bnds", ("y", "x", "nv"), _bounds(maps.lon), units="degree_east")
            c = dict(coordinates="lat lon", grid_mapping="crs") if maps.lat is not None else {}
            lo, hi = maps.config.wavelength_range
            flag = swell_flags(maps, opts.wl_threshold, opts.wl_min_cluster)
            _var(nc, "swell_mask", ("y", "x"), flag, dtype="i1", chunks=ch,
                 long_name="swell classification flag", units="1",
                 flag_values=np.arange(len(SWELL_FLAGS), dtype=np.int8),
                 flag_meanings=" ".join(SWELL_FLAGS),
                 comment="1 = swell: SNR >= %g, %g <= wavelength <= %g m, radially peaked "
                         "response and a patch of >= %d cells. Rejection reasons 2-5 are "
                         "reconstructed from the saved fields: 4 = rejected by the radial-"
                         "peakedness or bank-border test (or a small patch of such cells), "
                         "5 = candidate patch smaller than %d cells; 6 is not used (the wavelet "
                         "bank only covers the direction window)."
                         % (opts.wl_threshold, lo, hi, opts.wl_min_cluster, opts.wl_min_cluster),
                 **c)
            with np.errstate(invalid="ignore", divide="ignore"):
                k = 2 * np.pi / maps.wavelength
            fields = [
                ("swell_wavelength", maps.wavelength, "m",
                 "local peak wavelength (best Morlet filter, parabolic refinement)", {}),
                ("swell_wavenumber", k, "rad m-1", "local peak wavenumber 2 pi / wavelength", {}),
                ("swell_direction", maps.dir_geo, "degree",
                 "local wave axis, clockwise from geographic north, modulo 180",
                 dict(comment="propagation sense ambiguous; see global attribute "
                              "propagation_bearing")),
                ("swell_direction_image", maps.dir_img, "degree",
                 "local wave axis in image coordinates (from +column towards +row), modulo 180",
                 {}),
                ("swell_energy", maps.energy, "1",
                 "noise-subtracted swell modulation variance of I/<I> - 1 in the %g-%g m band"
                 % (lo, hi), {}),
                ("swell_amplitude", maps.amplitude, "1",
                 "relative intensity-modulation amplitude sqrt(2 max(E, 0))",
                 dict(comment="not a wave height")),
                ("swell_snr", maps.snr, "1", "local signal-to-noise ratio <|W|^2> / N of the "
                 "best filter", {}),
            ]
            if maps.ice_distance is not None:
                fields.append(("ice_edge_distance", maps.ice_distance, "m",
                               "distance from the nearest open-water pixel of the ice mask "
                               "(0 in open water)", {}))
            for name, a, u, ln, extra in fields:
                _var(nc, name, ("y", "x"), a, chunks=ch, long_name=ln, units=u, **c, **extra)

        # ---------------- tiles
        if tiles:
            nr = int(max(_num(t["tile_row"]) for t in tiles)) + 1
            ncol = int(max(_num(t["tile_col"]) for t in tiles)) + 1
            nc.createDimension("tile_y", nr)
            nc.createDimension("tile_x", ncol)

            def grid(key, scale=1.0):
                g = np.full((nr, ncol), np.nan)
                for t in tiles:
                    g[int(_num(t["tile_row"])), int(_num(t["tile_col"]))] = _num(t.get(key)) * scale
                return g

            rows = np.full(nr, np.nan)
            cols = np.full(ncol, np.nan)
            for t in tiles:
                rows[int(_num(t["tile_row"]))] = _num(t["row"])
                cols[int(_num(t["tile_col"]))] = _num(t["col"])
            _var(nc, "tile_row_px", ("tile_y",), rows, long_name="tile centre row (image pixels)",
                 units="1")
            _var(nc, "tile_col_px", ("tile_x",), cols, long_name="tile centre column (image pixels)",
                 units="1")
            _var(nc, "tile_lat", ("tile_y", "tile_x"), grid("lat"), standard_name="latitude",
                 long_name="tile centre latitude", units="degree_north")
            _var(nc, "tile_lon", ("tile_y", "tile_x"), grid("lon"), standard_name="longitude",
                 long_name="tile centre longitude", units="degree_east")
            tc = dict(coordinates="tile_lat tile_lon", grid_mapping="crs")
            det = np.nan_to_num(grid("detected"), nan=0).astype(np.int8)
            skp = np.where(np.isfinite(grid("skipped")), grid("skipped"), 0)
            # skipped is a reason string in tiles.csv: any non-empty value means skipped
            sk = np.zeros((nr, ncol), np.int8)
            for t in tiles:
                v = (t.get("skipped") or "").strip()
                sk[int(_num(t["tile_row"])), int(_num(t["tile_col"]))] = \
                    0 if v in ("", "False", "0", "None") else 1
            del skp
            _var(nc, "tile_detected", ("tile_y", "tile_x"), det, dtype="i1",
                 long_name="swell peak detected", units="1", flag_values=np.array([0, 1], np.int8),
                 flag_meanings="no_swell swell",
                 comment="peak ratio >= %g, compact peak, axis within +/-%g deg of the median axis"
                         % (opts.threshold, summ.get("dir_window_deg") or opts.dir_window), **tc)
            _var(nc, "tile_skipped", ("tile_y", "tile_x"), sk, dtype="i1",
                 long_name="tile not analysed (no data, open water, land or too little ice)",
                 units="1", flag_values=np.array([0, 1], np.int8),
                 flag_meanings="analysed skipped", **tc)
            tf = [("tile_wavelength", "wavelength", 1, "m", "peak wavelength (energy-weighted "
                   "centroid of the peak region)", None),
                  ("tile_wavenumber", "wavenumber_rad", 1, "rad m-1", "peak wavenumber", None),
                  ("tile_direction", "dir_geo", 1, "degree", "wave axis clockwise from north, "
                   "modulo 180", None),
                  ("tile_direction_image", "dir_img", 1, "degree", "wave axis in image "
                   "coordinates, modulo 180", None),
                  ("tile_k_spread", "k_spread_rel", 1, "1", "relative radial spread of the peak "
                   "sigma_k / k", None),
                  ("tile_dir_spread", "dir_spread", 1, "degree", "directional spread of the peak",
                   None),
                  ("tile_energy", "wave_energy", 1, "1", "modulation energy of the peak region "
                   "(both halves of the spectrum)", None),
                  ("tile_amplitude", "amplitude", 1, "1", "sqrt(2 tile_energy)", None),
                  ("tile_band_excess_energy", "band_excess_energy", 1, "1", "excess energy over "
                   "the background in the whole search band", None),
                  ("tile_total_variance", "total_variance", 1, "1", "total variance of the "
                   "normalised tile", None),
                  ("tile_peak_ratio", "peak_ratio", 1, "1", "peak-to-background spectral ratio "
                   "(detection statistic)", None),
                  ("tile_snr_db", "snr_db", 1, "dB", "10 log10 of tile_peak_ratio", None),
                  ("tile_elongation", "elongation", 1, "1", "radial / tangential width ratio of "
                   "the peak (streak rejection)", None),
                  ("tile_azimuth_cutoff", "azimuth_cutoff_m", 1, "m", "azimuth cut-off "
                   "wavelength from a Gaussian fit to the azimuth autocorrelation (experimental)",
                   None),
                  ("tile_sigma0_mean", "sigma0_db", 1, "dB", "mean sigma0 of the tile", None),
                  ("tile_sigma0_cv", "sigma0_cv", 1, "1", "coefficient of variation of sigma0",
                   None),
                  ("tile_incidence", "incidence", 1, "degree", "incidence angle at the tile "
                   "centre", None),
                  ("tile_valid_fraction", "valid_fraction", 1, "1", "fraction of valid pixels",
                   None),
                  ("tile_ice_fraction", "ice_fraction", 1, "1", "ice fraction of the tile from "
                   "the ice mask", "sea_ice_area_fraction"),
                  ("tile_ice_edge_distance", "ice_edge_distance_m", 1, "m", "distance of the tile "
                   "centre from the ice edge", None)]
            for name, key, sc, u, ln, std in tf:
                if key in tiles[0]:
                    _var(nc, name, ("tile_y", "tile_x"), grid(key, sc), long_name=ln, units=u,
                         standard_name=std, **tc)

        # ---------------- rays
        prop = (summ.get("rays") or {}).get("propagation_dir_img")
        prof = []
        if maps is not None and prop is not None:
            prof = rays_from_maps(maps, prop, bin_m=opts.ray_bin_m,
                                  edge_buffer_m=opts.att_edge_buffer_m,
                                  spacing_km=opts.ray_spacing_km, width_km=opts.ray_width_km)
        if rays_csv:
            n = len(rays_csv)
            nc.createDimension("ray", n)
            nb = max([len(r.get("x", [])) for r in prof] + [1])
            nc.createDimension("ray_bin", nb)

            def col(key, scale=1.0):
                return np.array([_num(r.get(key)) * scale for r in rays_csv])

            def latlon(key, i):
                out = []
                for r in rays_csv:
                    v = (r.get(key) or "").strip("()[] ")
                    p = [_num(s) for s in v.split(",")] if v else []
                    out.append(p[i] if len(p) == 2 else np.nan)
                return np.array(out)

            _var(nc, "ray_offset", ("ray",), col("offset_km", 1e3), long_name="across-wave "
                 "position of the ray centre line", units="m")
            _var(nc, "ray_fitted", ("ray",), np.nan_to_num(col("ok"), nan=0).astype(np.int8),
                 dtype="i1", long_name="attenuation fitted (enough populated bins)", units="1",
                 flag_values=np.array([0, 1], np.int8), flag_meanings="not_fitted fitted")
            _var(nc, "ray_alpha", ("ray",), col("alpha"), long_name="energy attenuation rate "
                 "(Theil-Sen slope of ln E against along-ray distance)", units="m-1",
                 method="Theil-Sen", bin_length=opts.ray_bin_m)
            _var(nc, "ray_alpha_lower", ("ray",), col("alpha_lo"), long_name="lower bound of the "
                 "95 % confidence interval of ray_alpha", units="m-1")
            _var(nc, "ray_alpha_upper", ("ray",), col("alpha_hi"), long_name="upper bound of the "
                 "95 % confidence interval of ray_alpha", units="m-1")
            _var(nc, "ray_alpha_amplitude", ("ray",), col("alpha_amplitude"), long_name="amplitude "
                 "attenuation rate ray_alpha / 2", units="m-1")
            _var(nc, "ray_e_folding_distance", ("ray",), col("e_folding_km", 1e3),
                 long_name="energy e-folding distance 1 / ray_alpha", units="m")
            _var(nc, "ray_spearman_rho", ("ray",), col("spearman_rho"), long_name="Spearman rank "
                 "correlation of the profile", units="1")
            _var(nc, "ray_spearman_p", ("ray",), col("spearman_p"), long_name="p-value of "
                 "ray_spearman_rho", units="1")
            _var(nc, "ray_n_cells", ("ray",), np.nan_to_num(col("n_cells"), nan=0).astype(np.int32),
                 dtype="i4", long_name="number of swell cells used", units="1")
            _var(nc, "ray_n_bins", ("ray",), np.nan_to_num(col("n_bins"), nan=0).astype(np.int32),
                 dtype="i4", long_name="number of populated bins used", units="1")
            _var(nc, "ray_length", ("ray",), col("length_km", 1e3), long_name="length of the ray "
                 "within the swell area", units="m")
            for nm, key, i, std, u in (("ray_start_lat", "start_latlon", 0, "latitude", "degree_north"),
                                       ("ray_start_lon", "start_latlon", 1, "longitude", "degree_east"),
                                       ("ray_end_lat", "end_latlon", 0, "latitude", "degree_north"),
                                       ("ray_end_lon", "end_latlon", 1, "longitude", "degree_east")):
                _var(nc, nm, ("ray",), latlon(key, i), standard_name=std, units=u,
                     long_name="%s point of the ray (waves propagate from start to end)"
                               % nm.split("_")[1])
            D = np.full((n, nb), np.nan)
            L = np.full((n, nb), np.nan)
            C = np.zeros((n, nb), np.int32)
            for i, r in enumerate(prof[:n]):
                k = len(r.get("x", []))
                if k:
                    D[i, :k], L[i, :k] = r["x"], r["lnE"]
                    C[i, :k] = r.get("bin_counts", [0] * k)
            _var(nc, "ray_profile_distance", ("ray", "ray_bin"), D, long_name="along-ray distance "
                 "of the bin centre from the first swell (or ice) cell", units="m")
            _var(nc, "ray_profile_log_energy", ("ray", "ray_bin"), L,
                 long_name="median ln(swell_energy) of the bin", units="1")
            _var(nc, "ray_profile_count", ("ray", "ray_bin"), C, dtype="i4",
                 long_name="number of cells in the bin", units="1")

        # ---------------- scene-level results
        wa = (summ.get("wavelet") or {}).get("attenuation") or {}
        ta = summ.get("attenuation") or {}
        _var(nc, "attenuation_alpha", (), wa.get("alpha", np.nan), long_name="scene-wide energy "
             "attenuation rate from the wavelet maps", units="m-1",
             alpha_lower=_f(wa.get("alpha_lo")), alpha_upper=_f(wa.get("alpha_hi")),
             coordinate=str(wa.get("coordinate", "")), spearman_rho=_f(wa.get("spearman_rho")),
             n_cells=int(wa.get("n_cells") or 0))
        _var(nc, "attenuation_alpha_tiles", (), ta.get("alpha", np.nan), long_name="scene-wide "
             "energy attenuation rate from the tile results", units="m-1",
             alpha_lower=_f(ta.get("alpha_lo")), alpha_upper=_f(ta.get("alpha_hi")),
             coordinate=str(ta.get("coordinate", "")), spearman_rho=_f(ta.get("spearman_rho")),
             n_tiles=int(ta.get("n") or 0))
        _var(nc, "median_wave_axis", (), summ.get("median_axis_img_pass1", np.nan),
             long_name="median wave axis of the first-pass tile detections (image coordinates); "
                       "centre of the direction search window", units="degree")
        pb = wa.get("propagation_bearing", ta.get("propagation_bearing", np.nan))
        _var(nc, "propagation_bearing", (), pb if pb is not None else np.nan,
             long_name="propagation direction resolved from the energy decay, clockwise from "
                       "north (0-360)", units="degree")

        # ---------------- quick-look
        if ql is not None:
            ov = ql["overview"]
            nc.createDimension("ql_y", ov.shape[0])
            nc.createDimension("ql_x", ov.shape[1])
            qc = {}
            if "lat" in ql.files:
                _var(nc, "ql_lat", ("ql_y", "ql_x"), _centres(ql["lat"]), chunks=(256, 256),
                     standard_name="latitude", units="degree_north",
                     long_name="latitude of the quick-look cell centre")
                _var(nc, "ql_lon", ("ql_y", "ql_x"), _lon_centres(ql["lon"]), chunks=(256, 256),
                     standard_name="longitude", units="degree_east",
                     long_name="longitude of the quick-look cell centre")
                qc = dict(coordinates="ql_lat ql_lon", grid_mapping="crs")
            f = int(ql["factor"])
            _var(nc, "sigma0_quicklook", ("ql_y", "ql_x"), ov, chunks=(256, 256),
                 long_name="block-mean sigma0 (%d x %d px) used as figure background" % (f, f),
                 units="dB", **qc)

        # ---------------- global attributes
        lats = np.concatenate([np.ravel(maps.lat)] if maps is not None and maps.lat is not None
                              else [[_num(t["lat"]) for t in tiles]])
        lons = np.concatenate([np.ravel(maps.lon)] if maps is not None and maps.lon is not None
                              else [[_num(t["lon"]) for t in tiles]])
        south = np.nanmean(lats) < 0
        sp = maps.spacing if maps is not None else (np.nan, np.nan)
        src = summ.get("source", "")
        mission = meta.get("mission", src[:3])
        g = {
            "Conventions": "CF-1.8, ACDD-1.3",
            "title": "Swell in sea ice from Sentinel-1 IW: wavelength, direction, amplitude and "
                     "attenuation",
            "summary": "Swell detected on Sentinel-1 IW GRDH sigma0: spectral peak detection on "
                       "regular tiles, continuous Morlet wavelet tracking of the main swell on a "
                       "sub-tile grid, and energy attenuation fitted along parallel rays in the "
                       "propagation direction (Theil-Sen).",
            "source": "%s, polarisation %s" % (src, meta.get("polarisation", "")),
            "platform": {"S1A": "Sentinel-1A", "S1B": "Sentinel-1B", "S1C": "Sentinel-1C",
                         "S1D": "Sentinel-1D"}.get(mission, mission),
            "instrument": "C-SAR",
            "polarisation": meta.get("polarisation", ""),
            "pass": meta.get("pass", ""),
            "platform_heading": _f(meta.get("platform_heading")),
            "time_coverage_start": t0.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "time_coverage_end": t1.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "geospatial_lat_min": _f(np.nanmin(lats)), "geospatial_lat_max": _f(np.nanmax(lats)),
            "geospatial_lon_min": _f(np.nanmin(lons)), "geospatial_lon_max": _f(np.nanmax(lons)),
            "geospatial_bounds": _footprint(maps),
            "geospatial_bounds_crs": "EPSG:4326",
            "plot_projection": "EPSG:3031" if south else "EPSG:3413",
            "pixel_spacing_range": _f(sp[1]), "pixel_spacing_azimuth": _f(sp[0]),
            "tile_size": "%d px (%.0f m)" % (opts.tile, opts.tile * (sp[1] if np.isfinite(sp[1]) else 10)),
            "tile_step": "%d px (%.0f m)" % (opts.step or opts.tile,
                                             (opts.step or opts.tile) * (sp[1] if np.isfinite(sp[1]) else 10)),
            "wavelength_min": float((summ.get("band_m") or [opts.lmin, opts.lmax])[0]),
            "wavelength_max": float((summ.get("band_m") or [opts.lmin, opts.lmax])[1]),
            "swell_system": int(summ.get("system", 1)),
            "wavelet_wavelength_min": _f(maps.config.wavelength_range[0]) if maps else np.nan,
            "wavelet_wavelength_max": _f(maps.config.wavelength_range[1]) if maps else np.nan,
            "direction_window": _f(summ.get("dir_window_deg") or opts.dir_window),
            "spectral_method": "Welch (9 segments) for tiles >= 1024 px; 2-D sine multitaper "
                               "3 x 3 for smaller tiles",
            "detection_threshold": float(opts.threshold), "max_elongation": 2.5,
            "max_k_spread": 0.25,
            "wavelet_scales_per_octave": 6, "wavelet_direction_step": 10.0,
            "wavelet_envelope": float(opts.wl_envelope), "wavelet_smoothing": float(opts.wl_smooth),
            "wavelet_grid_step": int(maps.step) if maps else 0,
            "wavelet_snr_threshold": float(opts.wl_threshold),
            "wavelet_min_cluster": int(opts.wl_min_cluster),
            "ray_spacing": opts.ray_spacing_km * 1e3,
            "ray_width": (opts.ray_width_km or opts.ray_spacing_km) * 1e3,
            "ray_bin_length": float(opts.ray_bin_m),
            "ice_mask_source": str((summ.get("ice_mask") or {}).get("method", "none")),
            "propagation_bearing": _f(pb),
            "processing_software": "s1_ice_swell %s (Python %d.%d, NumPy %s)"
                                   % (__version__, sys.version_info[0], sys.version_info[1],
                                      np.__version__),
            "processing_version": __version__,
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "history": "%s: python -m s1_ice_swell.netcdf %s"
                       % (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          os.path.basename(os.path.normpath(run_dir))),
        }
        for k, v in g.items():
            nc.setncattr(k, v)
    finally:
        nc.close()
    return path


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _footprint(maps):
    if maps is None or maps.lat is None:
        return ""
    la, lo = maps.lat, maps.lon
    edge = [(la[0, j], lo[0, j]) for j in range(0, la.shape[1], max(1, la.shape[1] // 20))]
    edge += [(la[i, -1], lo[i, -1]) for i in range(0, la.shape[0], max(1, la.shape[0] // 20))]
    edge += [(la[-1, j], lo[-1, j]) for j in range(la.shape[1] - 1, -1, -max(1, la.shape[1] // 20))]
    edge += [(la[i, 0], lo[i, 0]) for i in range(la.shape[0] - 1, -1, -max(1, la.shape[0] // 20))]
    edge.append(edge[0])
    return "POLYGON((" + ",".join("%.4f %.4f" % (b, a) for a, b in edge) + "))"


def build_parser():
    p = argparse.ArgumentParser(prog="python -m s1_ice_swell.netcdf", description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("-o", "--output", help="output file (default RUN_DIR/<scene>.nc)")
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--lmin", type=float, default=200.0)
    p.add_argument("--lmax", type=float, default=500.0)
    p.add_argument("--threshold", type=float, default=3.0)
    p.add_argument("--dir-window", type=float, default=30.0)
    p.add_argument("--wl-envelope", type=float, default=1.0)
    p.add_argument("--wl-smooth", type=float, default=1.5)
    p.add_argument("--wl-threshold", type=float, default=4.0)
    p.add_argument("--wl-min-cluster", type=int, default=6)
    p.add_argument("--ray-spacing-km", type=float, default=5.0)
    p.add_argument("--ray-width-km", type=float, default=None)
    p.add_argument("--ray-bin-m", type=float, default=500.0)
    p.add_argument("--att-edge-buffer-m", type=float, default=1000.0)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    summ = json.load(open(os.path.join(a.run_dir, "summary.json")))
    name = os.path.splitext(summ.get("source", "scene"))[0].replace("_COG", "")
    k = int(summ.get("system", 1))
    out = a.output or os.path.join(a.run_dir, "%s_swell%s.nc" % (name, "" if k == 1 else "_sys%d" % k))
    write_netcdf(a.run_dir, out, a)
    print("written", out, "%.1f MB" % (os.path.getsize(out) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
