"""Redraw figures from a finished run, without redoing the processing.

    python -m s1_ice_swell.replot OUTDIR [--input SAFE_or_TIFF] [--title TEXT] [--plots ...]

The run's ``tiles.csv``, ``summary.json`` and ``swell_maps.npz`` hold everything the
figures need except the SAR quick-look in the background. That comes from
``quicklook.npz``, which runs save. For older output folders without it, pass
``--input``: the quick-look is rebuilt by reading the image (no spectra, no wavelets,
a few minutes for a full scene) and cached in ``quicklook.npz`` for next time.

``--title`` replaces the scene (SAFE) name in the figure titles; the default (empty)
removes it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

from .analysis import AnalysisConfig, SceneResult, corner_latlon
from .spectral import SpectralConfig

INT_FIELDS = ("tile_id", "tile_row", "tile_col", "region_bins", "n_segments")
BOOL_FIELDS = ("detected", "skipped")


# ---------------------------------------------------------------------------
# quick-look
# ---------------------------------------------------------------------------

def build_quicklook(scene, factor=16, strip=2048, progress=True):
    """Block-averaged sigma0 (dB) quick-look and its corner lat/lon, read strip by strip."""
    H, W = scene.shape
    gh, gw = int(np.ceil(H / factor)), int(np.ceil(W / factor))
    ssum, cnt = np.zeros((gh, gw)), np.zeros((gh, gw))
    strip = max(strip // factor, 1) * factor
    for r0 in range(0, H, strip):
        if progress:
            sys.stderr.write("\rquick-look: rows %d/%d" % (min(r0 + strip, H), H))
        x = scene.read(r0, 0, min(strip, H - r0), W)
        ok = np.isfinite(x) & (x > 0)
        rb = np.arange(r0, r0 + x.shape[0]) // factor
        cb = np.arange(W) // factor
        ids = ((rb - rb[0])[:, None] * gw + cb[None, :])[ok]
        n = rb[-1] - rb[0] + 1
        ssum[rb[0]:rb[0] + n] += np.bincount(ids, weights=x[ok], minlength=n * gw).reshape(n, gw)
        cnt[rb[0]:rb[0] + n] += np.bincount(ids, minlength=n * gw).reshape(n, gw)
    if progress:
        sys.stderr.write("\n")
    with np.errstate(all="ignore"):
        ov = np.where(cnt > 0, 10 * np.log10(ssum / cnt), np.nan).astype(np.float32)
    lat, lon = corner_latlon(scene, ov.shape, factor)
    return ov, lat, lon


def save_quicklook(path, result):
    d = dict(overview=result.overview, factor=result.overview_factor,
             shape=np.array(result.shape), spacing=np.array(result.spacing))
    if result.overview_lat is not None:
        d.update(lat=result.overview_lat, lon=result.overview_lon)
    np.savez_compressed(path, **d)


# ---------------------------------------------------------------------------
# rebuild results from the output folder
# ---------------------------------------------------------------------------

def _parse(v, key):
    if key in BOOL_FIELDS:
        return v == "True"
    if v == "":
        return np.nan if key not in INT_FIELDS else -1
    if key in INT_FIELDS:
        return int(float(v))
    try:
        return float(v)
    except ValueError:
        return v


def load_tiles(path):
    with open(path) as fh:
        return [{k: _parse(v, k) for k, v in row.items()} for row in csv.DictReader(fh)]


def load_result(outdir, ql, name=""):
    tiles = load_tiles(os.path.join(outdir, "tiles.csv"))
    summ = json.load(open(os.path.join(outdir, "summary.json")))
    t0 = min(tiles, key=lambda t: (t["tile_row"], t["tile_col"]))
    ts = int(round(2 * t0["row"]))                       # first tile starts at row 0
    rows = sorted({t["row"] for t in tiles})
    step = int(round(rows[1] - rows[0])) if len(rows) > 1 else ts
    wl = summ.get("wavelet", {}).get("wavelength_range_m", [200.0, 400.0])
    dw = summ.get("dir_window_deg", 30.0)
    cfg = AnalysisConfig(tile_size=ts, step=None if step == ts else step,
                         overview_factor=int(ql["factor"]), dir_window=dw,
                         spectral=SpectralConfig(wavelength_min=wl[0], wavelength_max=wl[1]))
    return SceneResult(
        tiles=tiles, overview=ql["overview"], overview_factor=int(ql["factor"]),
        spacing=tuple(ql["spacing"]), shape=tuple(int(v) for v in ql["shape"]), config=cfg,
        spectra={}, name=name, meta=summ.get("meta", {}),
        overview_lat=ql.get("lat"), overview_lon=ql.get("lon"),
        median_axis_img=summ.get("median_axis_img_pass1", np.nan))


def _centres_to_corners(a):
    """Corner grid (n+1, m+1) from a grid of cell centres, by linear extrapolation."""
    p = np.pad(a, 1, mode="edge").astype(float)
    p[0], p[-1] = 2 * p[1] - p[2], 2 * p[-2] - p[-3]
    p[:, 0], p[:, -1] = 2 * p[:, 1] - p[:, 2], 2 * p[:, -2] - p[:, -3]
    return 0.25 * (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:])


def load_maps(path):
    from .wavelet import SwellMaps, WaveletConfig

    z = np.load(path)
    lat = lon = None
    if "lat" in z:
        lat = _centres_to_corners(z["lat"])
        lon0 = z["lon"][np.isfinite(z["lon"])][0]
        lon = (_centres_to_corners((z["lon"] - lon0 + 180) % 360 - 180) + lon0 + 180) % 360 - 180
    step = int(z["step"])
    shape = z["energy"].shape
    sp = tuple(z["spacing"])
    cfg = WaveletConfig(wavelength_range=tuple(z["wavelength_range"]), out_step=step)
    return SwellMaps(energy=z["energy"], amplitude=z["amplitude"], snr=z["snr"],
                     wavelength=z["wavelength"], dir_img=z["dir_img"], dir_geo=z["dir_geo"],
                     mask=z["mask"], ice_distance=z["ice_distance"] if "ice_distance" in z else None,
                     step=step, spacing=sp, shape=(shape[0] * step, shape[1] * step), config=cfg,
                     main_dir_img=np.nan, lat=lat, lon=lon)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

PLOTS = ("overview", "maps", "swell_amplitude", "swell_wavelength", "swell_direction",
         "swell_snr")


def main(argv=None):
    p = argparse.ArgumentParser(prog="s1_ice_swell.replot", description=__doc__.split("\n\n")[0])
    p.add_argument("outdir", help="output folder of a previous s1_ice_swell run")
    p.add_argument("--input", help="SAFE/GeoTIFF of that run (only if quicklook.npz is missing)")
    p.add_argument("--pol", help="polarisation used in the run (SAFE)")
    p.add_argument("--title", default="", help="text replacing the scene name (default: none)")
    p.add_argument("--plots", nargs="+", choices=PLOTS, default=["overview", "swell_amplitude"])
    p.add_argument("--plot-scale", type=float, default=1.0,
                   help="resolution factor of overview and swell plots (2 = twice as wide)")
    p.add_argument("--plot-dir", help="write the plots to this folder (default: the run folder)")
    p.add_argument("--no-ice-edge", action="store_true",
                   help="with --ice-outline: draw the swell limit only, not the ice edge")
    p.add_argument("--ice-outline", action="store_true",
                   help="draw the ice-mask outline (ice_mask.npz of the run) in white")
    args = p.parse_args(argv)

    from . import plotting

    qpath = os.path.join(args.outdir, "quicklook.npz")
    if os.path.exists(qpath):
        z = np.load(qpath)
        ql = {k: z[k] for k in z.files}
    elif args.input:
        from .io import open_scene

        with open_scene(args.input, polarisation=args.pol) as scene:
            ov, lat, lon = build_quicklook(scene)
            ql = dict(overview=ov, factor=16, shape=np.array(scene.shape),
                      spacing=np.array(scene.spacing))
            if lat is not None:
                ql.update(lat=lat, lon=lon)
        np.savez_compressed(qpath, **ql)
        print("quick-look cached in %s" % qpath)
    else:
        p.error("%s not found: pass --input with the SAFE/GeoTIFF of the run" % qpath)

    result = load_result(args.outdir, ql, name=args.title)
    pdir = args.plot_dir or args.outdir
    os.makedirs(pdir, exist_ok=True)
    ice = None
    if args.ice_outline:
        for cand in (args.outdir, os.path.dirname(os.path.normpath(args.outdir))):
            ice = plotting.load_ice_outline(os.path.join(cand, "ice_mask.npz"),
                                            os.path.join(args.outdir, "swell_maps.npz"))
            if ice is not None:
                break
    done = []
    if "overview" in args.plots:
        f = os.path.join(pdir, "overview.png")
        plotting.plot_overview(result, f, title=args.title, scale=args.plot_scale, ice=ice,
                               ice_edge=not args.no_ice_edge)
        done.append(f)
    if "maps" in args.plots:
        f = os.path.join(pdir, "maps.png")
        plotting.plot_maps(result, f)
        done.append(f)
    swell = [w.split("_", 1)[1] for w in args.plots if w.startswith("swell_")]
    if swell:
        mpath = os.path.join(args.outdir, "swell_maps.npz")
        if not os.path.exists(mpath):
            p.error("swell plots need %s (run with --wavelet)" % mpath)
        maps = load_maps(mpath)
        done += plotting.plot_swell_maps(maps, result, os.path.join(pdir, "swell"),
                                         which=swell, scale=args.plot_scale, ice=ice)
    for f in done:
        print("written", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
