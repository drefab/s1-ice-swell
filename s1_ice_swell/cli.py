"""Command line interface: ``python -m s1_ice_swell INPUT -o OUTDIR``."""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from .analysis import AnalysisConfig, analyze_scene, fit_attenuation, scene_axes, summarize
from .io import ArrayScene, load_mask, open_scene
from .spectral import SpectralConfig

CSV_FIELDS = ["tile_id", "tile_row", "tile_col", "row", "col", "x_km", "y_km", "lat", "lon",
              "incidence", "valid_fraction", "ice_fraction", "ice_edge_distance_m", "sigma0_db",
              "sigma0_cv", "skipped", "detected", "peak_ratio", "snr_db", "wavelength",
              "wavenumber_rad", "dir_img", "dir_geo", "k_spread_rel", "dir_spread",
              "wave_energy", "amplitude", "band_excess_energy", "total_variance", "region_bins", "elongation",
              "azimuth_cutoff_m", "n_segments", "excluded_fraction", "skip_reason"]


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def write_csv(tiles, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for t in tiles:
            w.writerow({k: ("" if _clean(t.get(k)) is None else _clean(t.get(k))) for k in CSV_FIELDS})


RAY_FIELDS = ["ray", "offset_km", "ok", "n_cells", "n_bins", "length_km", "alpha", "alpha_lo",
              "alpha_hi", "alpha_per_km", "alpha_amplitude", "e_folding_km", "spearman_rho",
              "spearman_p", "start_latlon", "end_latlon"]


def write_rays_csv(rays, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RAY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rays:
            w.writerow({k: ("" if _clean(r.get(k)) is None else _clean(r.get(k)))
                        for k in RAY_FIELDS})


def write_geojson(tiles, path):
    feats = [{"type": "Feature",
              "geometry": {"type": "Point", "coordinates": [t["lon"], t["lat"]]},
              "properties": _clean({k: t.get(k) for k in CSV_FIELDS if k not in ("lat", "lon")})}
             for t in tiles if np.isfinite(t["lat"])]
    if feats:
        with open(path, "w") as fh:
            json.dump({"type": "FeatureCollection", "features": feats}, fh)
    return bool(feats)


def build_parser():
    p = argparse.ArgumentParser(
        prog="s1_ice_swell",
        description="Detect and quantify wave patterns in sea ice on Sentinel-1 IW images.")
    p.add_argument("input", nargs="?", help="SAFE directory, sigma0 GeoTIFF or .npy array")
    p.add_argument("-o", "--outdir", default="s1_ice_swell_out")
    p.add_argument("--synthetic", action="store_true", help="run on a synthetic test scene")
    p.add_argument("--pol", help="polarisation for SAFE input (default HH, else VV)")
    p.add_argument("--pixel-spacing", type=float, nargs=2, metavar=("DY", "DX"),
                   help="pixel spacing (m) if it cannot be read from the input")
    p.add_argument("--units", choices=["auto", "linear", "db"], default="auto",
                   help="units of a GeoTIFF input")
    p.add_argument("--radar-geometry", action="store_true",
                   help="GeoTIFF is in GRD geometry (rows=azimuth): enables azimuth cut-off")
    p.add_argument("--ice-mask",
                   help="ice mask: a file (.npy/.tif, 1=ice, any resolution, same footprint), "
                        "or 'auto' (SAFE only: cross-pol, cross/co-pol ratio and azimuth "
                        "cut-off), or 'auto-xpol' (no cut-off, ~20x faster)")
    p.add_argument("--ice-edge", help="reference ice-edge line (GeoJSON) to validate an auto mask")
    p.add_argument("--sic", help="passive-microwave sea-ice concentration NetCDF (e.g. AMSR2 ASI "
                                 "6.25 km) used as a prior by the auto ice mask")
    p.add_argument("--min-ice-fraction", type=float, default=None,
                   help="skip tiles with less ice (open ocean); default 0.5 with an ice mask")
    p.add_argument("--include-ocean", action="store_true",
                   help="with an ice mask, still analyse open-ocean tiles and wavelet cells")
    p.add_argument("--tile", type=int, default=1024,
                   help="tile size (px): 1024 = 10 km, 512 = 5 km, 200 = 2 km at 10 m spacing")
    p.add_argument("--step", type=int, help="tile step (px), default = tile size")
    p.add_argument("--sub", type=int, default=None,
                   help="Welch sub-window (px); default: tile/2 for tiles >= 1024 px, else tile")
    p.add_argument("--lmin", type=float, default=200.0, help="min swell wavelength kept (m)")
    p.add_argument("--lmax", type=float, default=500.0, help="max swell wavelength kept (m)")
    p.add_argument("--threshold", type=float, default=3.0, help="peak/background ratio threshold")
    p.add_argument("--dir-window", type=float, default=30.0,
                   help="search the spectral peak (and wavelet bank) only within +/- this many "
                        "degrees of the median wave axis; <=0 disables")
    p.add_argument("--axis-mask", type=int, default=0,
                   help="mask spectral axes +/- N bins (stripe artefacts); -1 disables")
    w = p.add_argument_group("wavelet sub-tile tracking")
    w.add_argument("--wavelet", action="store_true",
                   help="follow the main swell continuously with a Morlet wavelet bank")
    w.add_argument("--wl-step", type=int, default=16, help="output grid step (px, even)")
    w.add_argument("--wl-block", type=int, default=2048, help="processing block (px)")
    w.add_argument("--wl-threshold", type=float, default=4.0, help="local SNR threshold")
    w.add_argument("--wl-dir-range", type=float, default=None,
                   help="+/- degrees of the wavelet bank around the median wave axis "
                        "(default: --dir-window); <=0 for all directions")
    w.add_argument("--wl-envelope", type=float, default=1.0,
                   help="Morlet envelope std in wavelengths (smaller = finer, noisier)")
    w.add_argument("--wl-smooth", type=float, default=1.5,
                   help="smoothing of wavelet energies, in wavelengths")
    w.add_argument("--wl-band-margin", type=float, default=1.25,
                   help="wavelet scales limited to the energy-weighted 10-90 %% range of the tile "
                        "peak wavelengths, widened by this factor on each side (within "
                        "--lmin/--lmax); <=1 uses the full --lmin/--lmax band")
    a = p.add_argument_group("attenuation fits")
    a.add_argument("--att-min-ice-fraction", type=float, default=0.99,
                   help="with an ice mask, tiles less ice-covered (mixed edge tiles) are left out "
                        "of the attenuation fits")
    a.add_argument("--att-edge-buffer-m", type=float, default=1000.0,
                   help="wavelet cells closer to the ice edge are left out of the fits")
    a.add_argument("--att-cutoff-quantile", type=float, default=None,
                   help="opt-in: keep only tiles with azimuth cut-off <= this quantile (can bias "
                        "alpha low: the cut-off grows with wave energy)")
    r = p.add_argument_group("attenuation along rays")
    r.add_argument("--ray-spacing-km", type=float, default=5.0, help="distance between rays")
    r.add_argument("--ray-width-km", type=float, default=None, help="strip width (default spacing)")
    r.add_argument("--ray-bin-m", type=float, default=500.0,
                   help="along-ray bin (wavelet maps; tiles use the tile size)")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--sic-coast-buffer-km", type=float, default=6.0,
                   help="ignore the passive-microwave SIC within this distance of land (land "
                        "spillover); 0 keeps it everywhere")
    m = p.add_argument_group("several swell systems")
    m.add_argument("--max-systems", type=int, default=2,
                   help="follow up to N swell systems (other spectral peaks outside the direction "
                        "window of the ones already found); 1 = dominant system only")
    m.add_argument("--system-min-tiles", type=int, default=20,
                   help="a further system needs at least this many detected tiles")
    m.add_argument("--system-min-fraction", type=float, default=0.10,
                   help="... and at least this fraction of the analysed tiles")
    m.add_argument("--system-min-energy", type=float, default=0.05,
                   help="... and a total wave energy of at least this fraction of the dominant one")
    m.add_argument("--system-min-angle", type=float, default=45.0,
                   help="a further system must differ in axis by at least this (deg) from the "
                        "retained ones ...")
    m.add_argument("--system-min-wavelength-ratio", type=float, default=1.2,
                   help="... or in median wavelength by at least this ratio")
    p.add_argument("--plot-scale", type=float, default=1.0,
                   help="resolution factor of overview.png and swell_*.png (2 = twice as wide)")
    p.add_argument("--overview-factor", type=int, default=16,
                   help="block-averaging factor of the SAR quick-look under the maps "
                        "(16 = 160 m at 10 m spacing; 8 = 80 m)")
    return p


def wavelet_band(detected, lmin, lmax, margin, q=(0.1, 0.9), min_octaves=0.5):
    """Wavelength band of the wavelet bank around the tile peak wavelengths.

    Energy-weighted q-quantiles of the detected tiles' peak wavelengths, widened by
    ``margin`` on each side, kept within [lmin, lmax] and at least ``min_octaves`` wide
    (so that the best filter is not on the bank border). ``margin`` <= 1 or no detection
    returns the full band.
    """
    import numpy as np

    lam = np.array([t["wavelength"] for t in detected if lmin <= t["wavelength"] <= lmax], float)
    if margin <= 1 or lam.size == 0:
        return (lmin, lmax)
    w = np.array([t["wave_energy"] for t in detected if lmin <= t["wavelength"] <= lmax], float)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() <= 0:
        w = np.ones_like(lam)
    o = np.argsort(lam)
    c = np.cumsum(w[o]) / w.sum()
    lo, hi = (float(lam[o][min(np.searchsorted(c, x), lam.size - 1)]) for x in q)
    lo, hi = lo / margin, hi * margin
    width = 2 ** min_octaves
    if hi / lo < width:  # centre a minimum-width band on the geometric mean
        g = np.sqrt(lo * hi)
        lo, hi = g / np.sqrt(width), g * np.sqrt(width)
    lo, hi = max(lo, lmin), min(hi, lmax)
    if hi / lo < width:  # pushed against a bound: extend on the other side
        lo, hi = (lo, min(lo * width, lmax)) if lo == lmin else (max(hi / width, lmin), hi)
    return (round(lo, 1), round(hi, 1))


def _process_system(result, outdir, scene, args, cfg, im, ice_mask, axes, truth, line=None):
    """Wavelet tracking, attenuation, rays, files and plots of one swell system."""
    maps = None
    if args.wavelet:
        from .wavelet import WaveletConfig, track_swell

        wrange = args.wl_dir_range if args.wl_dir_range is not None else args.dir_window
        lo_k, hi_k = result.config.spectral.wavelength_min, result.config.spectral.wavelength_max
        wband = wavelet_band(result.detected(), lo_k, hi_k, args.wl_band_margin)
        if wband != (lo_k, hi_k):
            print("wavelet bank limited to %.0f-%.0f m (tile peak wavelengths)" % wband)
        wcfg = WaveletConfig(wavelength_range=wband, out_step=args.wl_step,
                             block_size=args.wl_block, snr_threshold=args.wl_threshold,
                             dir_half_range=wrange if wrange > 0 else None,
                             envelope_wavelengths=args.wl_envelope,
                             smooth_wavelengths=args.wl_smooth)
        if result.detected():
            wcfg.ice_only = not args.include_ocean
            maps = track_swell(scene, result, wcfg, ice_mask=ice_mask,
                               main_dir_deg=result.median_axis_img,
                               exclude_mask=im.land if im is not None else None)
            det = max(result.detected(), key=lambda t: t["peak_ratio"])
            ts = cfg.tile_size
            crest = None
            if not args.no_plots:
                from .wavelet import bandpass

                r0, c0 = int(det["row"] - ts / 2), int(det["col"] - ts / 2)
                crest = (bandpass(scene, r0, c0, ts, ts, wcfg, maps.main_dir_img), (r0, c0),
                         det["tile_id"])
        else:
            print("wavelet tracking skipped: no swell partition in %g-%g m" % (lo_k, hi_k))
    att = dict(min_ice_fraction=args.att_min_ice_fraction, cutoff_quantile=args.att_cutoff_quantile)
    fit = fit_attenuation(result, geo_axes=axes, **att)
    summary = summarize(result)
    summary["attenuation"] = {k: v for k, v in fit.items() if k not in ("x", "lnE")}
    summary["meta"] = result.meta
    summary["source"] = getattr(scene, "safe_name", scene.name)
    if truth:
        summary["synthetic_truth"] = truth
    val = None
    summary["system"] = result.system
    summary["band_m"] = [result.config.spectral.wavelength_min, result.config.spectral.wavelength_max]
    if im is not None:
        if result.system == 1:
            im.save(os.path.join(outdir, "ice_mask.npz"))
        summary["ice_mask"] = {"method": im.method_used, "ice_fraction": im.ice_fraction(),
                               "classifier": im.gmm, "grid_step_px": im.step}
        if args.ice_edge:
            from .icemask import load_edge_line, validate_against_edge

            line = load_edge_line(args.ice_edge)
            val = validate_against_edge(im, *line)
            summary["ice_mask"]["validation"] = {k: v for k, v in val.items()
                                                 if k not in ("reference", "scored", "distance_m")}
    wfit = None
    if maps is not None:
        from .wavelet import fit_profile_attenuation, summarize_maps

        wfit = fit_profile_attenuation(maps, geo_axes=axes, edge_buffer_m=args.att_edge_buffer_m)
        summary["wavelet"] = summarize_maps(maps)
        summary["wavelet"]["attenuation"] = {k: v for k, v in wfit.items()
                                             if k not in ("x", "lnE", "bin_counts")}
        maps.save(os.path.join(outdir, "swell_maps.npz"))

    # attenuation along parallel rays (wavelet maps if available, else tiles)
    from .rays import add_latlon, rays_from_maps, rays_from_tiles, resolve_propagation

    if maps is not None:
        from .wavelet import fit_profile_attenuation as _fp

        prop = resolve_propagation(_fp(maps, use_ice_distance=False), maps.main_dir_img)
    else:
        prop = resolve_propagation(fit_attenuation(result, use_ice_distance=False, **att),
                                   result.median_axis_img)
    rays = []
    if prop is not None:
        kw = dict(spacing_km=args.ray_spacing_km, width_km=args.ray_width_km)
        rays = rays_from_maps(maps, prop, bin_m=args.ray_bin_m,
                              edge_buffer_m=args.att_edge_buffer_m, **kw) if maps is not None \
            else rays_from_tiles(result, prop, **att, **kw)
        add_latlon(rays, scene)
    good = [r for r in rays if r.get("ok")]
    summary["rays"] = {"source": "wavelet maps" if maps is not None else "tiles",
                       "propagation_dir_img": prop, "spacing_km": args.ray_spacing_km,
                       "n_rays": len(rays), "n_fitted": len(good)}
    if good:
        a = np.array([r["alpha_per_km"] for r in good])
        summary["rays"]["alpha_per_km"] = {"median": float(np.median(a)), "min": float(a.min()),
                                           "max": float(a.max())}
    write_rays_csv(rays, os.path.join(outdir, "rays.csv"))

    from .replot import save_quicklook

    save_quicklook(os.path.join(outdir, "quicklook.npz"), result)  # for s1_ice_swell.replot
    write_csv(result.tiles, os.path.join(outdir, "tiles.csv"))
    write_geojson(result.tiles, os.path.join(outdir, "tiles.geojson"))
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(_clean(summary), fh, indent=2)

    if not args.no_plots:
        from . import plotting

        plotting.plot_overview(result, os.path.join(outdir, "overview.png"),
                              scale=args.plot_scale)
        if im is not None and result.system == 1:
            plotting.plot_ice_mask(im, os.path.join(outdir, "ice_mask.png"),
                                   edge_line=line if args.ice_edge else None, validation=val,
                                   title=result.name)
        plotting.plot_maps(result, os.path.join(outdir, "maps.png"))
        plotting.plot_spectra(result, os.path.join(outdir, "spectra.png"))
        plotting.plot_attenuation(fit, os.path.join(outdir, "attenuation.png"))
        if maps is not None:
            plotting.plot_swell_maps(maps, result, os.path.join(outdir, "swell"),
                                    scale=args.plot_scale)
            plotting.plot_attenuation(wfit, os.path.join(outdir, "attenuation_wavelet.png"),
                                      point_label="%g m bins (median)" % wfit.get("bin_m", 0))
            (sig, sw), org, tid = crest
            plotting.plot_crests(sig, sw, org, scene.spacing,
                                 os.path.join(outdir, "crests_tile%d.png" % tid),
                                 title="tile %d: swell crests %g-%g m" % (tid, *wcfg.wavelength_range))

        if good:
            plotting.plot_rays_map(rays, result, os.path.join(outdir, "rays_map.png"))
            plotting.plot_ray_profiles(rays, os.path.join(outdir, "rays_profiles.png"))

    if im is not None:
        print("ice mask: %s, ice fraction %.2f%s" % (
            im.method_used, im.ice_fraction(),
            ", agreement with reference %.1f %%" % (100 * val["accuracy"]) if val else ""))
    print("tiles analysed: %d, with waves: %d; skipped: %s" % (
        summary["n_analysed"], summary["n_detected"],
        ", ".join("%d %s" % (n, r) for r, n in summary["n_skipped"].items()) or "none"))
    if maps is not None and maps.tile_grid.get("blocks_skipped"):
        print("wavelet blocks skipped (no ice): %d/%d"
              % (maps.tile_grid["blocks_skipped"], maps.tile_grid["blocks"]))
    if "wavelength" in summary:
        print("median peak wavelength: %.0f m" % summary["wavelength"]["median"])
    if fit.get("ok"):
        print("energy attenuation (tiles): %.3g 1/m  (95%% CI %.3g..%.3g, e-folding %.1f km, n=%d%s)"
              % (fit["alpha"], fit["alpha_lo"], fit["alpha_hi"], fit["e_folding_km"], fit["n"],
                 "".join("; %d excluded: %s" % (n, k) for k, n in fit.get("excluded", {}).items())))
    if maps is not None:
        ws = summary["wavelet"]
        print("wavelet: %d swell cells (%.0f km2), median local wavelength %s m"
              % (ws["n_swell_cells"], ws["swell_area_km2"],
                 "%.0f" % ws["wavelength"]["median"] if "wavelength" in ws else "-"))
        if wfit.get("ok"):
            print("energy attenuation (wavelet): %.3g 1/m  (95%% CI %.3g..%.3g, e-folding %.1f km)"
                  % (wfit["alpha"], wfit["alpha_lo"], wfit["alpha_hi"], wfit["e_folding_km"]))
    if good:
        print("rays: %d/%d fitted, alpha %.3f..%.3f 1/km (median %.3f)"
              % (len(good), len(rays), a.min(), a.max(), np.median(a)))
    print("results written to %s" % os.path.abspath(outdir))
    return summary


def _find_systems(result, scene, args, ice_mask):
    """Other significant swell systems (see --max-systems)."""
    from .analysis import axial_median, find_secondary_system, reanalyze_system

    def energy(r):
        return float(np.nansum([t["wave_energy"] for t in r.detected()]))

    n_an = sum(1 for t in result.tiles if not t.get("skipped"))
    e1 = energy(result)
    det1 = result.detected()
    systems = [dict(system=1, axis_img=float(result.median_axis_img),
                    wavelength_median=float(np.median([t["wavelength"] for t in det1])),
                    band_m=[args.lmin, args.lmax], n_detected=len(det1), energy_ratio=1.0,
                    retained=True, outdir=".")]
    results, known = [result], [result.median_axis_img]
    hw = args.dir_window if args.dir_window > 0 else 30.0
    for k in range(2, args.max_systems + 1):
        cand = find_secondary_system(result, known, hw)
        if cand is None:
            break
        lam = cand["wavelength"]
        band = (max(args.lmin, lam / 1.35), min(args.lmax, lam * 1.35))
        rk = reanalyze_system(result, scene, cand["axis_img"], band, hw, ice_mask, system=k)
        det = rk.detected()
        if det:
            rk.median_axis_img = axial_median([t["dir_img"] for t in det])
        ek = energy(rk)
        # a distinct system: far enough in direction from the retained ones, or a clearly
        # different wavelength (else it is the same swell refracted / spread across the window)
        lam_k = float(np.median([t["wavelength"] for t in det])) if det else lam
        ax_k = rk.median_axis_img if det else cand["axis_img"]
        dang = min(float(abs((ax_k - r.median_axis_img + 90.0) % 180.0 - 90.0)) for r in results)
        wl_ratio = min(max(lam_k, float(np.median([t["wavelength"] for t in r.detected()])))
                       / min(lam_k, float(np.median([t["wavelength"] for t in r.detected()])))
                       for r in results)
        distinct = dang >= args.system_min_angle or wl_ratio >= args.system_min_wavelength_ratio
        ok = (distinct and len(det) >= max(args.system_min_tiles, args.system_min_fraction * n_an)
              and e1 > 0 and ek >= args.system_min_energy * e1)
        systems.append(dict(system=k, axis_img=float(rk.median_axis_img if det else cand["axis_img"]),
                            peak_wavelength=lam, band_m=list(band),
                            mean_log10_ratio=cand["mean_log10_ratio"], n_detected=len(det),
                            energy_ratio=ek / e1 if e1 > 0 else float("nan"), retained=bool(ok),
                            angle_to_retained_deg=dang, wavelength_ratio=wl_ratio,
                            distinct=bool(distinct),
                            outdir="system%d" % k))
        if not ok:
            break
        results.append(rk)
        # exclude both the mean-spectrum peak axis and the axis the tiles converged to
        known += [cand["axis_img"], rk.median_axis_img]
    return results, systems


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.input and not args.synthetic:
        build_parser().error("give an INPUT or --synthetic")
    os.makedirs(args.outdir, exist_ok=True)

    ice_mask, truth = None, None
    if args.synthetic:
        from .synthetic import synthetic_geo, synthetic_scene

        sigma0, ice_mask, truth = synthetic_scene(wavelength=220.0, wavelength_end=360.0)
        truth.pop("wavelength_map")
        scene = ArrayScene(sigma0, (10.0, 10.0), geo_func=synthetic_geo(sigma0.shape),
                           name="synthetic")
    else:
        scene = open_scene(args.input, polarisation=args.pol, pixel_spacing=args.pixel_spacing,
                           units=args.units, radar_geometry=args.radar_geometry)
    im = None
    if args.ice_mask in ("auto", "auto-xpol"):
        from .icemask import IceMaskConfig, cross_polarisation, estimate_ice_mask
        from .io import SafeScene

        if not isinstance(scene, SafeScene):
            build_parser().error("--ice-mask auto needs a SAFE product with a cross-pol band")
        cross = cross_polarisation(SafeScene.polarisations(args.input), scene.polarisation)
        if cross is None:
            build_parser().error("no cross-pol band in %s" % args.input)
        print("ice mask: %s (noise-corrected %s and %s/%s ratio%s)"
              % (args.ice_mask, cross.upper(), cross.upper(), scene.polarisation.upper(),
                 ", azimuth cut-off from %s" % scene.polarisation.upper()
                 if args.ice_mask == "auto" else ""))
        # noise-corrected co-pol too: over calm water at far range it nears the noise floor,
        # which would bias the cross/co-pol ratio
        with SafeScene(args.input, cross, denoise=True) as xs, \
                SafeScene(args.input, scene.polarisation, denoise=True) as cs:
            sic = None
            if args.sic:
                from .icemask import load_sic

                sic = load_sic(args.sic)
            im = estimate_ice_mask(cs, xs, IceMaskConfig(compute_cutoff=args.ice_mask == "auto",
                                                             sic_coast_buffer_km=args.sic_coast_buffer_km),
                                   sic=sic)
        # land and no-data are not open water: the ice edge is the ice / open-water boundary
        ice_mask = im.mask | ~im.valid
    elif args.ice_mask:
        ice_mask = load_mask(args.ice_mask)

    cfg = AnalysisConfig(
        tile_size=args.tile, step=args.step, overview_factor=args.overview_factor,
        min_ice_fraction=(args.min_ice_fraction if args.min_ice_fraction is not None
                          else (0.5 if ice_mask is not None and not args.include_ocean else 0.0)),
        dir_window=args.dir_window if args.dir_window > 0 else None,
        spectral=SpectralConfig(sub_size=args.sub, wavelength_min=args.lmin,
                                wavelength_max=args.lmax, peak_ratio_threshold=args.threshold,
                                axis_mask_bins=args.axis_mask))
    print("scene %s: %d x %d px, spacing %.1f x %.1f m"
          % (scene.name, scene.shape[0], scene.shape[1], scene.spacing[0], scene.spacing[1]))
    with scene:
        result = analyze_scene(scene, cfg, ice_mask=ice_mask,
                               exclude_mask=im.land if im is not None else None)
        axes = scene_axes(scene)
        results, systems = [result], []
        if args.max_systems > 1 and result.detected():
            results, systems = _find_systems(result, scene, args, ice_mask)
        line = None
        if im is not None and args.ice_edge:
            from .icemask import load_edge_line

            line = load_edge_line(args.ice_edge)
        for res in results:
            out = args.outdir if res.system == 1 else os.path.join(args.outdir, "system%d" % res.system)
            os.makedirs(out, exist_ok=True)
            if res.system > 1:
                print("--- swell system %d (axis %.0f deg image, %g-%g m) -> %s"
                      % (res.system, res.median_axis_img, res.config.spectral.wavelength_min,
                         res.config.spectral.wavelength_max, out))
            _process_system(res, out, scene, args, cfg, im, ice_mask, axes, truth, line)
    if systems:
        top = os.path.join(args.outdir, "summary.json")
        with open(top) as fh:
            s1 = json.load(fh)
        s1["systems"] = systems
        with open(top, "w") as fh:
            json.dump(_clean(s1), fh, indent=2)
        print("swell systems: " + "; ".join(
            "%d: axis %.0f deg, %.0f m, %d tiles, energy x%.2f%s"
            % (q["system"], q["axis_img"], q.get("peak_wavelength", q.get("wavelength_median", 0)),
               q["n_detected"], q["energy_ratio"], "" if q["retained"] else " (not significant)")
            for q in systems))
    return 0
