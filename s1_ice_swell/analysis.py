"""Scene tiling, per-tile wave retrieval and wave-attenuation fitting."""
from __future__ import annotations

import copy
import sys
import warnings
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy import ndimage, stats

from .io import EARTH_RADIUS, SceneReader
from .spectral import (SpectralConfig, _smoothed_and_masks, analyze_spectrum, azimuth_cutoff,
                       crop_spectrum, empty_result, preprocess, ring_background_profile,
                       welch_spectrum)


@dataclass
class AnalysisConfig:
    tile_size: int = 1024              # pixels (10.24 km for IW GRDH; 512 = 5 km, 200 = 2 km)
    step: Optional[int] = None         # tile step, default = tile_size (no overlap)
    min_valid_fraction: float = 0.9
    min_ice_fraction: float = 0.0      # used only when an ice mask is given
    overview_factor: int = 16          # block-averaging factor of the quick-look
    keep_spectra: int = 12             # store spectra of the N strongest detections
    # second pass: search the spectral peak only within +/- dir_window degrees of the
    # median wave axis of the first-pass detections (None = no direction constraint)
    dir_window: Optional[float] = 30.0
    spectral: SpectralConfig = field(default_factory=SpectralConfig)


@dataclass
class SceneResult:
    tiles: List[dict]
    overview: np.ndarray        # sigma0 (dB) quick-look
    overview_factor: int
    spacing: tuple
    shape: tuple
    config: AnalysisConfig
    spectra: dict               # tile id -> spectral arrays for plotting
    name: str = "scene"
    meta: dict = field(default_factory=dict)
    # lat/lon of the quick-look cell corners (overview.shape + 1), None if not georeferenced
    overview_lat: Optional[np.ndarray] = None
    overview_lon: Optional[np.ndarray] = None
    median_axis_img: float = float("nan")   # median wave axis of pass 1 (image deg, mod 180)
    crops: dict = field(default_factory=dict, repr=False)   # tile id -> cropped (kx, ky, P)
    system: int = 1             # swell system index (1 = the dominant one)

    def detected(self):
        return [t for t in self.tiles if t["detected"]]


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _enu_axes(scene: SceneReader, r, c, d=50):
    """Unit vectors (east, north) of the +col and +row image axes at (r, c).

    The finite-difference points stay inside the image (geolocation grids such as
    the SAFE annotation grid do not extrapolate): near the last row/column the
    difference is taken backwards.
    """
    H, W = scene.shape
    r = float(np.clip(r, 0, H - 1))
    c = float(np.clip(c, 0, W - 1))
    dr = d if r + d <= H - 1 else -d
    dc = d if c + d <= W - 1 else -d
    g = scene.geo([r, r, r + dr], [c, c + dc, c])
    if g is None or not np.all(np.isfinite(g[0])) or not np.all(np.isfinite(g[1])):
        return None
    lat, lon, _ = g
    m = np.pi / 180 * EARTH_RADIUS
    coslat = np.cos(np.radians(lat[0]))

    def unit(i, sign):
        dlon = (lon[i] - lon[0] + 180.0) % 360.0 - 180.0
        v = sign * np.array([dlon * m * coslat, (lat[i] - lat[0]) * m])
        return v / np.linalg.norm(v)

    return unit(1, np.sign(dc)), unit(2, np.sign(dr))


def image_to_bearing(axes, dir_img_deg):
    """Image direction (deg from +col towards +row) -> geographic bearing (deg from N, clockwise)."""
    if axes is None or not np.isfinite(dir_img_deg):
        return np.nan
    t = np.radians(dir_img_deg)
    v = np.cos(t) * axes[0] + np.sin(t) * axes[1]
    return float(np.degrees(np.arctan2(v[0], v[1])) % 360.0)


def axial_median(angles_deg):
    """Median of axial (mod 180) directions, in degrees [0, 180)."""
    a = np.asarray(angles_deg, float)
    if a.size == 0:
        return float("nan")
    m0 = axial_mean(a)
    d = (a - m0 + 90.0) % 180.0 - 90.0
    return float((m0 + np.median(d)) % 180.0)


def axial_mean(angles_deg, weights=None):
    """Mean of axial (mod 180) directions, in degrees [0, 180)."""
    a = np.radians(np.asarray(angles_deg) * 2.0)
    w = np.ones_like(a) if weights is None else np.asarray(weights)
    return float(np.degrees(np.arctan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum())) / 2.0 % 180.0)


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------

def _quicklook_add(ov_sum, ov_cnt, block, valid, r0, c0, f):
    """Add a block's valid pixels to the f x f quick-look sums (blocks need not be multiples of f)."""
    if not valid.any():
        return
    rb = (np.arange(r0, r0 + block.shape[0]) // f)
    cb = (np.arange(c0, c0 + block.shape[1]) // f)
    nrb, ncb = rb[-1] - rb[0] + 1, cb[-1] - cb[0] + 1
    ids = ((rb - rb[0])[:, None] * ncb + (cb - cb[0])[None, :])[valid]
    sl = (slice(rb[0], rb[0] + nrb), slice(cb[0], cb[0] + ncb))
    ov_sum[sl] += np.bincount(ids, weights=block[valid], minlength=nrb * ncb).reshape(nrb, ncb)
    ov_cnt[sl] += np.bincount(ids, minlength=nrb * ncb).reshape(nrb, ncb)


def analyze_scene(scene: SceneReader, cfg: Optional[AnalysisConfig] = None,
                  ice_mask: Optional[np.ndarray] = None, progress=True,
                  exclude_mask: Optional[np.ndarray] = None) -> SceneResult:
    """Run the tile-wise wave detection over a whole scene.

    ``ice_mask``: optional boolean array (True = sea ice) covering the scene at
    any resolution (it is scaled to the image). It provides the ice fraction of
    each tile and the distance of the tile centre from the ice edge.
    ``exclude_mask``: optional boolean array (True = exclude, e.g. land), any
    resolution; tiles more than half covered are skipped.
    """
    cfg = cfg or AnalysisConfig()
    scfg = cfg.spectral
    H, W = scene.shape
    dy, dx = scene.spacing
    ts = min(cfg.tile_size, H, W)
    step = cfg.step or ts
    f = cfg.overview_factor
    ov_shape = (int(np.ceil(H / f)), int(np.ceil(W / f)))
    ov_sum = np.zeros(ov_shape)
    ov_cnt = np.zeros(ov_shape)

    ice_dist = None
    if ice_mask is not None:
        mr, mc = ice_mask.shape[0] / H, ice_mask.shape[1] / W
        # distance (m) from each ice pixel to the nearest open-water pixel
        ice_dist = ndimage.distance_transform_edt(ice_mask, sampling=(dy / mr, dx / mc))

    rows0 = list(range(0, H - ts + 1, step))
    cols0 = list(range(0, W - ts + 1, step))
    ntot = len(rows0) * len(cols0)
    tiles, spec_store, crops = [], {}, {}
    kcrop = 2.0 / scfg.wavelength_min
    k = 0
    for i, r0 in enumerate(rows0):
        for j, c0 in enumerate(cols0):
            k += 1
            if progress:
                sys.stderr.write("\rtile %d/%d" % (k, ntot))
                sys.stderr.flush()
            tile = scene.read(r0, c0, ts, ts)
            rc, cc = r0 + ts / 2.0, c0 + ts / 2.0
            valid = np.isfinite(tile) & (tile > 0)
            vf = float(valid.mean())

            _quicklook_add(ov_sum, ov_cnt, tile, valid, r0, c0, f)

            t = dict(tile_id=len(tiles), tile_row=i, tile_col=j, row=rc, col=cc,
                     x_km=cc * dx / 1e3, y_km=rc * dy / 1e3, valid_fraction=vf)
            g = scene.geo([rc], [cc])
            t["lat"], t["lon"], t["incidence"] = (float(g[0][0]), float(g[1][0]), float(g[2][0])) \
                if g is not None else (np.nan, np.nan, np.nan)
            if ice_mask is not None:
                sl = (slice(int(r0 * mr), max(int((r0 + ts) * mr), int(r0 * mr) + 1)),
                      slice(int(c0 * mc), max(int((c0 + ts) * mc), int(c0 * mc) + 1)))
                t["ice_fraction"] = float(ice_mask[sl].mean())
                t["ice_edge_distance_m"] = float(ice_dist[min(int(rc * mr), ice_mask.shape[0] - 1),
                                                          min(int(cc * mc), ice_mask.shape[1] - 1)])
            with np.errstate(all="ignore"):
                t["sigma0_db"] = float(10 * np.log10(np.nanmean(tile))) if vf > 0 else np.nan
                t["sigma0_cv"] = float(np.nanstd(tile) / np.nanmean(tile)) if vf > 0 else np.nan

            if exclude_mask is not None:
                er, ec = exclude_mask.shape[0] / H, exclude_mask.shape[1] / W
                t["excluded_fraction"] = float(exclude_mask[
                    int(r0 * er):max(int((r0 + ts) * er), int(r0 * er) + 1),
                    int(c0 * ec):max(int((c0 + ts) * ec), int(c0 * ec) + 1)].mean())
            reason = ("no_data" if vf < cfg.min_valid_fraction else
                      "excluded" if t.get("excluded_fraction", 0.0) > 0.5 else
                      "open_water" if (ice_mask is not None
                                       and t["ice_fraction"] < cfg.min_ice_fraction) else "")
            skip = bool(reason)
            if skip:
                t.update(empty_result())
                t.update(skip_reason=reason)
                t.update(skipped=True, azimuth_cutoff_m=np.nan, dir_geo=np.nan)
                tiles.append(t)
                continue

            x, _ = preprocess(tile, (dy, dx), scfg)
            kx, ky, P, nseg = welch_spectrum(x, (dy, dx), scfg)
            t.update(analyze_spectrum(kx, ky, P, scfg))
            t["skipped"] = False
            t["n_segments"] = nseg
            t["azimuth_cutoff_m"] = azimuth_cutoff(P, (dy, dx)) if scene.radar_geometry else np.nan
            crops[t["tile_id"]] = crop_spectrum(kx, ky, P, kcrop)
            tiles.append(t)
    if progress:
        sys.stderr.write("\n")

    # pass 2: peak search restricted to the median wave axis (stored cropped spectra)
    first = [t for t in tiles if t["detected"]]
    median_axis = axial_median([t["dir_img"] for t in first])
    scfg2 = SpectralConfig(**scfg.__dict__)
    if cfg.dir_window is not None and np.isfinite(median_axis):
        scfg2.dir_center, scfg2.dir_half_width = median_axis, cfg.dir_window
    for t in tiles:
        if t.get("skipped"):
            continue
        tv = t["total_variance"]
        res = analyze_spectrum(*crops[t["tile_id"]], scfg2, keep_arrays=cfg.keep_spectra > 0)
        arrays = res.pop("_arrays", None)
        t.update(res)
        t["total_variance"] = tv
        with np.errstate(invalid="ignore"):
            t["amplitude"] = float(np.sqrt(2.0 * t["wave_energy"])) \
                if t["wave_energy"] > 0 else np.nan
        t["dir_geo"] = image_to_bearing(_enu_axes(scene, t["row"], t["col"]), t["dir_img"]) \
            % 180.0 if np.isfinite(t["dir_img"]) else np.nan
        if arrays is not None and t["detected"]:
            spec_store[t["tile_id"]] = arrays
            if len(spec_store) > cfg.keep_spectra:  # keep the strongest peaks only
                del spec_store[min(spec_store, key=lambda q: tiles[q]["peak_ratio"])]
    # quick-look of the strips the tile grid leaves uncovered (bottom rows, right columns),
    # so that the background spans the whole image like the wavelet maps
    hc = (rows0[-1] + ts) if rows0 else 0
    wc = (cols0[-1] + ts) if cols0 else 0
    strips = [(r, c, min(ts, H - r), min(ts, W - c)) for r in range(hc, H, ts) for c in range(0, W, ts)]
    strips += [(r, c, min(ts, hc - r), min(ts, W - c)) for r in range(0, hc, ts) for c in range(wc, W, ts)]
    for r0, c0, h, w in strips:
        blk = scene.read(r0, c0, h, w)
        _quicklook_add(ov_sum, ov_cnt, blk, np.isfinite(blk) & (blk > 0), r0, c0, f)
    for t in tiles:
        t.setdefault("amplitude", np.nan)
    meta_extra = {}
    if ice_mask is not None and np.isfinite(median_axis):
        dirs = (float(median_axis), float((median_axis + 180.0) % 360.0))
        grids = [upwave_distance(ice_mask, (H, W), (dy, dx), d) for d in dirs]
        rows = np.array([t["row"] for t in tiles])
        cols = np.array([t["col"] for t in tiles])
        vals = [sample_grid(g, rows, cols, (H, W)) for g in grids]
        for i, t in enumerate(tiles):
            t["upwave_distance_m"] = (float(vals[0][i]), float(vals[1][i]))
        meta_extra["upwave_dirs_img"] = dirs

    with np.errstate(all="ignore"):
        overview = np.where(ov_cnt > 0, 10 * np.log10(ov_sum / ov_cnt), np.nan).astype(np.float32)
    olat, olon = corner_latlon(scene, overview.shape, f)
    return SceneResult(tiles=tiles, overview=overview, overview_factor=f, spacing=(dy, dx),
                       shape=(H, W), config=cfg, spectra=spec_store,
                       name=getattr(scene, "name", "scene"),
                       meta=dict(getattr(scene, "meta", {}), **meta_extra),
                       overview_lat=olat, overview_lon=olon, median_axis_img=median_axis,
                       crops=crops)


def _axial_diff(a, b):
    return np.abs((np.asarray(a) - b + 90.0) % 180.0 - 90.0)


def find_secondary_system(result: SceneResult, known_axes, exclude_half_width=30.0):
    """Strongest spectral peak outside the known systems' axes, from the mean log ratio
    (smoothed spectrum / ring background) of the analysed tiles' stored spectra.

    Returns dict(axis_img, wavelength, mean_log10_ratio) or None.
    """
    scfg = result.config.spectral
    acc, n = None, 0
    for t in result.tiles:
        c = result.crops.get(t["tile_id"])
        if t.get("skipped") or c is None:
            continue
        kx, ky, P = c
        KX, KY, K, Ps, axis = _smoothed_and_masks(kx, ky, P, scfg)
        usable = (K > 0) & ~axis
        bg = ring_background_profile(Ps, K, max(kx[1] - kx[0], ky[1] - ky[0]), usable)(K)
        lr = np.log10(np.clip(Ps / bg, 1e-3, None))
        if acc is None:
            acc, shape, grids = np.zeros_like(lr), lr.shape, (KX, KY, K, usable)
        if lr.shape != shape:
            continue
        acc += lr
        n += 1
    if not n:
        return None
    KX, KY, K, usable = grids
    m = acc / n
    half = (KY > 0) | ((KY == 0) & (KX > 0))
    band = (K >= 1.0 / scfg.wavelength_max) & (K <= 1.0 / scfg.wavelength_min) & half & usable
    ang = np.degrees(np.arctan2(KY, KX)) % 180.0
    for a in known_axes:
        if np.isfinite(a):
            band &= _axial_diff(ang, a) > exclude_half_width
    if not band.any():
        return None
    i = np.flatnonzero(band)[np.argmax(m.ravel()[band.ravel()])]
    return dict(axis_img=float(ang.ravel()[i]), wavelength=float(1.0 / K.ravel()[i]),
                mean_log10_ratio=float(m.ravel()[i]), n_tiles=n)


def reanalyze_system(result: SceneResult, scene: SceneReader, axis_img: float, band_m,
                     dir_window=30.0, ice_mask=None, system=2) -> SceneResult:
    """Second pass of the tile analysis for another swell system: peak search within
    +/- dir_window of ``axis_img`` and in the wavelength band ``band_m`` (m), on the stored
    spectra (no re-reading of the image)."""
    cfg = copy.deepcopy(result.config)
    s2 = cfg.spectral
    s2.wavelength_min, s2.wavelength_max = float(band_m[0]), float(band_m[1])
    s2.dir_center, s2.dir_half_width = float(axis_img), float(dir_window)
    cfg.dir_window = dir_window
    tiles, spec_store = [], {}
    for t0 in result.tiles:
        t = dict(t0)
        if not t.get("skipped") and t["tile_id"] in result.crops:
            tv = t["total_variance"]
            res = analyze_spectrum(*result.crops[t["tile_id"]], s2, keep_arrays=cfg.keep_spectra > 0)
            arrays = res.pop("_arrays", None)
            t.update(res)
            t["total_variance"] = tv
            with np.errstate(invalid="ignore"):
                t["amplitude"] = float(np.sqrt(2.0 * t["wave_energy"])) \
                    if t["wave_energy"] > 0 else np.nan
            t["dir_geo"] = image_to_bearing(_enu_axes(scene, t["row"], t["col"]), t["dir_img"]) \
                % 180.0 if np.isfinite(t["dir_img"]) else np.nan
            if arrays is not None and t["detected"]:
                spec_store[t["tile_id"]] = arrays
                if len(spec_store) > cfg.keep_spectra:
                    del spec_store[min(spec_store, key=lambda q: tiles[q]["peak_ratio"]
                                       if q < len(tiles) else t["peak_ratio"])]
        tiles.append(t)
    meta = dict(result.meta)
    H, W = result.shape
    if ice_mask is not None:
        dirs = (float(axis_img), float((axis_img + 180.0) % 360.0))
        grids = [upwave_distance(ice_mask, (H, W), result.spacing, d) for d in dirs]
        rows = np.array([t["row"] for t in tiles])
        cols = np.array([t["col"] for t in tiles])
        vals = [sample_grid(g, rows, cols, (H, W)) for g in grids]
        for i, t in enumerate(tiles):
            t["upwave_distance_m"] = (float(vals[0][i]), float(vals[1][i]))
        meta["upwave_dirs_img"] = dirs
    return SceneResult(tiles=tiles, overview=result.overview, overview_factor=result.overview_factor,
                       spacing=result.spacing, shape=result.shape, config=cfg, spectra=spec_store,
                       name=result.name, meta=meta, overview_lat=result.overview_lat,
                       overview_lon=result.overview_lon, median_axis_img=float(axis_img),
                       crops=result.crops, system=system)


def corner_latlon(scene: SceneReader, grid_shape, step):
    """lat/lon at the corners of a regular grid of ``step``-pixel cells (or None, None)."""
    gh, gw = grid_shape
    r = np.minimum(np.arange(gh + 1) * step, scene.shape[0] - 1).astype(float)
    c = np.minimum(np.arange(gw + 1) * step, scene.shape[1] - 1).astype(float)
    R, C = np.meshgrid(r, c, indexing="ij")
    g = scene.geo(R.ravel(), C.ravel())
    if g is None:
        return None, None
    lat, lon = g[0].reshape(R.shape), g[1].reshape(R.shape)
    if not np.isfinite(lat).all():
        return None, None
    return lat, lon


# ---------------------------------------------------------------------------
# attenuation
# ---------------------------------------------------------------------------

def upwave_distance(ice_mask, shape, spacing, prop_dir_img, max_cells=1200):
    """Distance (m) from each ice cell back to open water, against the wave propagation.

    Marches from every ice cell in the direction opposite to ``prop_dir_img`` (image
    degrees, from +col towards +row) until the first open-water cell. Unlike the nearest
    open-water distance, this measures the path the swell travelled through the ice and
    ignores water on the lee side (polynyas, leads, a dark area behind the ice). NaN where
    the upwave path leaves the image before meeting water. ``ice_mask``: any resolution,
    True = ice (and land / no-data, which are not open water); 0 on water cells.
    Returns the distance grid (same shape as the possibly decimated mask).
    """
    H, W = shape
    dy, dx = spacing
    m = np.asarray(ice_mask, bool)
    f = max(1, int(np.ceil(max(m.shape) / max_cells)))
    if f > 1:
        m = m[::f, ::f]
    nr, nc = m.shape
    sy, sx = dy * H / nr, dx * W / nc                      # cell size (m)
    step = 0.5 * min(sy, sx)
    th = np.radians(prop_dir_img)
    vr, vc = -np.sin(th) * step / sy, -np.cos(th) * step / sx   # upwave move per step (cells)
    dist = np.where(m, np.nan, 0.0)
    rr, cc = np.nonzero(m)
    pr, pc = rr + 0.5, cc + 0.5
    nmax = int(np.ceil(np.hypot(nr * sy, nc * sx) / step)) + 1
    for k in range(1, nmax + 1):
        if rr.size == 0:
            break
        pr, pc = pr + vr, pc + vc
        ir, ic = np.floor(pr).astype(int), np.floor(pc).astype(int)
        inside = (ir >= 0) & (ir < nr) & (ic >= 0) & (ic < nc)
        hit = np.zeros(rr.size, bool)
        hit[inside] = ~m[ir[inside], ic[inside]]
        dist[rr[hit], cc[hit]] = k * step
        keep = inside & ~hit
        rr, cc, pr, pc = rr[keep], cc[keep], pr[keep], pc[keep]
    return dist


def sample_grid(grid, rows_px, cols_px, shape):
    """Nearest sample of a grid covering the scene at pixel positions."""
    H, W = shape
    ir = np.clip((np.asarray(rows_px) * grid.shape[0] / H).astype(int), 0, grid.shape[0] - 1)
    ic = np.clip((np.asarray(cols_px) * grid.shape[1] / W).astype(int), 0, grid.shape[1] - 1)
    return grid[ir, ic]


def choose_upwave_sense(E, d_pair, dirs):
    """Fit ln E against the upwave distance for both propagation senses and keep the one where
    the energy decays into the ice (most negative Spearman rho). Returns (k, rhos)."""
    rhos = []
    for d in d_pair:
        ok = np.isfinite(d) & (d > 0) & (E > 0)
        rhos.append(stats.spearmanr(d[ok], np.log(E[ok]))[0] if ok.sum() >= 4 else np.nan)
    r = np.where(np.isfinite(rhos), rhos, np.inf)
    return int(np.argmin(r)), rhos


def attenuation_tiles(result: SceneResult, energy_key="wave_energy", min_ice_fraction=0.99,
                      cutoff_quantile=None):
    """Detected tiles used for attenuation fits, and counts of the excluded ones.

    * ``min_ice_fraction`` (ice mask only): edge tiles mixing open water and ice have a
      diluted swell modulation that artificially flattens the decay; only tiles at least
      this fraction ice-covered are kept.
    * ``cutoff_quantile`` (opt-in): keep only tiles whose azimuth cut-off is at or below this
      quantile. Caution: in ice the cut-off grows with the swell orbital velocity, so this
      also removes the most energetic tiles and can bias alpha towards zero (S1A 2023-05-20:
      alpha 6.6e-5 -> 0.9e-5 1/m for the lowest 25 %).
    """
    det = [t for t in result.detected() if np.isfinite(t[energy_key]) and t[energy_key] > 0]
    excl = {}
    if det and "ice_fraction" in det[0] and min_ice_fraction:
        keep = [t for t in det if t["ice_fraction"] >= min_ice_fraction]
        excl["mixed_ice_water"] = len(det) - len(keep)
        det = keep
    if cutoff_quantile is not None and det:
        c = np.array([t.get("azimuth_cutoff_m", np.nan) for t in det], float)
        if np.isfinite(c).any():
            thr = np.nanquantile(c, cutoff_quantile)
            keep = [t for t, v in zip(det, c) if np.isfinite(v) and v <= thr]
            excl["azimuth_cutoff_above_%g_m" % round(float(thr))] = len(det) - len(keep)
            det = keep
    return det, excl


def fit_attenuation(result: SceneResult, energy_key="wave_energy", use_ice_distance=None,
                    geo_axes=None, min_ice_fraction=0.99, cutoff_quantile=None,
                    distance="upwave") -> dict:
    """Fit an exponential decay E(x) = E0 * exp(-alpha * x) of the wave energy.

    ``x`` is either the distance from the ice edge (if the tiles carry
    ``ice_edge_distance_m``, i.e. an ice mask was supplied) or the tile position
    projected on the mean wave-propagation axis. In the latter case the sign of
    the slope resolves the 180 deg ambiguity: waves propagate towards decreasing
    energy. The fit is a robust Theil-Sen regression of ln(E) on x. Tiles are selected
    by ``attenuation_tiles`` (mixed ice/water edge tiles excluded with an ice mask).
    With an ice mask, ``distance='upwave'`` (default) measures the distance into the ice
    along the wave propagation (``upwave_distance``), the propagation sense being the one
    in which the energy decays; ``'nearest'`` uses the nearest open-water distance.

    ``alpha`` is the energy attenuation rate (1/m); the amplitude rate is alpha/2.
    Note: image-modulation energy is proportional to wave energy only under a
    linear, spatially uniform modulation transfer function.
    """
    det, excluded = attenuation_tiles(result, energy_key, min_ice_fraction, cutoff_quantile)
    if use_ice_distance is None:
        use_ice_distance = bool(det) and "ice_edge_distance_m" in det[0]
    if use_ice_distance:  # tiles centred in open water have no in-ice distance
        det = [t for t in det if t["ice_edge_distance_m"] > 0]
    if len(det) < 4:
        return {"ok": False, "reason": "fewer than 4 tiles with detected waves", "n": len(det),
                "excluded": excluded}
    E = np.array([t[energy_key] for t in det])
    y = np.log(E)
    theta = axial_mean([t["dir_img"] for t in det], weights=E)
    out = {"ok": True, "n": len(det), "mean_dir_img": theta, "excluded": excluded}

    if use_ice_distance and distance == "upwave" and "upwave_distance_m" in det[0]:
        dirs = result.meta.get("upwave_dirs_img", (np.nan, np.nan))
        pair = [np.array([t["upwave_distance_m"][k] for t in det]) for k in (0, 1)]
        k, rhos = choose_upwave_sense(E, pair, dirs)
        x = pair[k]
        ok = np.isfinite(x) & (x > 0)
        det, E, y, x = [t for t, o in zip(det, ok) if o], E[ok], y[ok], x[ok]
        if len(det) < 4:
            return {"ok": False, "reason": "fewer than 4 tiles with an upwave edge", "n": len(det),
                    "excluded": excluded}
        out.update(n=len(det), propagation_dir_img=float(dirs[k]), upwave_spearman=rhos,
                   coordinate="distance into the ice along the waves (m)")
        if geo_axes is not None:
            out["propagation_bearing"] = image_to_bearing(geo_axes, dirs[k])
    elif use_ice_distance:
        x = np.array([t["ice_edge_distance_m"] for t in det])
        out["coordinate"] = "distance from ice edge (m)"
    else:
        xs = np.array([t["x_km"] for t in det]) * 1e3
        ys = np.array([t["y_km"] for t in det]) * 1e3
        x = xs * np.cos(np.radians(theta)) + ys * np.sin(np.radians(theta))
        out["coordinate"] = "distance along mean wave axis (m)"

    slope, icpt, lo, hi = stats.theilslopes(y, x, 0.95)
    if not use_ice_distance:
        if slope > 0:  # energy grows along +theta: waves travel the other way
            x, slope, icpt, lo, hi = -x, -slope, icpt, -hi, -lo
            theta = (theta + 180.0) % 360.0
        shift = x.min()
        x = x - shift
        icpt = icpt + slope * shift
        out["propagation_dir_img"] = theta
        if geo_axes is not None:
            out["propagation_bearing"] = image_to_bearing(geo_axes, theta)
    rho, pval = stats.spearmanr(x, y)
    out.update(alpha=-slope, alpha_lo=-hi, alpha_hi=-lo, alpha_amplitude=-slope / 2.0,
               alpha_per_km=-slope * 1e3, e_folding_km=(1.0 / -slope / 1e3) if slope < 0 else np.inf,
               intercept=icpt, spearman_rho=rho, spearman_p=pval,
               x=x.tolist(), lnE=y.tolist())
    return out


def scene_axes(scene: SceneReader):
    """Image-axis orientation at the scene centre (for bearings), or None."""
    H, W = scene.shape
    return _enu_axes(scene, H / 2.0, W / 2.0)


def summarize(result: SceneResult) -> dict:
    det = result.detected()
    analysed = [t for t in result.tiles if not t.get("skipped")]
    reasons = [t.get("skip_reason", "") for t in result.tiles if t.get("skipped")]
    s = {"scene": result.name, "n_tiles": len(result.tiles), "n_analysed": len(analysed),
         "n_skipped": {r: reasons.count(r) for r in sorted(set(reasons))},
         "n_detected": len(det),
         "detection_fraction": len(det) / max(len(analysed), 1)}
    if det:
        E = np.array([t["wave_energy"] for t in det])
        for key in ("wavelength", "peak_ratio", "dir_spread", "k_spread_rel", "wave_energy",
                    "azimuth_cutoff_m"):
            v = np.array([t[key] for t in det], dtype=float)
            v = v[np.isfinite(v)]
            if len(v):
                s[key] = {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                          "p90": float(np.percentile(v, 90))}
        s["mean_dir_img_axial"] = axial_mean([t["dir_img"] for t in det], E)
        s["median_axis_img_pass1"] = result.median_axis_img
        s["dir_window_deg"] = result.config.dir_window
        a = np.array([t["amplitude"] for t in det], float)
        a = a[np.isfinite(a)]
        if a.size:
            s["amplitude"] = {"median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
                              "p90": float(np.percentile(a, 90))}
        g = [t["dir_geo"] for t in det if np.isfinite(t["dir_geo"])]
        if g:
            s["mean_dir_geo_axial"] = axial_mean(g, [t["wave_energy"] for t in det
                                                    if np.isfinite(t["dir_geo"])])
    return s
