"""Wave attenuation along several parallel rays across the scene.

Instead of a single scene-averaged rate, the scene is cut into parallel strips
("rays") aligned with the wave propagation direction, ``spacing_km`` apart and
``width_km`` wide. Along each ray, the swell energy is binned by along-ray distance
(``bin_m``), and a Theil-Sen fit of the per-bin median ln(E) gives the energy
attenuation rate alpha of that ray, with its 95 % confidence interval. This exposes
spatial variations of attenuation, for example from changing ice type,
concentration or floe size.

Inputs can be the wavelet swell maps (dense, ~160 m cells) or the tile results
(one point per tile; use small tiles, e.g. 2 km, to get enough points per ray).

Direction: the propagation direction (image degrees, 0-360) is resolved from the
scene-wide fit (waves travel toward decreasing energy). The along-ray distance
``s`` therefore increases in the propagation direction, and ``s = 0`` is the first
swell cell of each ray. With an ice mask, only ice cells are used and ``s`` starts
where the ray enters the ice.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats


def _fit_profile(s, lnE, bin_m, min_count):
    edges = np.arange(s.min(), s.max() + bin_m, bin_m)
    idx = np.digitize(s, edges) - 1
    xb, yb, nb = [], [], []
    for i in range(len(edges) - 1):
        v = lnE[idx == i]
        if v.size >= min_count:
            xb.append(0.5 * (edges[i] + edges[i + 1]))
            yb.append(np.median(v))
            nb.append(v.size)
    return np.array(xb), np.array(yb), np.array(nb, int)


def fit_rays(X, Y, E, prop_dir_img, spacing_km=5.0, width_km=None, bin_m=500.0,
             min_count=3, min_bins=4, ice_distance=None, min_ice_distance=0.0) -> list:
    """Attenuation along parallel rays.

    ``X``, ``Y``: positions (m) along image columns / rows; ``E``: swell energy
    (NaN or <= 0 = no swell); ``prop_dir_img``: propagation direction (image deg,
    from +col towards +row). Returns one dict per ray.
    """
    width_km = width_km or spacing_km
    th = np.radians(prop_dir_img)
    u = np.array([np.cos(th), np.sin(th)])          # along ray
    v = np.array([-np.sin(th), np.cos(th)])         # across ray
    ok = np.isfinite(E) & (E > 0)
    if ice_distance is not None:
        ok &= ice_distance > max(min_ice_distance, 0.0)
    s_all = X * u[0] + Y * u[1]
    p_all = X * v[0] + Y * v[1]
    s, p, lnE = s_all[ok], p_all[ok], np.log(E[ok])
    if s.size == 0:
        return []
    sp, w = spacing_km * 1e3, width_km * 1e3
    p_min, p_max = p_all[np.isfinite(p_all)].min(), p_all[np.isfinite(p_all)].max()
    centres = np.arange(p_min + sp / 2, p_max, sp)
    rays = []
    for k, pc in enumerate(centres):
        sel = np.abs(p - pc) <= w / 2
        out = dict(ray=k, offset_km=float((pc - p_min) / 1e3), n_cells=int(sel.sum()), ok=False)
        if sel.sum() < min_count * min_bins:
            rays.append(out)
            continue
        s0 = s[sel].min()
        xb, yb, nb = _fit_profile(s[sel] - s0, lnE[sel], bin_m, min_count)
        # ray end points (image metres) for mapping
        a, b = s0, s[sel].max()
        out.update(start_xy=(float(a * u[0] + pc * v[0]), float(a * u[1] + pc * v[1])),
                   end_xy=(float(b * u[0] + pc * v[0]), float(b * u[1] + pc * v[1])),
                   length_km=float((b - a) / 1e3), n_bins=int(len(xb)))
        if len(xb) < min_bins:
            rays.append(out)
            continue
        slope, icpt, lo, hi = stats.theilslopes(yb, xb, 0.95)
        rho, pval = stats.spearmanr(xb, yb)
        out.update(ok=True, alpha=-slope, alpha_lo=-hi, alpha_hi=-lo, alpha_per_km=-slope * 1e3,
                   alpha_amplitude=-slope / 2.0,
                   e_folding_km=(1.0 / -slope / 1e3) if slope < 0 else np.inf,
                   intercept=icpt, spearman_rho=rho, spearman_p=pval,
                   x=xb.tolist(), lnE=yb.tolist(), bin_counts=nb.tolist())
        rays.append(out)
    return rays


def rays_from_maps(maps, prop_dir_img, edge_buffer_m=1000.0, **kw):
    """Rays from the wavelet maps; cells closer than ``edge_buffer_m`` to the ice edge are
    dropped (their wavelet footprint straddles open water and ice)."""
    kw.setdefault("min_ice_distance", edge_buffer_m)
    X, Y = maps.cell_xy_m()
    E = np.where(maps.mask, maps.energy, np.nan)
    return fit_rays(X, Y, E, prop_dir_img, ice_distance=maps.ice_distance, **kw)


def rays_from_tiles(result, prop_dir_img, min_ice_fraction=0.99, cutoff_quantile=None, **kw):
    """Rays from tile centres, using the tiles selected by ``analysis.attenuation_tiles``."""
    from .analysis import attenuation_tiles

    det, _ = attenuation_tiles(result, min_ice_fraction=min_ice_fraction,
                               cutoff_quantile=cutoff_quantile)
    X = np.array([t["x_km"] * 1e3 for t in det])
    Y = np.array([t["y_km"] * 1e3 for t in det])
    E = np.array([t["wave_energy"] for t in det])
    d = None
    if det and "ice_edge_distance_m" in det[0]:
        d = np.array([t["ice_edge_distance_m"] for t in det])
    kw.setdefault("min_count", 1)
    kw.setdefault("bin_m", max(result.config.tile_size * result.spacing[1], 500.0))
    return fit_rays(X, Y, E, prop_dir_img, ice_distance=d, **kw)


def resolve_propagation(fit: dict, fallback_axis_img: float) -> Optional[float]:
    """Propagation direction (image deg, 0-360) from a scene-wide attenuation fit."""
    if fit.get("ok") and "propagation_dir_img" in fit:
        return float(fit["propagation_dir_img"])
    return float(fallback_axis_img) if np.isfinite(fallback_axis_img) else None


def add_latlon(rays, scene):
    """Add start/end lat/lon to rays (scene geolocation), when available."""
    dy, dx = scene.spacing
    for r in rays:
        if "start_xy" not in r:
            continue
        cols = np.array([r["start_xy"][0], r["end_xy"][0]]) / dx
        rows = np.array([r["start_xy"][1], r["end_xy"][1]]) / dy
        rows = np.clip(rows, 0, scene.shape[0] - 1)
        cols = np.clip(cols, 0, scene.shape[1] - 1)
        g = scene.geo(rows, cols)
        if g is not None and np.all(np.isfinite(g[0])):
            r["start_latlon"] = (float(g[0][0]), float(g[1][0]))
            r["end_latlon"] = (float(g[0][1]), float(g[1][1]))
    return rays
