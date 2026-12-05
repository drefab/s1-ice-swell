"""Figures: quick-look with wave axes, parameter maps, swell maps, spectra, attenuation.

Map figures are drawn in polar stereographic projection (EPSG:3413 north /
EPSG:3031 south, see ``polar``) when the scene is georeferenced, otherwise in
image coordinates.
"""
from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.colors

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from scipy import ndimage  # noqa: E402

from .polar import PolarMap, destination  # noqa: E402

SEQ = "YlOrBr"      # single-hue sequential ramp for magnitudes on the gray SAR image
MAP = "Blues"
CYC = "twilight"    # cyclic: wave axis (mod 180)
INK = "#222222"
MUTED = "#8a8a8a"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)


def _named(name, text, sep=": "):
    """Prefix ``text`` with the scene name, unless the name is empty."""
    return "%s%s%s" % (name, sep, text) if name else text


def _georef(result):
    return result.overview_lat is not None


def _sar_limits(ov):
    return np.nanpercentile(ov, [2, 98]) if np.isfinite(ov).any() else (-25, 0)


def _interp_latlon(result, rows_px, cols_px):
    """lat/lon at arbitrary pixel positions, from the quick-look corner grid."""
    f = result.overview_factor
    R, C = np.meshgrid(np.asarray(rows_px, float) / f, np.asarray(cols_px, float) / f,
                       indexing="ij")
    R = np.clip(R, 0, result.overview_lat.shape[0] - 1)
    C = np.clip(C, 0, result.overview_lat.shape[1] - 1)
    lat = ndimage.map_coordinates(result.overview_lat, [R, C], order=1)
    z = np.exp(1j * np.radians(result.overview_lon))
    zr = ndimage.map_coordinates(z.real, [R, C], order=1)
    zi = ndimage.map_coordinates(z.imag, [R, C], order=1)
    return lat, np.degrees(np.arctan2(zi, zr))


def _tile_edges_px(result):
    ts = result.config.tile_size
    step = result.config.step or ts
    nr = max(t["tile_row"] for t in result.tiles) + 1
    nc = max(t["tile_col"] for t in result.tiles) + 1
    off = (ts - step) / 2.0
    return off + np.arange(nr + 1) * step, off + np.arange(nc + 1) * step


def _background(ax, result, pm=None):
    ov = result.overview
    vmin, vmax = _sar_limits(ov)
    if pm is not None:
        return pm.pcolormesh(result.overview_lat, result.overview_lon, ov, cmap="gray",
                             vmin=vmin, vmax=vmax, rasterized=True)
    dy, dx = result.spacing
    H, W = result.shape
    return ax.imshow(ov, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest",
                     extent=(0, W * dx / 1e3, H * dy / 1e3, 0))


def _tile_grid_lines(ax, result, pm=None):
    er, ec = _tile_edges_px(result)
    if pm is not None:
        rr = np.linspace(er[0], er[-1], 50)
        cc = np.linspace(ec[0], ec[-1], 50)
        for r in er:
            la, lo = _interp_latlon(result, [r], cc)
            ax.plot(*pm.xy(la[0], lo[0]), color="white", lw=0.4, alpha=0.6, zorder=3)
        for c in ec:
            la, lo = _interp_latlon(result, rr, [c])
            ax.plot(*pm.xy(la[:, 0], lo[:, 0]), color="white", lw=0.4, alpha=0.6, zorder=3)
    else:
        dy, dx = result.spacing
        for r in er:
            ax.axhline(r * dy / 1e3, color="white", lw=0.4, alpha=0.6)
        for c in ec:
            ax.axvline(c * dx / 1e3, color="white", lw=0.4, alpha=0.6)


def _new_map(result, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    pm = PolarMap(ax, result.overview_lat, result.overview_lon) if _georef(result) else None
    return fig, ax, pm


def _finish(ax, pm, result):
    if pm is not None:
        pm.finish()
    else:
        ax.set_xlabel("columns / range (km)", fontsize=8)
        ax.set_ylabel("rows / azimuth (km)", fontsize=8)
    _style(ax)


# ---------------------------------------------------------------------------
# tile products
# ---------------------------------------------------------------------------

def load_ice_outline(path, swell_maps=None):
    """Ice mask of a run (``ice_mask.npz``) for :func:`draw_ice_outline`, or None. ``swell_maps``:
    optional ``swell_maps.npz`` whose swell cells select the ice edges at the image border."""
    import os
    if not path or not os.path.exists(path):
        return None
    z = np.load(path)
    ice = {k: z[k] for k in ("mask", "valid", "land", "lat", "lon")}
    if swell_maps and os.path.exists(swell_maps):
        w = np.load(swell_maps)
        step = float(w["step"]) * float(np.mean(w["spacing"]))           # swell grid cell (m)
        n = max(1, int(round(5000.0 / step)))                             # ~5 km neighbourhood
        dens = ndimage.uniform_filter(w["mask"].astype(float), size=2 * n + 1, mode="constant")
        dens = ndimage.maximum_filter(dens, size=n)                       # best side of a line
        ok = np.isfinite(w["lat"]) & np.isfinite(w["lon"])
        ok[1::2, :] = False
        ok[:, 1::2] = False                                               # every 2nd cell is enough
        ice["swell_lat"], ice["swell_lon"], ice["swell_density"] = w["lat"][ok], w["lon"][ok], dens[ok]
        ice["swell_grid"] = {"mask": w["mask"].astype(bool), "lat": w["lat"], "lon": w["lon"],
                             "amplitude": w["amplitude"] if "amplitude" in w else None,
                             "ice_distance": w["ice_distance"] if "ice_distance" in w else None,
                             "step_m": step}
    return ice


def ice_outline_lines(ice, xy, sigma=0.7, up=4, select="open_water", min_km=10.0, near_cells=2,
                      min_share=0.5, min_pct=95.0, min_km_any=50.0, water_frac=0.0, border_km=50.0,
                      swell_share=0.2):
    """Smooth contour pieces of the ice mask (640 m grid), in the coordinates returned by ``xy``.

    The binary mask is blurred (``sigma`` cells), interpolated ``up`` times finer and contoured
    at 0.5; land and cells outside the image carry no line. Selection of the pieces:

    * ``select="open_water"``: only pieces along the main open-water area (largest connected
      open-water region of the mask, plus every open-water region at least ``water_frac`` times
      its area): at least ``min_share`` of their points lie within
      ``near_cells`` cells of it, and they are at least ``min_km`` long. This keeps the marginal
      ice edge and removes the loops around leads and floes inside the pack and the outlines of
      the AMSR2-driven parts of the mask. Pieces at least ``border_km`` long that end at the
      image border (footprint edge, land included) are kept as well when swell runs along them:
      median, along the piece, of the local share of swell cells (5 km neighbourhood, best side
      of the line) at least ``swell_share`` (``ice`` keys "swell_lat", "swell_lon",
      "swell_density", from :func:`load_ice_outline`; without them, border pieces are not added). These are ice edges along open-water areas cut off from the main one by the image
      border or a strip of the mask; coastlines and AMSR2-driven outlines carry no swell.
    * ``select="length"``: pieces at least as long as the ``min_pct`` percentile of the scene
      or ``min_km_any`` km.
    * ``select=None``: all pieces.
    """
    import contourpy
    good = ice["valid"] & ~ice["land"]
    f = ndimage.gaussian_filter(np.where(good, ice["mask"], 0).astype(float), sigma)
    w = ndimage.gaussian_filter(good.astype(float), sigma)
    f = np.where(w > 0.05, f / np.maximum(w, 1e-6), 0.0)
    f = ndimage.zoom(f, up, order=3)
    gz = ndimage.zoom(ndimage.binary_erosion(good, iterations=1).astype(float), up, order=0) > 0.5
    f[~gz] = np.nan
    la, lo = ice["lat"], ice["lon"]                          # cell corners -> centres
    cla = 0.25 * (la[:-1, :-1] + la[1:, :-1] + la[:-1, 1:] + la[1:, 1:])
    clo = 0.25 * (lo[:-1, :-1] + lo[1:, :-1] + lo[:-1, 1:] + lo[1:, 1:])
    X, Y = xy(ndimage.zoom(cla, up, order=1), ndimage.zoom(clo, up, order=1))
    idx = [l for l in contourpy.contour_generator(z=np.ma.masked_invalid(f)).lines(0.5) if len(l) > 1]
    if not idx:
        return []
    lines = [np.c_[ndimage.map_coordinates(X, [l[:, 1], l[:, 0]], order=1),
                   ndimage.map_coordinates(Y, [l[:, 1], l[:, 0]], order=1)] for l in idx]
    length = np.array([np.hypot(*np.diff(l, axis=0).T).sum() for l in lines])
    if select == "open_water":
        water = good & ~ice["mask"]
        lab, n = ndimage.label(water)
        if n == 0:
            return []
        area = ndimage.sum(water, lab, np.arange(1, n + 1))
        thr = area.max() if not water_frac or water_frac <= 0 else water_frac * area.max()
        main = np.isin(lab, 1 + np.flatnonzero(area >= thr))
        near = ndimage.zoom(ndimage.binary_dilation(main, iterations=near_cells).astype(float), up, order=0) > 0.5
        foot = ice["valid"] | ice["land"]
        border = foot & ~ndimage.binary_erosion(np.pad(foot, 1, constant_values=False), iterations=4)[1:-1, 1:-1]
        border = ndimage.zoom(border.astype(float), up, order=0) > 0.5
        tree = None
        if border_km is not None and ice.get("swell_density") is not None and len(ice["swell_density"]):
            from scipy.spatial import cKDTree
            sx, sy = xy(ice["swell_lat"], ice["swell_lon"])
            tree = cKDTree(np.c_[sx, sy])
        keep = []
        for l, li, L in zip(lines, idx, length):
            r = np.clip(np.round(li[:, 1]).astype(int), 0, near.shape[0] - 1)
            c = np.clip(np.round(li[:, 0]).astype(int), 0, near.shape[1] - 1)
            at_border = (tree is not None and L >= border_km and border[r[[0, -1]], c[[0, -1]]].any()
                         and np.median(ice["swell_density"][tree.query(l)[1]]) >= swell_share)
            if (L >= min_km and near[r, c].mean() >= min_share) or at_border:
                keep.append(l)
        return keep
    if select == "length":
        p = np.percentile(length, min_pct) if min_pct is not None else np.inf
        k = min_km_any if min_km_any is not None else np.inf
        return [l for l, L in zip(lines, length) if L >= p or L >= k]
    return lines


def swell_limit_lines(ice, xy, size_km=2.5, smooth_km=0.5, level=0.25, area_frac=0.02,
                      edge_km=3.0, min_km=15.0, field="amplitude", fill=True, close_km=5.0,
                      outline_km=2.0, inner_only=False, edge_from="outline"):
    """Inner limit of the wave-affected sea ice, from the wavelet swell maps (160 m grid).

    ``field="amplitude"``: local mean of the swell modulation amplitude (0 outside swell cells),
    ``size_km`` neighbourhood, smoothed over ``smooth_km``, contoured at ``level`` times its 90th
    percentile over the swell cells (scene-adaptive). ``field="share"``: local share of swell
    cells contoured at ``level``. Only the patches of at least ``area_frac`` times the largest
    one are used. With ``fill``, the zone is closed over ``close_km`` and its holes are filled, and
    the outline of that zone (smoothed over ``outline_km``) is drawn: only the inner limit of the
    wave-affected ice, without loops around the patches without swell inside it. With
    ``inner_only``, only the parts of the outline where the zone fades away from open water are
    kept (the zone field decreases where the distance into the ice increases); outline parts
    along bays and the ice edge are dropped. The
    parts of the contour within ``edge_km`` of open water (``ice_distance`` of the swell grid) or
    outside the image are removed: what is left is the limit inside the ice, beyond which no
    swell is detected. Pieces shorter than ``min_km`` are dropped."""
    import contourpy
    g = ice.get("swell_grid") if ice else None
    if g is None or not g["mask"].any():
        return []
    n = max(1, int(round(size_km * 1e3 / g["step_m"])))
    if field == "amplitude" and g.get("amplitude") is not None:
        a = np.where(g["mask"], np.nan_to_num(g["amplitude"]), 0.0)
        dens = ndimage.uniform_filter(a, size=2 * n + 1, mode="constant")
        dens = ndimage.gaussian_filter(dens, smooth_km * 1e3 / g["step_m"])
        level = level * float(np.percentile(dens[g["mask"]], 90))
    else:
        dens = ndimage.uniform_filter(g["mask"].astype(float), size=2 * n + 1, mode="constant")
        dens = ndimage.gaussian_filter(dens, smooth_km * 1e3 / g["step_m"])
    zone = dens >= level
    lab, k = ndimage.label(zone)
    if k == 0:
        return []
    area = ndimage.sum(zone, lab, np.arange(1, k + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(area >= area_frac * area.max()))
    if fill:
        c = max(1, int(round(close_km * 1e3 / g["step_m"] / 2)))
        z = np.pad(keep, c)
        z = ndimage.binary_closing(z, structure=np.ones((3, 3)), iterations=c)[c:-c, c:-c]
        z = ndimage.binary_fill_holes(z)
        dens = ndimage.gaussian_filter(z.astype(float), outline_km * 1e3 / g["step_m"])
        level = 0.5
    else:
        dens = np.where(ndimage.binary_dilation(keep, iterations=2 * n), dens, 0.0)
    ok = np.isfinite(g["lat"]) & np.isfinite(g["lon"])
    X, Y = xy(np.where(ok, g["lat"], np.nanmean(g["lat"])), np.where(ok, g["lon"], np.nanmean(g["lon"])))
    near_edge = ~ok
    if edge_from == "outline" and "valid" in ice:
        # distance to the drawn ice edge (white line), not to any open water: leads and polynyas
        # inside the pack do not cut the inner limit
        from scipy.spatial import cKDTree
        el = ice_outline_lines(ice, xy)
        if el:
            pts = np.vstack(el)
            d, _ = cKDTree(pts).query(np.c_[X.ravel(), Y.ravel()], distance_upper_bound=edge_km)
            near_edge |= (d <= edge_km).reshape(X.shape)
    elif g["ice_distance"] is not None:
        near_edge |= ~(g["ice_distance"] > edge_km * 1e3)
    if "valid" in ice:                       # image border (footprint edge of the 640 m ice mask)
        from scipy.spatial import cKDTree
        foot = ice["valid"] | ice["land"]
        border = foot & ~ndimage.binary_erosion(np.pad(foot, 1, constant_values=False), iterations=2)[1:-1, 1:-1]
        la, lo = ice["lat"], ice["lon"]
        cla = 0.25 * (la[:-1, :-1] + la[1:, :-1] + la[:-1, 1:] + la[1:, 1:])
        clo = 0.25 * (lo[:-1, :-1] + lo[1:, :-1] + lo[:-1, 1:] + lo[1:, 1:])
        bx, by = xy(cla[border], clo[border])
        if len(bx):
            d, _ = cKDTree(np.c_[bx, by]).query(np.c_[X.ravel(), Y.ravel()], distance_upper_bound=edge_km)
            near_edge |= (d <= edge_km).reshape(X.shape)
    lines = []
    for l in contourpy.contour_generator(z=dens).lines(level):
        if len(l) < 2:
            continue
        r = np.clip(np.round(l[:, 1]).astype(int), 0, dens.shape[0] - 1)
        c = np.clip(np.round(l[:, 0]).astype(int), 0, dens.shape[1] - 1)
        inside = ~near_edge[r, c]
        if inner_only and g["ice_distance"] is not None:
            gz0, gz1 = np.gradient(dens)
            dd = ndimage.gaussian_filter(np.nan_to_num(g["ice_distance"]), 2 * n)
            gd0, gd1 = np.gradient(dd)
            inside &= (gz0[r, c] * gd0[r, c] + gz1[r, c] * gd1[r, c]) < 0
        xy_l = np.c_[ndimage.map_coordinates(X, [l[:, 1], l[:, 0]], order=1),
                     ndimage.map_coordinates(Y, [l[:, 1], l[:, 0]], order=1)]
        # split at the parts along the ice edge / outside the image
        edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            seg = xy_l[a:b]
            if len(seg) > 1 and np.hypot(*np.diff(seg, axis=0).T).sum() >= min_km:
                lines.append(seg)
    return lines


def draw_swell_limit(ax, pm, ice, color="#00e5ff", lw=1.2, zorder=6.6, **kw):
    """Draw the inner limit of the wave-affected ice (see :func:`swell_limit_lines`)."""
    if ice is None or pm is None:
        return
    lines = swell_limit_lines(ice, pm.xy, **kw)
    if lines:
        ax.add_collection(LineCollection(lines, colors=color, linewidths=lw, linestyles="--",
                                         zorder=zorder))


def draw_ice_outline(ax, pm, ice, color="white", lw=1.0, zorder=6.5, **kw):
    """Draw the selected ice-mask contour pieces (see :func:`ice_outline_lines`) as a white line."""
    if ice is None or pm is None:
        return
    lines = ice_outline_lines(ice, pm.xy, **kw)
    if lines:
        ax.add_collection(LineCollection(lines, colors=color, linewidths=lw, zorder=zorder))


def plot_overview(result, path, title=None, scale=1.0, ice=None, ice_edge=True):
    """SAR quick-look with one bar per detected tile.

    ``scale`` multiplies the output resolution (same layout, scale x more pixels).

    Bars lie along the wave axis (180 deg ambiguous). Their length is proportional to
    the peak wavelength: the band maximum ``wavelength_max`` spans 90 % of a tile.
    Their colour is the wave modulation amplitude ``sqrt(2 E)``.
    """
    dpi = 150 * scale                                  # before "scale" is reused below
    det = [t for t in result.tiles if t["detected"] and np.isfinite(t.get("amplitude", np.nan))]
    n_tiles = len(result.tiles)
    fig, ax, pm = _new_map(result, (11, 11))
    im = _background(ax, result, pm)
    if ice_edge:
        draw_ice_outline(ax, pm, ice)
    draw_swell_limit(ax, pm, ice)
    tile_m = result.config.tile_size * result.spacing[1]
    lmax = result.config.spectral.wavelength_max
    scale = 0.9 * tile_m / lmax                        # bar metres per metre of wavelength
    lw = 2.5 if n_tiles < 300 else (1.4 if n_tiles < 3000 else 0.7)
    segs, vals = [], []
    for t in det:
        half_m = 0.5 * scale * t["wavelength"]
        if pm is not None:
            if not np.isfinite(t["dir_geo"]):
                continue
            la, lo = destination(t["lat"], t["lon"], np.array([t["dir_geo"], t["dir_geo"] + 180]),
                                 half_m)
            x, y = pm.xy(la, lo)
            segs.append([[x[0], y[0]], [x[1], y[1]]])
        else:
            th = np.radians(t["dir_img"])
            c = np.array([t["x_km"], t["y_km"]])
            d = half_m / 1e3 * np.array([np.cos(th), np.sin(th)])
            segs.append([c - d, c + d])
        vals.append(t["amplitude"])
    if segs:
        vals = np.array(vals)
        lc = LineCollection(segs, cmap=SEQ, linewidths=lw, capstyle="round", zorder=7)
        lc.set_array(vals)
        lc.set_clim(*np.percentile(vals, [2, 98]))
        ax.add_collection(lc)
        cb = fig.colorbar(lc, ax=ax, orientation="horizontal", fraction=0.04, pad=0.1, shrink=0.6)
        cb.set_label("wave modulation amplitude sqrt(2E); bar length = wavelength x %.1f "
                     "(%.0f m bar = %.0f m wave); axis 180 deg ambiguous"
                     % (scale, scale * lmax, lmax), color=INK, fontsize=8)
    nd = [t for t in result.tiles if not t["detected"] and not t.get("skipped")]
    if nd and n_tiles < 3000:
        if pm is not None:
            x, y = pm.xy(np.array([t["lat"] for t in nd]), np.array([t["lon"] for t in nd]))
        else:
            x, y = [t["x_km"] for t in nd], [t["y_km"] for t in nd]
        ax.plot(x, y, ".", color=MUTED, ms=2 if n_tiles > 300 else 4, label="no wave peak",
                zorder=6)
    if ice is not None and pm is not None:
        from matplotlib.lines import Line2D
        if ice_edge:
            ax.add_line(Line2D([], [], color="white", lw=1.4, label="ice edge"))
        ax.add_line(Line2D([], [], color="#00e5ff", lw=1.4, ls="--", label="swell limit in the ice"))
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        if ice is not None and pm is not None:      # dark frame: the white ice-edge line stays visible
            leg = ax.legend(loc="lower right", fontsize=16, frameon=True, facecolor="#3a3a3a",
                            edgecolor="none", framealpha=0.85, labelcolor="white")
            leg.set_zorder(10)
        else:
            ax.legend(loc="lower right", fontsize=8, frameon=False)
    cb2 = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb2.set_label("sigma0 (dB)", color=INK, fontsize=8)
    info = "%.1f km tiles, peak axis within +/-%s deg of %.0f deg" % (
        tile_m / 1e3, "%g" % result.config.dir_window if result.config.dir_window else "180",
        result.median_axis_img)
    name = result.name if title is None else title
    ax.set_title(_named(name, "(%s)" % info, "  ") if name else info,
                 fontsize=10, color=INK, loc="left")
    _finish(ax, pm, result)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _tile_grid(result, key):
    nr = max(t["tile_row"] for t in result.tiles) + 1
    nc = max(t["tile_col"] for t in result.tiles) + 1
    g = np.full((nr, nc), np.nan)
    for t in result.tiles:
        if t["detected"]:
            g[t["tile_row"], t["tile_col"]] = t[key]
    return g


def plot_maps(result, path):
    """Tile maps of the main wave parameters (detected tiles only)."""
    geo = _georef(result)
    use_geo_dir = geo and any(np.isfinite(t.get("dir_geo", np.nan)) for t in result.detected())
    panels = [("wavelength", "peak wavelength (m)", False, MAP),
              ("dir_geo" if use_geo_dir else "dir_img",
               "wave axis (deg from N, mod 180)" if use_geo_dir else "wave axis (image deg)",
               False, CYC),
              ("wave_energy", "wave modulation energy (log10)", True, MAP),
              ("peak_ratio", "peak / background", False, MAP),
              ("dir_spread", "directional spread (deg)", False, MAP),
              ("azimuth_cutoff_m", "azimuth cut-off (m)", False, MAP)]
    er, ec = _tile_edges_px(result)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, (key, label, log, cmap) in zip(axes.ravel(), panels):
        g = _tile_grid(result, key)
        if log:
            with np.errstate(all="ignore"):
                g = np.log10(g)
        kw = dict(cmap=cmap)
        if cmap == CYC:
            kw.update(vmin=0, vmax=180)
        if geo:
            pm = PolarMap(ax, result.overview_lat, result.overview_lon)
            la, lo = _interp_latlon(result, er, ec)
            im = pm.pcolormesh(la, lo, g, **kw)
            pm.finish(land=False)
        else:
            dy, dx = result.spacing
            im = ax.imshow(g, extent=(ec[0] * dx / 1e3, ec[-1] * dx / 1e3,
                                      er[-1] * dy / 1e3, er[0] * dy / 1e3),
                           interpolation="nearest", **kw)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)
        ax.set_title(label, fontsize=9, color=INK, loc="left")
        _style(ax)
    if result.name:
        fig.suptitle(result.name, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# wavelet products
# ---------------------------------------------------------------------------

SWELL_FIELDS = ("amplitude", "wavelength", "direction", "snr")


def plot_swell_maps(maps, result, prefix, size=(19.5, 18.0), fontsize=18, which=None, scale=1.0, ice=None):
    """One large figure per sub-tile swell field (swell cells only, over the quick-look).

    ``scale`` multiplies the output resolution (same layout, scale x more pixels).

    Writes ``<prefix>_amplitude.png``, ``_wavelength.png``, ``_direction.png`` and
    ``_snr.png``; returns their paths. The tile grid is drawn in white.
    """
    geo = _georef(result) and maps.lat is not None
    use_geo_dir = geo and np.isfinite(maps.dir_geo[maps.mask]).any()
    lmin, lmax = maps.config.wavelength_range
    with np.errstate(invalid="ignore"):
        log_snr = np.log10(maps.snr)
    fields = {
        "amplitude": (maps.amplitude, "swell modulation amplitude sqrt(2E)", dict(cmap=SEQ)),
        "wavelength": (maps.wavelength, "local wavelength (m)",
                       dict(cmap=MAP, vmin=lmin, vmax=lmax)),
        "direction": (maps.dir_geo if use_geo_dir else maps.dir_img,
                      "wave axis (deg from N, mod 180)" if use_geo_dir else
                      "wave axis (image deg, mod 180)", dict(cmap=CYC, vmin=0, vmax=180)),
        "snr": (log_snr, "log10 local SNR", dict(cmap=MAP)),
    }
    paths = []
    for name in (which or SWELL_FIELDS):
        field, label, kw = fields[name]
        v = np.where(maps.mask, field, np.nan)
        fig, ax = plt.subplots(figsize=size)
        pm = PolarMap(ax, result.overview_lat, result.overview_lon) if geo else None
        _background(ax, result, pm)
        if pm is not None:
            im = pm.pcolormesh(maps.lat, maps.lon, v, rasterized=True, **kw)
        else:
            im = ax.imshow(v, extent=maps.extent_km(), interpolation="nearest", **kw)
        _tile_grid_lines(ax, result, pm)
        draw_ice_outline(ax, pm, ice, lw=1.4)
        draw_swell_limit(ax, pm, ice, lw=1.6)
        cb = fig.colorbar(im, ax=ax, fraction=0.023, shrink=0.5, pad=0.02)
        cb.ax.tick_params(labelsize=fontsize - 4)
        cb.set_label(label, fontsize=fontsize - 2, color=INK)
        ax.set_title(_named(result.name, "%s  (wavelet tracking %g-%g m; white = tile grid)"
                            % (label, lmin, lmax)), fontsize=fontsize, color=INK, loc="left")
        if pm is not None:
            pm.finish(land=False, fontsize=fontsize - 4)
        else:
            ax.set_xlabel("columns / range (km)", fontsize=fontsize - 2)
            ax.set_ylabel("rows / azimuth (km)", fontsize=fontsize - 2)
        _style(ax)
        ax.tick_params(labelsize=fontsize - 4)
        fig.tight_layout()
        path = "%s_%s.png" % (prefix, name)
        fig.savefig(path, dpi=100 * scale)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_rays_map(rays, result, path, scene_geo=None):
    """Rays over the quick-look, coloured by their energy attenuation rate (1/km)."""
    good = [r for r in rays if r.get("ok")]
    fig, ax, pm = _new_map(result, (11, 11))
    _background(ax, result, pm)
    if good:
        segs = []
        for r in good:
            if pm is not None and "start_latlon" in r:
                (la0, lo0), (la1, lo1) = r["start_latlon"], r["end_latlon"]
                x, y = pm.xy(np.array([la0, la1]), np.array([lo0, lo1]))
                segs.append([[x[0], y[0]], [x[1], y[1]]])
            else:
                segs.append([np.array(r["start_xy"]) / 1e3, np.array(r["end_xy"]) / 1e3])
        vals = np.array([r["alpha_per_km"] for r in good])
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "rays", plt.get_cmap("Purples")(np.linspace(0.4, 1.0, 256)))  # no near-white end
        lc = LineCollection(segs, cmap=cmap, linewidths=4, capstyle="round", zorder=7)
        lc.set_array(vals)
        ax.add_collection(lc)
        for r, sg in zip(good, segs):
            ax.annotate("", xy=sg[1], xytext=sg[0], zorder=8,
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0,
                                        shrinkB=0, alpha=0.7))
            ax.text(sg[0][0], sg[0][1], str(r["ray"]), fontsize=8, color=INK, zorder=9,
                    ha="right", va="bottom")
        cb = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.02, shrink=0.6)
        cb.set_label("energy attenuation rate alpha (1/km)", fontsize=8, color=INK)
    ax.set_title(_named(result.name, "attenuation along rays (arrows = propagation)"),
                 fontsize=10, color=INK, loc="left")
    _finish(ax, pm, result)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ray_profiles(rays, path):
    """Small multiples: ln(E) along each ray with its fit, plus alpha across rays."""
    good = [r for r in rays if r.get("ok")]
    if not good:
        return
    n = len(good)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol)) + 1
    fig = plt.figure(figsize=(3.6 * ncol, 2.8 * nrow))
    for i, r in enumerate(good):
        ax = fig.add_subplot(nrow, ncol, i + 1)
        x = np.array(r["x"]) / 1e3
        ax.plot(x, r["lnE"], "o", ms=3.5, color="#3a6ea5", mec="white", mew=0.6)
        ax.plot(x, r["intercept"] - r["alpha"] * x * 1e3, color=INK, lw=1.5)
        ax.set_title("ray %d (offset %.0f km): alpha=%.3f /km"
                     % (r["ray"], r["offset_km"], r["alpha_per_km"]), fontsize=7, color=INK,
                     loc="left")
        ax.tick_params(labelsize=6)
        ax.grid(color="#eeeeee", lw=0.5)
        _style(ax)
        ax.tick_params(labelsize=6)
    ax = fig.add_subplot(nrow, 1, nrow)
    off = np.array([r["offset_km"] for r in good])
    a = np.array([r["alpha_per_km"] for r in good])
    lo = np.array([r["alpha_lo"] for r in good]) * 1e3
    hi = np.array([r["alpha_hi"] for r in good]) * 1e3
    ax.errorbar(off, a, yerr=[a - lo, hi - a], fmt="o", ms=5, color="#5b3f99", ecolor="#b9add6",
                elinewidth=2, capsize=0)
    ax.set_xlabel("ray offset across the wave direction (km)", fontsize=8)
    ax.set_ylabel("alpha (1/km), 95% CI", fontsize=8)
    ax.grid(color="#eeeeee", lw=0.5)
    _style(ax)
    fig.text(0.01, 0.995, "ln(swell energy) vs distance along ray (km); bin medians + Theil-Sen fit",
             fontsize=9, color=INK, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_crests(sigma0, swell, origin, spacing, path, title=""):
    """Zoom: sigma0 and the band-passed swell (crests) of a window, image coordinates."""
    dy, dx = spacing
    r0, c0 = origin
    h, w = sigma0.shape
    ext = (c0 * dx / 1e3, (c0 + w) * dx / 1e3, (r0 + h) * dy / 1e3, r0 * dy / 1e3)
    with np.errstate(all="ignore"):
        db = 10 * np.log10(sigma0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6))
    lo, hi = np.nanpercentile(db, [2, 98])
    axes[0].imshow(db, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    axes[0].set_title("sigma0 (dB)", fontsize=9, color=INK, loc="left")
    a = np.nanpercentile(np.abs(swell), 99)
    axes[1].imshow(swell, cmap="RdBu_r", vmin=-a, vmax=a, extent=ext)
    axes[1].set_title("swell band-pass (relative modulation)", fontsize=9, color=INK, loc="left")
    for ax in axes:
        ax.set_xlabel("columns / range (km)", fontsize=8)
        ax.set_ylabel("rows / azimuth (km)", fontsize=8)
        _style(ax)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# spectra and attenuation
# ---------------------------------------------------------------------------

def plot_spectra(result, path, n=6):
    """Smoothed image spectra (log) of the strongest detections, k in rad/m."""
    ids = sorted(result.spectra, key=lambda i: -result.tiles[i]["peak_ratio"])[:n]
    if not ids:
        return
    cfg = result.config.spectral
    ncol = min(3, len(ids))
    nrow = int(np.ceil(len(ids) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4 * nrow), squeeze=False)
    kmax = 2 * np.pi / cfg.wavelength_min * 1.6
    for ax, i in zip(axes.ravel(), ids):
        a, t = result.spectra[i], result.tiles[i]
        kx, ky = 2 * np.pi * a["kx"], 2 * np.pi * a["ky"]
        ax.pcolormesh(kx, ky, np.log10(a["P"] / a["bg"]).clip(0, None), cmap=MAP)
        ax.contour(kx, ky, a["region"], levels=[0.5], colors=INK, linewidths=1)
        for L in sorted({cfg.wavelength_max, cfg.wavelength_min, 300.0, 150.0}):
            k = 2 * np.pi / L
            if k < kmax:
                ax.add_patch(plt.Circle((0, 0), k, fill=False, color=MUTED, lw=0.6, ls="--"))
                ax.text(k * 0.707, k * 0.707, "%d m" % L, fontsize=6, color=MUTED)
        ax.set_xlim(-kmax, kmax)
        ax.set_ylim(kmax, -kmax)  # rows increase downwards, as in the image
        ax.set_aspect("equal")
        ax.set_title("tile %d: L=%.0f m, dir=%.0f deg, R=%.1f"
                     % (i, t["wavelength"], t["dir_img"], t["peak_ratio"]), fontsize=8, color=INK)
        ax.set_xlabel("k_col (rad/m)", fontsize=8)
        ax.set_ylabel("k_row (rad/m)", fontsize=8)
        _style(ax)
    for ax in axes.ravel()[len(ids):]:
        ax.axis("off")
    fig.suptitle("log10(spectrum / background); outlined = peak region", fontsize=9, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_attenuation(fit, path, point_label="tiles"):
    if not fit.get("ok"):
        return
    x = np.array(fit["x"]) / 1e3
    y = np.array(fit["lnE"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, "o", ms=5, color="#3a6ea5", mec="white", mew=1, label=point_label)
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, fit["intercept"] - fit["alpha"] * xx * 1e3, color=INK, lw=2,
            label="Theil-Sen fit")
    ax.text(0.98, 0.95, "alpha = %.2e 1/m (energy)\n95%%: [%.2e, %.2e]\ne-folding = %.1f km"
            % (fit["alpha"], fit["alpha_lo"], fit["alpha_hi"], fit["e_folding_km"]),
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
    ax.set_xlabel(fit["coordinate"].replace("(m)", "(km)"), fontsize=9)
    ax.set_ylabel("ln(wave modulation energy)", fontsize=9)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# ice mask
# ---------------------------------------------------------------------------

def plot_ice_mask(im, path, edge_line=None, validation=None, title=""):
    """Ice-mask diagnostics: cross-pol, co-pol, cross/co-pol ratio, P(ice), mask (+ reference
    edge) and the (cross-pol, ratio) feature space."""
    geo = im.lat is not None
    land = im.land if im.land is not None else np.zeros(im.mask.shape, bool)
    f = im.features
    xpol = np.where(land, np.nan, im.crosspol_db)
    copol = np.where(land, np.nan, f.get("copol", np.full(xpol.shape, np.nan)))
    ratio = xpol - copol
    p = np.where(land, np.nan, im.p_ice)
    mk = np.where(im.valid, im.mask.astype(float), np.nan)
    lim = lambda a, q=(2, 98): np.nanpercentile(a, q) if np.isfinite(a).any() else (0, 1)
    panels = [(xpol, "cross-pol, noise corrected (dB)", dict(cmap="gray", vmin=lim(xpol)[0], vmax=lim(xpol)[1])),
              (copol, "co-pol, noise corrected (dB)", dict(cmap="gray", vmin=lim(copol)[0], vmax=lim(copol)[1])),
              (ratio, "cross / co-pol ratio (dB)", dict(cmap=MAP, vmin=lim(ratio)[0], vmax=lim(ratio)[1])),
              (p, "P(ice)", dict(cmap="RdBu", vmin=0, vmax=1)),
              (mk, "ice mask (blue) / water (light)", dict(cmap="Blues", vmin=-0.3, vmax=1.2))]
    has_sic = im.sic is not None and np.isfinite(im.sic).any()
    if has_sic:
        panels.insert(3, (np.where(land, np.nan, im.sic), "passive-microwave SIC prior (%%), max "
                          "within %g km" % im.config.sic_radius_km, dict(cmap=MAP, vmin=0, vmax=100)))
    ncol = 4 if has_sic else 3
    fig, axes = plt.subplots(2, ncol, figsize=(6.7 * ncol, 12))
    for ax, (a, label, kw) in zip(axes.ravel(), panels):
        if geo:
            pm = PolarMap(ax, im.lat, im.lon)
            q = pm.pcolormesh(im.lat, im.lon, a, rasterized=True, **kw)
            if edge_line is not None:
                ax.plot(*pm.xy(edge_line[1], edge_line[0]), color="#e8590c", lw=1.5, zorder=8,
                        label="reference ice edge")
            pm.finish(land=True)
        else:
            q = ax.imshow(a, interpolation="nearest", **kw)
        cb = fig.colorbar(q, ax=ax, fraction=0.03, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        ax.set_title(label, fontsize=9, color=INK, loc="left")
        _style(ax)
    if edge_line is not None and geo:
        axes.ravel()[len(panels) - 1].legend(loc="lower right", fontsize=8, frameon=False)
    for ax in axes.ravel()[len(panels) + 1:]:
        ax.axis("off")
    # feature space
    ax = axes.ravel()[len(panels)]
    ok = np.isfinite(xpol) & np.isfinite(ratio) & im.valid
    if validation is not None:
        ref, sc = validation["reference"], validation["scored"]
        for sel, col, lab in ((ok & sc & ref, "#1f5fa8", "ice side of reference"),
                              (ok & sc & ~ref, "#e8590c", "water side of reference"),
                              (ok & ~sc, "#bbbbbb", "not scored")):
            ax.plot(xpol[sel], ratio[sel], ".", ms=1.5, alpha=0.3, color=col, label=lab, rasterized=True)
        ax.legend(markerscale=6, fontsize=8, frameon=False, loc="lower right")
    else:
        ax.plot(xpol[ok], ratio[ok], ".", ms=1.5, alpha=0.3, color="#3a6ea5", rasterized=True)
    for k, c in enumerate(im.gmm.get("classes", [])):
        ax.plot(c["crosspol_db"], c["ratio_db"], "o" if k == im.gmm.get("ice_class") else "s",
                ms=9, mfc="white", mec=INK, mew=1.5, zorder=5)
        ax.annotate(("ICE " if k == im.gmm.get("ice_class") else "") + "class %d" % k,
                    (c["crosspol_db"], c["ratio_db"]), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, color=INK)
    ax.set_xlabel("cross-pol (dB)", fontsize=8)
    ax.set_ylabel("cross / co-pol ratio (dB)", fontsize=8)
    ax.set_title("feature space (%s; class means at median incidence)" % im.method_used,
                 fontsize=9, color=INK, loc="left")
    ax.grid(color="#eeeeee", lw=0.5)
    _style(ax)
    sub = ""
    if validation is not None:
        sub = ("  |  vs reference: accuracy %.1f %%, ice recall %.1f %%, precision %.1f %%"
               % (100 * validation["accuracy"], 100 * validation["ice_recall"],
                  100 * validation["ice_precision"]))
    fig.suptitle(_named(title, "ice mask from cross-pol and cross/co-pol ratio" + sub),
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)
