"""Polar stereographic projection and map decorations (no cartopy/pyproj needed).

Uses the standard sea-ice grids on the WGS84 ellipsoid:
* north: NSIDC Sea Ice Polar Stereographic North, EPSG:3413
  (true-scale latitude 70 N, central meridian 45 W)
* south: NSIDC Sea Ice Polar Stereographic South, EPSG:3031 / 3976 family
  (true-scale latitude 71 S, central meridian 0)
Formulas: Snyder (1987), Map Projections - A Working Manual, eqs. 15-9, 21-33/34.
"""
from __future__ import annotations

import numpy as np

A_WGS84 = 6378137.0
E_WGS84 = 0.0818191908426215
GRIDS = {"north": dict(lat_ts=70.0, lon0=-45.0, epsg=3413),
         "south": dict(lat_ts=-71.0, lon0=0.0, epsg=3031)}


def hemisphere(lat) -> str:
    return "north" if np.nanmean(lat) >= 0 else "south"


def _t(phi, e):
    s = np.sin(phi)
    return np.tan(np.pi / 4 - phi / 2) / ((1 - e * s) / (1 + e * s)) ** (e / 2)


def project(lat, lon, hemi="north", a=A_WGS84, e=E_WGS84, lat_ts=None, lon0=None):
    """lat/lon (deg) -> polar stereographic x, y (m).

    Defaults: the NSIDC grids on WGS84 (EPSG:3413 / 3031). ``a``, ``e``, ``lat_ts`` and
    ``lon0`` allow other grids, e.g. EPSG:3411 (Hughes 1980 ellipsoid) of AMSR2 products."""
    g = dict(GRIDS[hemi])
    if lat_ts is not None:
        g["lat_ts"] = lat_ts
    if lon0 is not None:
        g["lon0"] = lon0
    sgn = 1.0 if hemi == "north" else -1.0
    phi = np.radians(sgn * np.asarray(lat, float))
    lam = np.radians(sgn * np.asarray(lon, float))
    lam0 = np.radians(sgn * g["lon0"])
    phic = np.radians(sgn * g["lat_ts"])
    mc = np.cos(phic) / np.sqrt(1 - (e * np.sin(phic)) ** 2)
    rho = a * mc * _t(phi, e) / _t(phic, e)
    x = rho * np.sin(lam - lam0)
    y = -rho * np.cos(lam - lam0)
    return sgn * x, sgn * y


def destination(lat, lon, bearing_deg, dist_m, R=6371008.8):
    """Point at ``dist_m`` along ``bearing_deg`` from (lat, lon), on the sphere."""
    p1, l1 = np.radians(lat), np.radians(lon)
    b, d = np.radians(bearing_deg), np.asarray(dist_m) / R
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), (np.degrees(l2) + 180) % 360 - 180


def _nice(span, targets=(0.25, 0.5, 1, 2, 5, 10, 15, 30)):
    for t in targets:
        if span / t <= 6:
            return t
    return targets[-1]


class PolarMap:
    """Polar stereographic map on a plain matplotlib Axes, coordinates in km."""

    def __init__(self, ax, lat, lon):
        self.ax = ax
        self.hemi = hemisphere(lat)
        ok = np.isfinite(lat) & np.isfinite(lon)
        self.lat_rng = (np.nanmin(lat[ok]), np.nanmax(lat[ok]))
        lon_ok = lon[ok]
        self.lon_c = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(lon_ok)))))
        dl = (lon_ok - self.lon_c + 180) % 360 - 180
        self.lon_rng = (self.lon_c + dl.min(), self.lon_c + dl.max())
        x, y = self.xy(lat[ok], lon[ok])
        pad = 0.04 * max(np.ptp(x), np.ptp(y))
        self.xlim = (x.min() - pad, x.max() + pad)
        self.ylim = (y.min() - pad, y.max() + pad)

    @property
    def epsg(self):
        return GRIDS[self.hemi]["epsg"]

    def xy(self, lat, lon):
        x, y = project(lat, lon, self.hemi)
        return x / 1e3, y / 1e3

    def pcolormesh(self, lat_c, lon_c, values, **kw):
        """``lat_c``, ``lon_c``: cell-corner arrays, one larger than ``values``."""
        X, Y = self.xy(lat_c, lon_c)
        return self.ax.pcolormesh(X, Y, np.ma.masked_invalid(values), **kw)

    def finish(self, color="#8a8a8a", land=True, fontsize=7):
        ax = self.ax
        ax.set_xlim(*self.xlim)
        ax.set_ylim(*self.ylim)
        ax.set_aspect("equal")
        lat0, lat1 = self.lat_rng
        lon0, lon1 = self.lon_rng
        slat = _nice(lat1 - lat0 + 1e-9)
        slon = _nice(lon1 - lon0 + 1e-9)
        lats = np.arange(np.floor(lat0 / slat) * slat - slat, lat1 + 2 * slat, slat)
        lons = np.arange(np.floor(lon0 / slon) * slon - slon, lon1 + 2 * slon, slon)
        ll = np.linspace(lon0 - 2 * slon, lon1 + 2 * slon, 200)
        pp = np.clip(np.linspace(lat0 - 2 * slat, lat1 + 2 * slat, 200), -89.99, 89.99)
        for la in lats:
            x, y = self.xy(np.full_like(ll, la), ll)
            ax.plot(x, y, color=color, lw=0.5, ls=":", zorder=5)
            self._label(x, y, u"%g°%s" % (abs(la), "N" if la >= 0 else "S"), color, "left", fontsize)
        for lo in lons:
            x, y = self.xy(pp, np.full_like(pp, lo))
            ax.plot(x, y, color=color, lw=0.5, ls=":", zorder=5)
            w = (lo + 180) % 360 - 180
            self._label(x, y, u"%g°%s" % (abs(w), "E" if w >= 0 else "W"), color, "bottom", fontsize)
        if land:
            self._land()
        ax.set_xlabel("x (km)", fontsize=fontsize + 1)
        ax.set_ylabel("y (km)", fontsize=fontsize + 1)
        ax.text(1.0, -0.09, "Polar stereographic EPSG:%d" % self.epsg, transform=ax.transAxes,
                ha="right", va="top", fontsize=fontsize, color=color)

    def _label(self, x, y, text, color, where, fontsize=7):
        x0, x1 = self.xlim
        y0, y1 = self.ylim
        inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        if not inside.any():
            return
        xi, yi = x[inside], y[inside]
        i = np.argmin(xi) if where == "left" else np.argmin(yi)
        self.ax.text(xi[i], yi[i], text, fontsize=fontsize, color=color, zorder=6,
                     ha="left" if where == "left" else "center", va="bottom")

    def _land(self):
        """Land polygons from Natural Earth via cartopy, if installed and cached/online."""
        try:
            import cartopy.feature as cfeature
            from shapely.geometry import box

            lat0, lat1 = self.lat_rng
            lon0, lon1 = self.lon_rng
            bb = box(lon0 - 5, max(lat0 - 3, -90), lon1 + 5, min(lat1 + 3, 90))
            feat = cfeature.NaturalEarthFeature("physical", "land", "10m")
            for geom in feat.intersecting_geometries((lon0 - 5, lon1 + 5, max(lat0 - 3, -90),
                                                      min(lat1 + 3, 90))):
                g = geom.intersection(bb)
                for poly in getattr(g, "geoms", [g]):
                    if poly.is_empty or not hasattr(poly, "exterior"):
                        continue
                    lo, la = np.asarray(poly.exterior.coords).T
                    x, y = self.xy(la, lo)
                    self.ax.fill(x, y, color="#d9d4c7", ec="#a39e90", lw=0.4, zorder=4)
        except Exception:
            pass  # no cartopy / no Natural Earth data offline: graticule only
