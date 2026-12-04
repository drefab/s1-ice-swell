"""Readers for Sentinel-1 IW data.

Every reader exposes the same small interface (``SceneReader``):

* ``shape``            -> (rows, cols) of the full image
* ``spacing``          -> (dy, dx) pixel spacing in metres (rows, cols)
* ``read(r0, c0, h, w)`` -> calibrated sigma0 (linear, float32, NaN = no data)
* ``geo(rows, cols)``  -> (lat, lon, incidence) arrays, or None if unknown

Supported inputs
----------------
* Sentinel-1 IW GRD ``.SAFE`` directory (GRDH / GRDM). Digital numbers are
  calibrated to sigma0 with the calibration LUT of the product; geolocation and
  incidence angle come from the annotation geolocation grid.
  Rows are azimuth, columns are ground range.
* GeoTIFF of sigma0 (linear or dB, e.g. exported from SNAP / ESA SNAP / GDAL),
  optionally thermal-noise corrected. Requires ``rasterio`` for georeferencing.
* ``.npy`` array of sigma0 (linear) with user-given pixel spacing.

Measurement TIFFs are read window by window with ``rasterio`` when available so
that full scenes (~25000 x 17000 px) do not need to fit in memory. Without
rasterio, ``tifffile`` (memory-mapped) or Pillow (full load) are used.
"""
from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator, interp1d

try:  # optional, preferred
    import rasterio
    from rasterio.windows import Window
except ImportError:  # pragma: no cover
    rasterio = None

try:  # optional
    import tifffile
except ImportError:  # pragma: no cover
    tifffile = None

EARTH_RADIUS = 6371008.8


class SceneReader:
    """Base class. Subclasses fill ``shape``, ``spacing`` and implement ``read``."""

    name = "scene"
    shape: Tuple[int, int] = (0, 0)
    spacing: Tuple[float, float] = (10.0, 10.0)
    # True when rows = azimuth and cols = range (radar geometry, e.g. GRD).
    radar_geometry = False
    meta: dict = {}

    def read(self, r0: int, c0: int, h: int, w: int) -> np.ndarray:
        raise NotImplementedError

    def geo(self, rows, cols):
        return None

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

class _TiffBand:
    """Windowed access to band 1 of a TIFF with whatever library is installed."""

    def __init__(self, path: str):
        self._ds = None
        self._arr = None
        if rasterio is not None:
            self._ds = rasterio.open(path)
            self.shape = (self._ds.height, self._ds.width)
            return
        if tifffile is not None:
            try:
                self._arr = tifffile.memmap(path, mode="r")
            except Exception:
                self._arr = tifffile.imread(path)
        else:
            from PIL import Image

            Image.MAX_IMAGE_PIXELS = None
            self._arr = np.array(Image.open(path))
        if self._arr.ndim == 3:
            self._arr = self._arr[..., 0]
        self.shape = self._arr.shape[:2]

    @property
    def dataset(self):
        return self._ds

    def read(self, r0, c0, h, w) -> np.ndarray:
        if self._ds is not None:
            return self._ds.read(1, window=Window(c0, r0, w, h))
        return np.asarray(self._arr[r0:r0 + h, c0:c0 + w])

    def close(self):
        if self._ds is not None:
            self._ds.close()


def _clip_window(shape, r0, c0, h, w):
    r0, c0 = max(r0, 0), max(c0, 0)
    h = min(h, shape[0] - r0)
    w = min(w, shape[1] - c0)
    return r0, c0, h, w


def _floats(text: str) -> np.ndarray:
    return np.array(text.split(), dtype=float)


class _GridInterpolator:
    """Interpolates lat/lon/incidence given at scattered (line, pixel) points."""

    def __init__(self, lines, pixels, lat, lon, inc=None):
        lon = np.asarray(lon, dtype=float)
        self._lon0 = lon[0]
        lon_unwrapped = (lon - self._lon0 + 180.0) % 360.0 - 180.0 + self._lon0
        values = [lat, lon_unwrapped] + ([inc] if inc is not None else [])
        pts = np.column_stack([lines, pixels]).astype(float)
        self._f = LinearNDInterpolator(pts, np.column_stack(values))
        self._has_inc = inc is not None

    def __call__(self, rows, cols):
        rows = np.atleast_1d(np.asarray(rows, dtype=float))
        cols = np.atleast_1d(np.asarray(cols, dtype=float))
        v = self._f(rows, cols)
        lat, lon = v[:, 0], (v[:, 1] + 180.0) % 360.0 - 180.0
        inc = v[:, 2] if self._has_inc else np.full_like(lat, np.nan)
        return lat, lon, inc


# ---------------------------------------------------------------------------
# Sentinel-1 SAFE (GRD)
# ---------------------------------------------------------------------------

class SafeScene(SceneReader):
    """Sentinel-1 IW GRD product in SAFE format (unzipped)."""

    radar_geometry = True

    @staticmethod
    def polarisations(safe_dir: str):
        """Polarisations available in a SAFE product, e.g. ['vh', 'vv']."""
        tiffs = glob.glob(os.path.join(safe_dir, "measurement", "*.tif*"))
        return sorted({os.path.basename(t).split("-")[3].lower() for t in tiffs})

    def __init__(self, safe_dir: str, polarisation: Optional[str] = None, denoise: bool = False):
        """``denoise``: subtract the thermal noise (noise-*.xml range and azimuth LUTs),
        sigma0 = (DN^2 - N) / A^2. Essential for cross-pol (HV/VH) over open water,
        which is close to the noise floor."""
        if safe_dir.lower().endswith(".zip"):
            raise ValueError("Please unzip the SAFE product first: %s" % safe_dir)
        tiffs = sorted(glob.glob(os.path.join(safe_dir, "measurement", "*.tif*")))
        if not tiffs:
            raise FileNotFoundError("No measurement TIFF in %s" % safe_dir)
        by_pol = {os.path.basename(t).split("-")[3].lower(): t for t in tiffs}
        if polarisation:
            pol = polarisation.lower()
            if pol not in by_pol:
                raise ValueError("Polarisation %s not in product (%s)" % (pol, list(by_pol)))
        else:  # co-pol first: HH is best for waves in ice, less thermal noise
            pol = next((p for p in ("hh", "vv") if p in by_pol), sorted(by_pol)[0])
        tif = by_pol[pol]
        base = os.path.splitext(os.path.basename(tif))[0]
        ann = os.path.join(safe_dir, "annotation", base + ".xml")
        cal = os.path.join(safe_dir, "annotation", "calibration", "calibration-" + base + ".xml")

        self.safe_name = os.path.basename(os.path.normpath(safe_dir))
        self.name = self.safe_name
        self.polarisation = pol
        self._band = _TiffBand(tif)
        self._parse_annotation(ann)
        self._parse_calibration(cal)
        # short display name, e.g. "S1A IW 2023-05-20 08:47:29 UTC" (full name in safe_name)
        m = self.meta
        if m.get("mission") and m.get("start_time"):
            self.name = "%s %s %s UTC" % (m["mission"], m.get("mode") or "",
                                          m["start_time"][:19].replace("T", " "))
        self.denoise = denoise
        if denoise:
            self._parse_noise(os.path.join(safe_dir, "annotation", "calibration",
                                           "noise-" + base + ".xml"))
        if tuple(self._band.shape) != tuple(self.shape):
            raise ValueError("TIFF shape %s != annotation shape %s" % (self._band.shape, self.shape))

    def _parse_annotation(self, path):
        root = ET.parse(path).getroot()
        info = root.find("imageAnnotation/imageInformation")
        self.shape = (int(info.findtext("numberOfLines")), int(info.findtext("numberOfSamples")))
        self.spacing = (float(info.findtext("azimuthPixelSpacing")),
                        float(info.findtext("rangePixelSpacing")))
        prod = root.find("generalAnnotation/productInformation")
        hdr = root.find("adsHeader")
        self.meta = {
            "mission": hdr.findtext("missionId"),
            "mode": hdr.findtext("mode"),
            "product_type": hdr.findtext("productType"),
            "polarisation": hdr.findtext("polarisation"),
            "start_time": hdr.findtext("startTime"),
            "stop_time": hdr.findtext("stopTime"),
            "pass": prod.findtext("pass") if prod is not None else None,
            "platform_heading": float(prod.findtext("platformHeading")) if prod is not None else None,
        }
        pts = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
        arr = np.array([[float(p.findtext(k)) for k in
                         ("line", "pixel", "latitude", "longitude", "incidenceAngle")] for p in pts])
        self._geo = _GridInterpolator(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4])

    def _parse_calibration(self, path):
        root = ET.parse(path).getroot()
        vecs = root.findall("calibrationVectorList/calibrationVector")
        self._cal_lines = np.array([int(v.findtext("line")) for v in vecs])
        self._cal_pixels = [_floats(v.findtext("pixel")) for v in vecs]
        self._cal_sigma = [_floats(v.findtext("sigmaNought")) for v in vecs]

    def _parse_noise(self, path):
        """Thermal noise LUTs. IPF >= 2.9: range vectors + azimuth blocks; older: noiseLut."""
        root = ET.parse(path).getroot()
        vecs, key = root.findall("noiseRangeVectorList/noiseRangeVector"), "noiseRangeLut"
        if not vecs:
            vecs, key = root.findall("noiseVectorList/noiseVector"), "noiseLut"
        self._nr_lines = np.array([int(v.findtext("line")) for v in vecs])
        self._nr_pixels = [_floats(v.findtext("pixel")) for v in vecs]
        self._nr_lut = [_floats(v.findtext(key)) for v in vecs]
        self._naz = []
        for v in root.findall("noiseAzimuthVectorList/noiseAzimuthVector"):
            self._naz.append(dict(
                fa=int(v.findtext("firstAzimuthLine")), la=int(v.findtext("lastAzimuthLine")),
                fr=int(v.findtext("firstRangeSample")), lr=int(v.findtext("lastRangeSample")),
                line=_floats(v.findtext("line")), lut=_floats(v.findtext("noiseAzimuthLut"))))

    @staticmethod
    def _lut_window(lines, pixels, values, r0, c0, h, w):
        """Bilinear interpolation of LUT vectors (one per annotated line) over a window."""
        rows = np.arange(r0, r0 + h)
        cols = np.arange(c0, c0 + w)
        i0 = max(np.searchsorted(lines, r0, side="right") - 1, 0)
        i1 = min(np.searchsorted(lines, r0 + h - 1, side="left") + 1, len(lines))
        if i1 - i0 < 2:
            i0, i1 = max(min(i0, len(lines) - 2), 0), min(max(i1, 2), len(lines))
        per_vec = np.array([np.interp(cols, pixels[i], values[i]) for i in range(i0, i1)])
        if len(per_vec) == 1:
            return np.broadcast_to(per_vec[0], (h, w))
        f = interp1d(lines[i0:i1], per_vec, axis=0, bounds_error=False,
                     fill_value=(per_vec[0], per_vec[-1]))
        return f(rows)

    def _sigma_lut(self, r0, c0, h, w):
        return self._lut_window(self._cal_lines, self._cal_pixels, self._cal_sigma, r0, c0, h, w)

    def _noise(self, r0, c0, h, w):
        """Thermal noise power (DN^2 units) over a window: range LUT x azimuth LUT."""
        n = self._lut_window(self._nr_lines, self._nr_pixels, self._nr_lut, r0, c0, h, w)
        if not self._naz:
            return n
        az = np.ones((h, w))
        for b in self._naz:
            ra, rb = max(b["fa"], r0), min(b["la"], r0 + h - 1)
            ca, cb = max(b["fr"], c0), min(b["lr"], c0 + w - 1)
            if ra > rb or ca > cb:
                continue
            rows = np.arange(ra, rb + 1)
            vals = np.interp(rows, b["line"], b["lut"]) if len(b["line"]) > 1 \
                else np.full(len(rows), b["lut"][0])
            az[ra - r0:rb - r0 + 1, ca - c0:cb - c0 + 1] = vals[:, None]
        return n * az

    def read(self, r0, c0, h, w, allow_negative=False):
        """Calibrated sigma0 (linear). With ``denoise``, values can be <= 0 where the
        signal is below the noise floor: they are NaN unless ``allow_negative`` (useful
        for unbiased averages over dark water)."""
        r0, c0, h, w = _clip_window(self.shape, r0, c0, h, w)
        dn = self._band.read(r0, c0, h, w).astype(np.float32)
        lut = self._sigma_lut(r0, c0, h, w)
        p = dn * dn
        if self.denoise:
            p = p - self._noise(r0, c0, h, w)
        sigma0 = (p / (lut * lut)).astype(np.float32)
        sigma0[dn <= 0] = np.nan  # no-data border
        if self.denoise and not allow_negative:
            sigma0[sigma0 <= 0] = np.nan
        return sigma0

    def geo(self, rows, cols):
        return self._geo(rows, cols)

    def close(self):
        self._band.close()


# ---------------------------------------------------------------------------
# GeoTIFF (preprocessed sigma0)
# ---------------------------------------------------------------------------

class GeoTiffScene(SceneReader):
    """Single-band sigma0 GeoTIFF (linear or dB).

    ``units``: 'auto' (dB if the median is negative), 'linear' or 'db'.
    ``pixel_spacing``: (dy, dx) in metres; derived from the transform if omitted.
    ``radar_geometry``: set True if the image is still in GRD geometry
    (rows = azimuth); needed only for the azimuth cut-off estimate.
    """

    def __init__(self, path, units="auto", pixel_spacing=None, radar_geometry=False,
                 nodata=None):
        self.name = os.path.splitext(os.path.basename(path))[0]
        self._band = _TiffBand(path)
        self.shape = tuple(self._band.shape)
        self.radar_geometry = radar_geometry
        ds = self._band.dataset
        self._transform = ds.transform if ds is not None else None
        self._crs = ds.crs if ds is not None else None
        self._nodata = nodata if nodata is not None else (ds.nodata if ds is not None else None)
        self.meta = {"source": path}

        if pixel_spacing is not None:
            self.spacing = tuple(float(s) for s in pixel_spacing)
        elif self._crs is not None and self._transform is not None and not self._transform.is_identity:
            a, e = abs(self._transform.a), abs(self._transform.e)
            if self._crs.is_geographic:
                lat, _, _ = self.geo([self.shape[0] / 2], [self.shape[1] / 2])
                m = np.pi / 180 * EARTH_RADIUS
                self.spacing = (e * m, a * m * np.cos(np.radians(lat[0])))
            else:
                self.spacing = (e, a)
        else:
            raise ValueError("Cannot infer pixel spacing; pass pixel_spacing=(dy, dx)")

        if units == "auto":
            h, w = self.shape
            s = self._raw(h // 2 - 256, w // 2 - 256, 512, 512)
            units = "db" if np.nanmedian(s) < 0 else "linear"
        self.units = units

    def _raw(self, r0, c0, h, w):
        r0, c0, h, w = _clip_window(self.shape, r0, c0, h, w)
        x = self._band.read(r0, c0, h, w).astype(np.float32)
        if self._nodata is not None:
            x[x == self._nodata] = np.nan
        return x

    def read(self, r0, c0, h, w, allow_negative=False):
        x = self._raw(r0, c0, h, w)
        if self.units == "db":
            x = np.power(10.0, x / 10.0, dtype=np.float32)
        if not allow_negative:
            x[~(x > 0)] = np.nan
        return x

    def geo(self, rows, cols):
        if self._crs is None or self._transform is None or self._transform.is_identity:
            return None
        from rasterio.transform import xy
        from rasterio.warp import transform as warp

        rows = np.atleast_1d(rows)
        cols = np.atleast_1d(cols)
        xs, ys = xy(self._transform, rows, cols, offset="center")
        if self._crs.is_geographic:
            lon, lat = np.asarray(xs), np.asarray(ys)
        else:
            lon, lat = warp(self._crs, "EPSG:4326", list(np.ravel(xs)), list(np.ravel(ys)))
            lon, lat = np.asarray(lon), np.asarray(lat)
        return lat, lon, np.full(lat.shape, np.nan)

    def close(self):
        self._band.close()


# ---------------------------------------------------------------------------
# In-memory array (tests, synthetic data, custom pipelines)
# ---------------------------------------------------------------------------

class ArrayScene(SceneReader):
    """Wraps a sigma0 array (linear). ``geo_func(rows, cols) -> (lat, lon, inc)``."""

    def __init__(self, sigma0: np.ndarray, pixel_spacing=(10.0, 10.0),
                 geo_func: Optional[Callable] = None, radar_geometry=True, name="array"):
        self._a = np.asarray(sigma0, dtype=np.float32)
        self.shape = self._a.shape
        self.spacing = tuple(float(s) for s in pixel_spacing)
        self._geo_func = geo_func
        self.radar_geometry = radar_geometry
        self.name = name
        self.meta = {}

    def read(self, r0, c0, h, w, allow_negative=False):
        r0, c0, h, w = _clip_window(self.shape, r0, c0, h, w)
        return self._a[r0:r0 + h, c0:c0 + w].copy()

    def geo(self, rows, cols):
        return None if self._geo_func is None else self._geo_func(rows, cols)


def open_scene(path: str, polarisation=None, pixel_spacing=None, units="auto",
               radar_geometry=False) -> SceneReader:
    """Open a SAFE directory, a GeoTIFF or a ``.npy`` sigma0 array."""
    if os.path.isdir(path):
        return SafeScene(path, polarisation)
    if path.lower().endswith(".npy"):
        return ArrayScene(np.load(path, mmap_mode="r"), pixel_spacing or (10.0, 10.0),
                          radar_geometry=True, name=os.path.basename(path))
    return GeoTiffScene(path, units=units, pixel_spacing=pixel_spacing,
                        radar_geometry=radar_geometry)


def load_mask(path: str) -> np.ndarray:
    """Load an ice mask (1/True = sea ice) from .npy or any TIFF."""
    if path.lower().endswith(".npy"):
        m = np.load(path)
    else:
        band = _TiffBand(path)
        m = band.read(0, 0, *band.shape)
        band.close()
    return np.asarray(m) > 0
