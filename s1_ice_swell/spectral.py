"""Image spectra, wave-peak detection and spectral parameters for one tile.

Conventions
-----------
* Wavenumbers are in cycles per metre (``k = 1 / wavelength``); ``kx`` is along
  image columns (range for GRD), ``ky`` along rows (azimuth for GRD).
* Directions in image coordinates are angles of the wave vector measured from
  the +column axis towards the +row axis, in degrees, modulo 180: the intensity
  spectrum of a detected image is point-symmetric, so the propagation sense is
  ambiguous (resolved later from the attenuation, see ``analysis``).
* The spectrum ``P`` is normalised so that ``sum(P) * dkx * dky`` equals the
  variance of the normalised image ``x = I / <I> - 1``. Wave "energy" values are
  therefore dimensionless image-modulation variances.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit


@dataclass
class SpectralConfig:
    sub_size: Optional[int] = None   # Welch sub-window (px); None = auto (see welch_spectrum)
    # small tiles (< 1024 px, e.g. 5 or 2 km) use a 2-D sine multitaper with
    # n_tapers x n_tapers tapers instead of a single window: same statistical
    # stability as the Welch average of large tiles, at ~(n_tapers+1)/2 bins resolution
    n_tapers: int = 3
    sub_overlap: float = 0.5         # Welch overlap fraction
    wavelength_min: float = 200.0    # swell band kept (m)
    wavelength_max: float = 400.0
    clip_percentiles: Tuple[float, float] = (0.5, 99.5)  # tame ridges, icebergs, ships
    smooth_bins: float = 1.0         # Gaussian smoothing of the spectrum (bins)
    axis_mask_bins: int = 0          # mask |kx|, |ky| <= n bins (stripe artefacts); -1 = off
    peak_ratio_threshold: float = 3.0   # min peak / background ratio for detection
    min_region_bins: int = 3         # min size of the peak region (bins)
    region_level: float = 0.5        # peak region = excess >= level * peak excess
    # Straight edges (ice edge, leads, ridges) give radial streaks through k=0, while
    # swell peaks are compact: reject peaks whose radial width / tangential width
    # (k_spread_rel / dir_spread[rad]) exceeds this value.
    max_elongation: float = 2.5
    # ... and peaks radially wider than this fraction of k (or 2 bins, whichever is larger)
    max_k_spread_rel: float = 0.25
    # direction window: search the peak only with a wave axis within +/- dir_half_width
    # of dir_center (image degrees, mod 180). None = all directions.
    dir_center: Optional[float] = None
    dir_half_width: float = 30.0


def preprocess(tile: np.ndarray, spacing, cfg: SpectralConfig):
    """Normalise a sigma0 tile to relative modulation ``I / <I>_local - 1``.

    The local mean is a Gaussian low-pass whose width suppresses variations
    longer than ``wavelength_max`` (floe/lead brightness, incidence trend), while
    keeping >90 % of the variance at ``wavelength_max``.
    Returns the normalised tile and the boolean validity mask.
    """
    dy, dx = spacing
    valid = np.isfinite(tile) & (tile > 0)
    x = np.where(valid, tile, np.nan).astype(np.float64)
    if valid.any():
        lo, hi = np.nanpercentile(x, cfg.clip_percentiles)
        fill = np.nanmedian(x)
    else:
        lo, hi, fill = 0.0, 1.0, 1.0
    x = np.clip(np.where(valid, x, fill), lo, hi)
    s = 0.35 * cfg.wavelength_max
    smooth = ndimage.gaussian_filter(x, sigma=(s / dy, s / dx), mode="reflect")
    x = x / np.maximum(smooth, 1e-12) - 1.0
    x[~valid] = 0.0
    return x, valid


def _sine_tapers(n, k):
    i = np.arange(1, n + 1)
    return np.array([np.sqrt(2.0 / (n + 1)) * np.sin(np.pi * j * i / (n + 1)) for j in range(1, k + 1)])


def welch_spectrum(x: np.ndarray, spacing, cfg: SpectralConfig):
    """2-D power spectrum of a tile. Returns kx, ky (cycles/m), P, n_estimates.

    * tiles >= 1024 px (or an explicit ``sub_size``): Welch average of Hann-windowed
      sub-windows (tile/2, 50 % overlap -> 9 segments);
    * smaller tiles: 2-D sine multitaper (``n_tapers``^2 orthogonal tapers over the
      whole tile), which keeps the full-tile resolution up to ~(n_tapers+1)/2 bins
      while averaging n_tapers^2 nearly independent estimates.
    """
    dy, dx = spacing
    ny, nx = x.shape
    m = min(ny, nx)
    if not cfg.sub_size and m < 1024 and cfg.n_tapers > 1:
        x = x[:m, :m] - x[:m, :m].mean()
        v = _sine_tapers(m, cfg.n_tapers)
        acc = np.zeros((m, m))
        for a_ in v:
            for b_ in v:
                acc += np.abs(np.fft.fft2(x * np.outer(a_, b_))) ** 2
        nest = len(v) ** 2
        P = np.fft.fftshift(acc / nest) * dx * dy        # tapers have unit energy
        kx = np.fft.fftshift(np.fft.fftfreq(m, d=dx))
        ky = np.fft.fftshift(np.fft.fftfreq(m, d=dy))
        return kx, ky, P, nest
    n = min(cfg.sub_size, ny, nx) if cfg.sub_size else (m // 2 if m >= 1024 else m)
    step = max(int(round(n * (1.0 - cfg.sub_overlap))), 1)
    w1 = np.hanning(n)
    win = np.outer(w1, w1)
    wsum = (win ** 2).sum()
    acc = np.zeros((n, n))
    nseg = 0
    for r in range(0, ny - n + 1, step):
        for c in range(0, nx - n + 1, step):
            seg = x[r:r + n, c:c + n]
            seg = (seg - seg.mean()) * win
            acc += np.abs(np.fft.fft2(seg)) ** 2
            nseg += 1
    P = np.fft.fftshift(acc / nseg) * dx * dy / wsum
    kx = np.fft.fftshift(np.fft.fftfreq(n, d=dx))
    ky = np.fft.fftshift(np.fft.fftfreq(n, d=dy))
    return kx, ky, P, nseg


def ring_background_profile(Ps, K, dk, usable):
    """Isotropic background: median of the smoothed spectrum on |k| rings.

    A swell system only occupies a small angular sector of each ring, so the
    ring median is a robust estimate of the speckle + ice-texture continuum.
    Returns a function ``bg(K)`` (log-linear interpolation, positive).
    """
    kmax = K.max()
    edges = np.arange(0.0, kmax + dk, dk)
    idx = np.digitize(K, edges) - 1
    centres, meds = [], []
    for i in range(len(edges) - 1):
        sel = usable & (idx == i)
        if sel.sum() >= 4:
            centres.append(0.5 * (edges[i] + edges[i + 1]))
            meds.append(np.median(Ps[sel]))
    if not centres:
        level = float(np.median(Ps))
        return lambda k: np.full(np.shape(k), level)
    centres = np.array(centres)
    logm = np.log(np.maximum(np.array(meds), 1e-30))
    return lambda k: np.exp(np.interp(k, centres, logm))


def _smoothed_and_masks(kx, ky, P, cfg):
    dkx, dky = kx[1] - kx[0], ky[1] - ky[0]
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)
    Ps = ndimage.gaussian_filter(P, cfg.smooth_bins, mode="nearest") if cfg.smooth_bins > 0 else P
    axis = np.zeros_like(K, dtype=bool)
    if cfg.axis_mask_bins >= 0:
        axis = (np.abs(KX) < (cfg.axis_mask_bins + 0.5) * dkx) | \
               (np.abs(KY) < (cfg.axis_mask_bins + 0.5) * dky)
    return KX, KY, K, Ps, axis


def background_model(kx, ky, P, cfg: "SpectralConfig"):
    """Background spectral density bg(|k|) of a Welch spectrum (see ``analyze_spectrum``)."""
    _, _, K, Ps, axis = _smoothed_and_masks(kx, ky, P, cfg)
    return ring_background_profile(Ps, K, max(kx[1] - kx[0], ky[1] - ky[0]), (K > 0) & ~axis)


def empty_result() -> dict:
    """Per-tile spectral parameters when nothing could be retrieved."""
    return dict(detected=False, peak_ratio=np.nan, snr_db=np.nan, wavelength=np.nan,
                wavenumber_rad=np.nan, dir_img=np.nan, k_spread_rel=np.nan,
                dir_spread=np.nan, wave_energy=np.nan, band_excess_energy=np.nan,
                total_variance=np.nan, region_bins=0, elongation=np.nan)


def analyze_spectrum(kx, ky, P, cfg: SpectralConfig, keep_arrays=False) -> dict:
    """Detect the dominant wave peak and compute its parameters."""
    dkx, dky = kx[1] - kx[0], ky[1] - ky[0]
    KX, KY, K, Ps, axis = _smoothed_and_masks(kx, ky, P, cfg)
    usable = (K > 0) & ~axis
    bg = ring_background_profile(Ps, K, max(dkx, dky), usable)(K)
    ratio = Ps / bg

    kmin, kmax = 1.0 / cfg.wavelength_max, 1.0 / cfg.wavelength_min
    half = (KY > 0) | ((KY == 0) & (KX > 0))
    band = (K >= kmin) & (K <= kmax) & half & usable
    if cfg.dir_center is not None:
        ang = np.degrees(np.arctan2(KY, KX))
        band &= np.abs((ang - cfg.dir_center + 90.0) % 180.0 - 90.0) <= cfg.dir_half_width

    out = empty_result()
    out["total_variance"] = float(P.sum() * dkx * dky)
    if not band.any():
        return out

    band_idx = np.flatnonzero(band)
    ipk = band_idx[np.argmax(ratio.ravel()[band_idx])]
    r_pk = float(ratio.ravel()[ipk])

    excess = Ps - bg
    e_pk = excess.ravel()[ipk]
    widened = (K >= 0.7 * kmin) & (K <= 1.3 * kmax) & half
    lab, _ = ndimage.label((excess >= cfg.region_level * e_pk) & widened)
    region = lab == lab.ravel()[ipk]
    wts = np.clip(excess[region], 0, None)     # the peak may barely exceed the background
    if wts.sum() <= 0:
        return out
    kxr, kyr = KX[region], KY[region]
    kxc, kyc = np.average(kxr, weights=wts), np.average(kyr, weights=wts)
    kc = np.hypot(kxc, kyc)
    theta = np.arctan2(kyc, kxc)
    dang = np.angle(np.exp(1j * (np.arctan2(kyr, kxr) - theta)))  # wrap to (-pi, pi]
    k_spread = np.sqrt(np.average((np.hypot(kxr, kyr) - kc) ** 2, weights=wts))
    dir_spread = np.sqrt(np.average(dang ** 2, weights=wts))

    dk2 = dkx * dky
    out.update(
        peak_ratio=r_pk,
        snr_db=10 * np.log10(r_pk),
        wavelength=1.0 / kc,
        wavenumber_rad=2 * np.pi * kc,
        dir_img=np.degrees(theta) % 180.0,
        k_spread_rel=k_spread / kc,
        dir_spread=np.degrees(dir_spread),
        # both halves of the symmetric spectrum
        wave_energy=float(2 * wts.sum() * dk2),
        band_excess_energy=float(2 * excess[band].sum() * dk2),
        region_bins=int(region.sum()),
        elongation=float(k_spread / kc / max(dir_spread, 1e-6)),
    )
    out["detected"] = bool(
        r_pk >= cfg.peak_ratio_threshold
        and out["region_bins"] >= cfg.min_region_bins
        and out["elongation"] <= cfg.max_elongation
        and k_spread <= max(cfg.max_k_spread_rel * kc, 2 * max(dkx, dky))
        and cfg.wavelength_min <= out["wavelength"] <= cfg.wavelength_max
    )
    if keep_arrays:
        out["_arrays"] = dict(kx=kx, ky=ky, P=Ps, bg=bg, region=region)
    return out


def crop_spectrum(kx, ky, P, kmax):
    """Central part |kx|, |ky| <= kmax of a (shifted) spectrum, for compact storage.

    Ring backgrounds are unchanged for |k| <= kmax, so ``analyze_spectrum`` gives the
    same peak as on the full spectrum when kmax exceeds the search band with a margin.
    """
    ix = np.flatnonzero(np.abs(kx) <= kmax)
    iy = np.flatnonzero(np.abs(ky) <= kmax)
    return kx[ix], ky[iy], P[np.ix_(iy, ix)].astype(np.float32)


def azimuth_cutoff(P, spacing, max_lag_m: float = 1500.0) -> float:
    """Azimuth cut-off wavelength (m) from the image autocorrelation (Kerbaol et al., 1998).

    The azimuth profile of the ACF is fitted with ``a * exp(-(pi * y / lc)**2)``,
    skipping the zero lag (speckle). Only meaningful when rows are azimuth
    (GRD geometry). Returns NaN if the fit fails.
    """
    dy = spacing[0]
    acf = np.real(np.fft.ifft2(np.fft.ifftshift(P)))
    prof = acf[:, 0] / acf[0, 0]
    n = min(len(prof) // 2, int(max_lag_m / dy))
    lags = np.arange(1, n) * dy
    y = 0.5 * (prof[1:n] + prof[::-1][:n - 1])  # symmetric average of +/- lags

    def g(lag, a, lc):
        return a * np.exp(-(np.pi * lag / lc) ** 2)

    try:
        p, _ = curve_fit(g, lags, y, p0=(max(y[0], 1e-3), 200.0),
                         bounds=([0, 2 * dy], [2, 5 * max_lag_m]), maxfev=5000)
        return float(p[1])
    except Exception:
        return float("nan")
