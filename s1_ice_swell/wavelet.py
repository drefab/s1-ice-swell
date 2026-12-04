"""Continuous sub-tile tracking of swell with a 2-D Morlet wavelet bank.

The tile spectra (``analysis.analyze_scene``) give the main swell partition.
This module follows that swell continuously over the scene at a much finer
scale: local wavelength, direction and modulation amplitude on a regular grid
(default 160 m), with no discontinuity at tile borders.

Method
------
* One fixed bank of one-sided (analytic) 2-D Morlet wavelets is used for the
  whole scene. Wavenumbers are log-spaced over ``wavelength_range`` (default
  200-400 m), ``scales_per_octave`` per octave. Directions are spaced every
  ``dir_step`` degrees over ``main direction +/- dir_half_range``. The main
  direction is the energy-weighted axial mean of the detected tile partitions;
  ``dir_half_range=None`` covers all directions. Each wavelet is a Gaussian
  in k-space centred on ``k_j`` with isotropic width
  ``sigma_k = k_j / (2 pi n_env)``. In space, that is a plane wave under a
  Gaussian envelope of std ``n_env`` wavelengths (constant-Q).
* The scene is processed in overlapping blocks whose margins exceed the kernel
  footprint. Each block is normalised locally (``I / <I> - 1``, normalised
  convolution, so no-data does not bias it), then transformed once by FFT.
  Every wavelet response is demodulated: only the spectral window around
  ``k_j`` is inverse-transformed, which yields the complex envelope on a grid
  decimated by ``out_step / 2``. This is exact for band-limited responses and
  makes a bank of ~100 filters cheap.
* Noise normalisation: for each tile, the isotropic speckle and ice-texture
  background ``bg(|k|)`` (ring median of the tile spectrum) gives the expected
  noise response of every scale, ``N_j = sum(bg |psi_j|^2) dk^2``. ``log N_j`` is
  interpolated bilinearly between tile centres, so the normalisation varies
  smoothly in space.
* Per cell:
  - ``wavelength`` and ``dir_img``: from the filter with the largest
    noise-subtracted response ``<|W_j|^2> - N_j``, refined by parabolic
    interpolation in log k and theta. Using the excess avoids a bias toward
    long waves, because the noise response of a constant-Q bank grows like k^2.
  - ``snr``: ``<|W_j|^2> / N_j`` of that filter, the local analogue of the tile
    peak/background ratio.
  - ``energy``: swell modulation variance in the bank's band, noise-subtracted,
    ``2 sum_j (<|W_j|^2> - N_j) / C``, where ``C`` is the bank's frame constant.
  - ``amplitude``: ``sqrt(2 * energy)``, the relative intensity-modulation
    amplitude of an equivalent sinusoid.
* A cell is swell if ``snr >= snr_threshold``, its local wavelength lies inside
  ``wavelength_range`` (the best filter is not on the bank border), the response
  is radially peaked (``max_radial_ratio``, rejects ice edges / leads / ridges),
  and it belongs to a connected patch of at least ``min_cluster_cells`` cells.

Effective resolution (std) is about ``sqrt(n_env^2 + smooth^2)`` wavelengths,
which is ~540 m for 300 m swell with the defaults.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy import fft as sfft
from scipy import ndimage, stats
from scipy.interpolate import RegularGridInterpolator

from .analysis import SceneResult, _enu_axes, axial_mean, corner_latlon, image_to_bearing
from .io import SceneReader
from .spectral import SpectralConfig, background_model, welch_spectrum


@dataclass
class WaveletConfig:
    wavelength_range: Tuple[float, float] = (200.0, 400.0)
    scales_per_octave: int = 6
    dir_step: float = 10.0               # degrees
    dir_half_range: Optional[float] = 30.0   # around the main swell direction; None = all
    envelope_wavelengths: float = 1.0    # Morlet envelope std, in wavelengths
    smooth_wavelengths: float = 1.5      # smoothing of |W|^2, in wavelengths (of the scale)
    out_step: int = 16                   # output grid step (px), even; 160 m at 10 m spacing
    block_size: int = 2048               # core block size (px), multiple of out_step
    snr_threshold: float = 4.0           # ~0.1 % false cells on speckled ice (synthetic tests)
    min_cluster_cells: int = 6
    # radial peakedness: excess two scales (~26 % in k) away from the best filter must
    # be below this fraction of the peak excess (swell is narrow-band; brightness steps
    # at ice edges, leads or ridges give broadband radial streaks)
    max_radial_ratio: float = 0.5
    clip_ratio: float = 4.0              # clip I / <I> (bright ridges, icebergs, ships)
    min_valid: float = 0.9               # min valid-data fraction under the kernel
    ice_only: bool = True                # with an ice mask: skip open water (blocks and cells)
    workers: int = -1                    # FFT threads


@dataclass
class SwellMaps:
    """Gridded swell fields; cell (i, j) is centred on pixel ((i+.5)*step, (j+.5)*step)."""
    energy: np.ndarray          # swell modulation variance in the band (noise-subtracted)
    amplitude: np.ndarray       # sqrt(2 * energy): relative modulation amplitude
    snr: np.ndarray
    wavelength: np.ndarray      # m
    dir_img: np.ndarray         # deg, mod 180, image convention
    dir_geo: np.ndarray         # deg from N, mod 180
    mask: np.ndarray            # swell cells
    ice_distance: Optional[np.ndarray]
    step: int
    spacing: tuple
    shape: tuple
    config: WaveletConfig
    main_dir_img: float
    tile_grid: dict = field(default_factory=dict)   # tile size / step (for plotting)
    lat: Optional[np.ndarray] = None    # cell-corner lat/lon (shape + 1), if georeferenced
    lon: Optional[np.ndarray] = None
    upwave: Optional[tuple] = None      # (dirs_img, [dist_a, dist_b]) distances along the waves

    def extent_km(self):
        dy, dx = self.spacing
        gh, gw = self.energy.shape
        return (0, gw * self.step * dx / 1e3, gh * self.step * dy / 1e3, 0)

    def cell_xy_m(self):
        dy, dx = self.spacing
        gh, gw = self.energy.shape
        return np.meshgrid((np.arange(gw) + 0.5) * self.step * dx,
                           (np.arange(gh) + 0.5) * self.step * dy)

    def save(self, path):
        d = {k: getattr(self, k) for k in ("energy", "amplitude", "snr", "wavelength",
                                           "dir_img", "dir_geo", "mask")}
        if self.ice_distance is not None:
            d["ice_distance"] = self.ice_distance
        if self.lat is not None:  # cell centres
            d["lat"] = 0.25 * (self.lat[:-1, :-1] + self.lat[1:, :-1] + self.lat[:-1, 1:] + self.lat[1:, 1:])
            lo = np.exp(1j * np.radians(self.lon))
            d["lon"] = np.degrees(np.angle(lo[:-1, :-1] + lo[1:, :-1] + lo[:-1, 1:] + lo[1:, 1:]))
        np.savez_compressed(path, step=self.step, spacing=np.array(self.spacing),
                            wavelength_range=np.array(self.config.wavelength_range), **d)


# ---------------------------------------------------------------------------
# bank
# ---------------------------------------------------------------------------

class MorletBank:
    def __init__(self, cfg: WaveletConfig, main_dir_deg: float):
        lmin, lmax = cfg.wavelength_range
        n_oct = np.log2(lmax / lmin)
        n_s = max(int(round(n_oct * cfg.scales_per_octave)) + 1, 3)
        self.k = np.exp(np.linspace(np.log(1.0 / lmax), np.log(1.0 / lmin), n_s))
        self.sigma = self.k / (2 * np.pi * cfg.envelope_wavelengths)
        if cfg.dir_half_range is None:
            n_d = int(round(180.0 / cfg.dir_step))
            self.theta = np.radians(main_dir_deg + np.arange(n_d) * 180.0 / n_d)
            self.circular = True
        else:
            n_d = 2 * int(round(cfg.dir_half_range / cfg.dir_step)) + 1
            self.theta = np.radians(main_dir_deg + np.linspace(-cfg.dir_half_range,
                                                               cfg.dir_half_range, n_d))
            self.circular = False
        self.frame_c = self._frame_constant()

    @property
    def shape(self):
        return len(self.k), len(self.theta)

    def psi(self, i, j, KX, KY):
        c, s = np.cos(self.theta[j]), np.sin(self.theta[j])
        kpar = KX * c + KY * s - self.k[i]
        kperp = -KX * s + KY * c
        return np.exp(-0.5 * (kpar ** 2 + kperp ** 2) / self.sigma[i] ** 2)

    def _frame_constant(self):
        """sum_j |psi_j|^2 in the interior of the bank (nearly constant for constant-Q)."""
        ks = self.k[len(self.k) // 2] * np.exp(np.linspace(-0.1, 0.1, 5))
        th = self.theta[len(self.theta) // 2] + np.radians(np.linspace(-3, 3, 5))
        K, T = np.meshgrid(ks, th)
        KX, KY = K * np.cos(T), K * np.sin(T)
        tot = sum(self.psi(i, j, KX, KY) ** 2 for i in range(self.shape[0])
                  for j in range(self.shape[1]))
        return float(np.mean(tot))

    def noise(self, bg) -> np.ndarray:
        """Expected noise response N_i of each scale for an isotropic background bg(|k|)."""
        out = np.empty(len(self.k))
        for i, (k, s) in enumerate(zip(self.k, self.sigma)):
            u = np.linspace(-5 * s, 5 * s, 81)
            KX, KY = np.meshgrid(k + u, u)
            out[i] = (bg(np.hypot(KX, KY)) * np.exp(-(u[None, :] ** 2 + u[:, None] ** 2)
                                                    / s ** 2)).sum() * (u[1] - u[0]) ** 2
        return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def normalize_local(I, spacing, lmax, clip_ratio):
    """``I / <I> - 1`` with a normalised-convolution local mean (no-data safe)."""
    dy, dx = spacing
    valid = np.isfinite(I) & (I > 0)
    s = 0.35 * lmax
    sig = (s / dy, s / dx)
    num = ndimage.gaussian_filter(np.where(valid, I, 0).astype(np.float32), sig, mode="constant")
    den = ndimage.gaussian_filter(valid.astype(np.float32), sig, mode="constant")
    with np.errstate(all="ignore"):
        r = np.where(valid, I / (num / np.maximum(den, 1e-6)), 1.0)
    x = np.clip(r, 0, clip_ratio) - 1.0
    return x.astype(np.float32), valid


def _read_padded(scene, r0, c0, h, w):
    """Read rows r0..r0+h, cols c0..c0+w; NaN outside the image."""
    H, W = scene.shape
    out = np.full((h, w), np.nan, np.float32)
    ra, ca = max(r0, 0), max(c0, 0)
    rb, cb = min(r0 + h, H), min(c0 + w, W)
    if rb > ra and cb > ca:
        out[ra - r0:rb - r0, ca - c0:cb - c0] = scene.read(ra, ca, rb - ra, cb - ca)
    return out


def _parabolic(y0, y1, y2):
    den = y0 - 2 * y1 + y2
    with np.errstate(all="ignore"):
        off = np.where(den < 0, 0.5 * (y0 - y2) / den, 0.0)
    return np.clip(np.nan_to_num(off), -0.5, 0.5)


def _sample_mask(a, gh, gw, s, H, W):
    """Nearest sample of an array covering the scene (any resolution) at the cell centres."""
    ir = np.minimum(((np.arange(gh) + 0.5) * s * a.shape[0] / H).astype(int), a.shape[0] - 1)
    ic = np.minimum(((np.arange(gw) + 0.5) * s * a.shape[1] / W).astype(int), a.shape[1] - 1)
    return a[np.ix_(ir, ic)]


def _tile_noise(scene, result, bank, cfg, progress):
    """log N_i at tile centres + interpolator over the scene (rows, cols in px)."""
    acfg = result.config
    ts = min(acfg.tile_size, *scene.shape)
    nr = max(t["tile_row"] for t in result.tiles) + 1
    nc = max(t["tile_col"] for t in result.tiles) + 1
    logn = np.full((nr, nc, len(bank.k)), np.nan)
    rows = np.full(nr, np.nan)
    cols = np.full(nc, np.nan)
    scfg = SpectralConfig(**{**acfg.spectral.__dict__})
    for n, t in enumerate(result.tiles, 1):
        rows[t["tile_row"]], cols[t["tile_col"]] = t["row"], t["col"]
        if t.get("skipped"):
            continue
        if progress:
            sys.stderr.write("\rwavelet noise model: tile %d/%d" % (n, len(result.tiles)))
        tile = _read_padded(scene, int(t["row"] - ts / 2), int(t["col"] - ts / 2), ts, ts)
        x, _ = normalize_local(tile, scene.spacing, cfg.wavelength_range[1], cfg.clip_ratio)
        kx, ky, P, _ = welch_spectrum(x, scene.spacing, scfg)
        logn[t["tile_row"], t["tile_col"]] = np.log(bank.noise(background_model(kx, ky, P, scfg)))
    if progress:
        sys.stderr.write("\n")
    # fill skipped tiles with the nearest analysed one
    miss = np.isnan(logn[..., 0])
    if miss.all():
        raise ValueError("no valid tile for the noise model")
    if miss.any():
        idx = ndimage.distance_transform_edt(miss, return_distances=False, return_indices=True)
        logn = logn[idx[0], idx[1]]
    if nr == 1:
        logn, rows = np.concatenate([logn, logn]), np.array([rows[0], rows[0] + 1])
    if nc == 1:
        logn, cols = np.concatenate([logn, logn], axis=1), np.array([cols[0], cols[0] + 1])
    f = RegularGridInterpolator((rows, cols), logn, bounds_error=False, fill_value=None)

    def interp(r, c):  # clamp outside the tile-centre hull (constant extrapolation)
        rr = np.clip(r, rows[0], rows[-1])
        cc = np.clip(c, cols[0], cols[-1])
        return f(np.stack([rr.ravel(), cc.ravel()], -1)).reshape(r.shape + (len(bank.k),))
    return interp


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def track_swell(scene: SceneReader, result: SceneResult, cfg: Optional[WaveletConfig] = None,
                ice_mask: Optional[np.ndarray] = None, main_dir_deg: Optional[float] = None,
                progress=True, exclude_mask: Optional[np.ndarray] = None) -> SwellMaps:
    """Continuous wavelet tracking of the main swell over the whole scene.

    With an ``ice_mask`` (True = ice, any resolution) and ``cfg.ice_only``, processing
    blocks without ice are skipped and open-water cells are left empty (NaN).
    ``exclude_mask`` (e.g. land) cells are always left empty.
    """
    cfg = cfg or WaveletConfig()
    if cfg.out_step % 2 or cfg.block_size % cfg.out_step:
        raise ValueError("out_step must be even and block_size a multiple of out_step")
    H, W = scene.shape
    dy, dx = scene.spacing
    s, d = cfg.out_step, cfg.out_step // 2
    gh, gw = H // s, W // s
    lmin, lmax = cfg.wavelength_range

    if main_dir_deg is None:
        det = [t for t in result.detected() if lmin <= t["wavelength"] <= lmax]
        if not det:
            raise ValueError("no tile partition in %g-%g m to follow" % (lmin, lmax))
        main_dir_deg = axial_mean([t["dir_img"] for t in det], [t["wave_energy"] for t in det])
    bank = MorletBank(cfg, main_dir_deg)
    n_s, n_d = bank.shape
    noise_at = _tile_noise(scene, result, bank, cfg, progress)

    # margin: wavelet + smoothing footprint (3 std) at the longest scale + normalisation
    reach = 3 * (np.hypot(cfg.envelope_wavelengths, cfg.smooth_wavelengths) * lmax * 1.1
                 + 0.35 * lmax)
    m = int(np.ceil(reach / min(dx, dy) / s)) * s

    out = {k: np.full((gh, gw), np.nan, np.float32) for k in ("energy", "snr", "wavelength",
                                                               "dir_img")}
    # cells to compute: ice (if ice_only) and not excluded
    keep = np.ones((gh, gw), bool)
    if ice_mask is not None and cfg.ice_only:
        keep &= _sample_mask(ice_mask, gh, gw, s, H, W)
    if exclude_mask is not None:
        keep &= ~_sample_mask(exclude_mask, gh, gw, s, H, W)
    n_skipped = 0
    edge = np.zeros((gh, gw), bool)   # rejected: on the bank border or not radially peaked
    blocks = [(br, bc) for br in range(0, gh * s, cfg.block_size)
              for bc in range(0, gw * s, cfg.block_size)]
    for nb, (br, bc) in enumerate(blocks, 1):
        if progress:
            sys.stderr.write("\rwavelet block %d/%d" % (nb, len(blocks)))
            sys.stderr.flush()
        hb, wb = min(cfg.block_size, gh * s - br), min(cfg.block_size, gw * s - bc)
        if not keep[br // s:br // s + hb // s, bc // s:bc // s + wb // s].any():
            n_skipped += 1          # open water / land only: nothing to compute
            continue
        N, M = hb + 2 * m, wb + 2 * m
        img = _read_padded(scene, br - m, bc - m, N, M)
        x, valid = normalize_local(img, (dy, dx), lmax, cfg.clip_ratio)
        if valid.mean() == 0:
            continue
        X = sfft.fft2(x, workers=cfg.workers)
        Nc, Mc = N // d, M // d
        dkx, dky = 1.0 / (M * dx), 1.0 / (N * dy)
        oy = np.arange(Nc) - Nc // 2
        ox = np.arange(Mc) - Mc // 2
        # cells of the core: coarse indices (m/d) + 2i + 1
        ci = m // d + 1 + 2 * np.arange(hb // s)
        cj = m // d + 1 + 2 * np.arange(wb // s)
        gi = np.ix_(ci, cj)
        sm_c = [(cfg.smooth_wavelengths / k / (d * dy), cfg.smooth_wavelengths / k / (d * dx))
                for k in bank.k]

        rows_px = br + (np.arange(hb // s) + 0.5) * s
        cols_px = bc + (np.arange(wb // s) + 0.5) * s
        RR, CC = np.meshgrid(rows_px, cols_px, indexing="ij")
        noise = np.exp(noise_at(RR, CC))                         # (h, w, n_s)

        P = np.empty((n_s, n_d) + RR.shape, np.float32)          # <|W|^2>
        for i in range(n_s):
            for j in range(n_d):
                kcx = bank.k[i] * np.cos(bank.theta[j])
                kcy = bank.k[i] * np.sin(bank.theta[j])
                iy = int(round(kcy / dky)) + oy
                ix = int(round(kcx / dkx)) + ox
                KX, KY = np.meshgrid(ix * dkx, iy * dky)
                win = X[np.ix_(iy % N, ix % M)] * bank.psi(i, j, KX, KY)
                env = sfft.ifft2(sfft.ifftshift(win), workers=cfg.workers)
                e = (env.real ** 2 + env.imag ** 2) * (Nc * Mc / (N * M)) ** 2
                P[i, j] = ndimage.gaussian_filter(e, sm_c[i], mode="nearest")[gi]

        nz = np.moveaxis(noise, -1, 0)[:, None]                   # (n_s, 1, h, w)
        # Locate the peak on the noise-subtracted response: with a constant-Q bank the
        # noise response grows like k^2, so maximising P / N would bias towards long waves.
        exc = (P - nz).reshape(n_s * n_d, *RR.shape)
        best = np.argmax(exc, axis=0)
        bi, bj = np.unravel_index(best, (n_s, n_d))
        rr, cc = np.indices(best.shape)
        snr_best = (P[bi, bj, rr, cc] / nz[bi, 0, rr, cc]).astype(np.float32)
        ls = np.log(np.maximum(P - nz, 1e-12 * nz))
        lo_i, hi_i = np.clip(bi - 1, 0, n_s - 1), np.clip(bi + 1, 0, n_s - 1)
        fi = bi + np.where((bi > 0) & (bi < n_s - 1),
                           _parabolic(ls[lo_i, bj, rr, cc], ls[bi, bj, rr, cc],
                                      ls[hi_i, bj, rr, cc]), 0.0)
        if bank.circular:
            lo_j, hi_j, inner_j = (bj - 1) % n_d, (bj + 1) % n_d, np.ones_like(bj, bool)
        else:
            lo_j, hi_j = np.clip(bj - 1, 0, n_d - 1), np.clip(bj + 1, 0, n_d - 1)
            inner_j = (bj > 0) & (bj < n_d - 1)
        fj = bj + np.where(inner_j, _parabolic(ls[bi, lo_j, rr, cc], ls[bi, bj, rr, cc],
                                               ls[bi, hi_j, rr, cc]), 0.0)
        ex3 = (P - nz)
        peak_ex = ex3[bi, bj, rr, cc]
        side = np.zeros(best.shape, np.float32)
        for off in (-2, 2):
            ii = bi + off
            okk = (ii >= 0) & (ii < n_s)
            v = ex3[np.clip(ii, 0, n_s - 1), bj, rr, cc]
            side = np.maximum(side, np.where(okk, v, 0.0))
        with np.errstate(all="ignore"):
            peaked = side <= cfg.max_radial_ratio * peak_ex
        dlk = np.log(bank.k[1] / bank.k[0])
        dth = bank.theta[1] - bank.theta[0]
        k_loc = bank.k[0] * np.exp(fi * dlk)
        th_loc = bank.theta[0] + fj * dth

        excess = (P - nz).sum(axis=(0, 1))
        energy = 2.0 * excess / bank.frame_c

        reach_c = np.hypot(cfg.envelope_wavelengths, cfg.smooth_wavelengths) * lmax
        vb = valid[:Nc * d, :Mc * d].reshape(Nc, d, Mc, d).mean(axis=(1, 3))
        vfrac = ndimage.gaussian_filter(vb, (reach_c / (d * dy), reach_c / (d * dx)),
                                        mode="constant")[gi]
        bad = vfrac < cfg.min_valid

        osl = (slice(br // s, br // s + hb // s), slice(bc // s, bc // s + wb // s))
        for key, v in (("energy", energy), ("snr", snr_best),
                       ("wavelength", 1.0 / k_loc), ("dir_img", np.degrees(th_loc) % 180.0)):
            out[key][osl] = np.where(bad, np.nan, v)
        edge[osl] = ((bi == 0) | (bi == n_s - 1)) | ~inner_j | ~peaked
    if progress:
        sys.stderr.write("\n")
    for k in out:
        out[k][~keep] = np.nan

    # geographic direction (image axes interpolated from a coarse grid of tile centres)
    dir_geo = np.full((gh, gw), np.nan, np.float32)
    ax = _enu_axes(scene, H / 2.0, W / 2.0)
    if ax is not None:
        rr = np.linspace(0, H - 1, 6)
        cc = np.linspace(0, W - 1, 6)
        ax0 = np.concatenate(ax)
        A = np.array([[np.concatenate(a) if a is not None else ax0
                       for a in (_enu_axes(scene, r, c) for c in cc)] for r in rr])
        f = RegularGridInterpolator((rr, cc), A)
        R, C = np.meshgrid((np.arange(gh) + 0.5) * s, (np.arange(gw) + 0.5) * s, indexing="ij")
        a = f(np.stack([R.ravel(), C.ravel()], -1)).reshape(gh, gw, 4)
        th = np.radians(out["dir_img"])
        e = np.cos(th) * a[..., 0] + np.sin(th) * a[..., 2]
        nn = np.cos(th) * a[..., 1] + np.sin(th) * a[..., 3]
        dir_geo = (np.degrees(np.arctan2(e, nn)) % 180.0).astype(np.float32)

    with np.errstate(invalid="ignore"):
        mask = (out["snr"] >= cfg.snr_threshold) & np.isfinite(out["energy"]) & ~edge & \
               (out["wavelength"] >= lmin) & (out["wavelength"] <= lmax)
    if cfg.min_cluster_cells > 1:
        lab, n = ndimage.label(mask)
        if n:
            sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
            mask &= np.isin(lab, 1 + np.flatnonzero(sizes >= cfg.min_cluster_cells))

    ice_distance = None
    if ice_mask is not None:
        mr, mc = ice_mask.shape[0] / H, ice_mask.shape[1] / W
        dist = ndimage.distance_transform_edt(ice_mask, sampling=(dy / mr, dx / mc))
        ice_distance = _sample_mask(dist, gh, gw, s, H, W).astype(np.float32)
        from .analysis import upwave_distance

        dirs = (float(main_dir_deg), float((main_dir_deg + 180.0) % 360.0))
        upwave = (dirs, [_sample_mask(upwave_distance(ice_mask, (H, W), (dy, dx), d),
                                      gh, gw, s, H, W).astype(np.float32) for d in dirs])
    else:
        upwave = None

    with np.errstate(invalid="ignore"):
        amplitude = np.sqrt(2.0 * np.clip(out["energy"], 0, None)).astype(np.float32)
    ts = result.config.tile_size
    lat_c, lon_c = corner_latlon(scene, (gh, gw), s)
    return SwellMaps(energy=out["energy"], amplitude=amplitude, snr=out["snr"],
                     wavelength=out["wavelength"], dir_img=out["dir_img"], dir_geo=dir_geo,
                     mask=mask, ice_distance=ice_distance, step=s, spacing=(dy, dx),
                     shape=(H, W), config=cfg, main_dir_img=float(main_dir_deg),
                     tile_grid={"tile_size": ts, "step": result.config.step or ts,
                                "blocks": len(blocks), "blocks_skipped": n_skipped},
                     lat=lat_c, lon=lon_c, upwave=upwave)


def bandpass(scene: SceneReader, r0, c0, h, w, cfg: WaveletConfig, main_dir_deg: float):
    """Full-resolution swell image (sum of the bank responses, real part) of a window.

    Useful to display the crests that are tracked. Returns (sigma0, swell).
    """
    dy, dx = scene.spacing
    bank = MorletBank(cfg, main_dir_deg)
    m = int(3 * (cfg.envelope_wavelengths + 0.35) * cfg.wavelength_range[1] / min(dx, dy))
    img = _read_padded(scene, r0 - m, c0 - m, h + 2 * m, w + 2 * m)
    x, _ = normalize_local(img, (dy, dx), cfg.wavelength_range[1], cfg.clip_ratio)
    KX, KY = np.meshgrid(sfft.fftfreq(x.shape[1], d=dx), sfft.fftfreq(x.shape[0], d=dy))
    F = sum(bank.psi(i, j, KX, KY) ** 2 for i in range(bank.shape[0])
            for j in range(bank.shape[1])) / bank.frame_c
    sw = 2 * sfft.ifft2(sfft.fft2(x) * np.minimum(F, 1.0)).real
    return img[m:m + h, m:m + w], sw[m:m + h, m:m + w].astype(np.float32)


# ---------------------------------------------------------------------------
# products
# ---------------------------------------------------------------------------

def summarize_maps(maps: SwellMaps) -> dict:
    m = maps.mask
    out = {"wavelength_range_m": list(maps.config.wavelength_range),
           "main_dir_img": maps.main_dir_img,
           "n_cells": int(np.isfinite(maps.snr).sum()), "n_swell_cells": int(m.sum()),
           "swell_area_km2": float(m.sum() * maps.step ** 2 * maps.spacing[0] * maps.spacing[1] / 1e6),
           "resolution_wavelengths": float(np.hypot(maps.config.envelope_wavelengths,
                                                    maps.config.smooth_wavelengths))}
    for k in ("wavelength", "amplitude", "energy", "snr"):
        v = getattr(maps, k)[m]
        if v.size:
            out[k] = {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                      "p90": float(np.percentile(v, 90))}
    if m.any():
        out["mean_dir_img_axial"] = axial_mean(maps.dir_img[m])
        g = maps.dir_geo[m]
        if np.isfinite(g).any():
            out["mean_dir_geo_axial"] = axial_mean(g[np.isfinite(g)])
    return out


def fit_profile_attenuation(maps: SwellMaps, use_ice_distance=None, bin_m=500.0,
                            min_count=5, geo_axes=None, edge_buffer_m=1000.0,
                            distance="upwave") -> dict:
    """Attenuation from the wavelet energy map at sub-tile resolution.

    Swell cells are binned by distance from the ice edge (with an ice mask) or along
    the mean wave axis. A Theil-Sen fit of the per-bin median ln(energy) gives the
    energy attenuation rate alpha (1/m). Along the wave axis, the decay sign also
    resolves the 180 deg ambiguity. With an ice mask, cells closer than ``edge_buffer_m`` to
    the ice edge are dropped: their wavelet footprint (~1.8 wavelengths) mixes open water
    and ice, which dilutes the swell modulation.
    """
    sel = maps.mask & (maps.energy > 0)
    if use_ice_distance is None:
        use_ice_distance = maps.ice_distance is not None
    if use_ice_distance:
        sel &= maps.ice_distance > max(edge_buffer_m, 0.0)
    if sel.sum() < 2 * min_count:
        return {"ok": False, "reason": "too few swell cells", "n_cells": int(sel.sum())}
    lnE = np.log(maps.energy[sel])
    theta = axial_mean(maps.dir_img[sel], maps.energy[sel])
    out = {"ok": True, "n_cells": int(sel.sum()), "bin_m": bin_m, "mean_dir_img": theta}
    if use_ice_distance and distance == "upwave" and maps.upwave is not None:
        from .analysis import choose_upwave_sense

        dirs, pair = maps.upwave
        E_all = maps.energy[sel]
        k, rhos = choose_upwave_sense(E_all, [p[sel] for p in pair], dirs)
        x = pair[k][sel].astype(float)
        ok = np.isfinite(x) & (x > max(edge_buffer_m, 0.0))
        x, lnE = x[ok], lnE[ok]
        if x.size < 2 * min_count:
            return {"ok": False, "reason": "too few cells with an upwave edge", "n_cells": int(x.size)}
        out.update(n_cells=int(x.size), propagation_dir_img=float(dirs[k]), upwave_spearman=rhos,
                   coordinate="distance into the ice along the waves (m)")
        if geo_axes is not None:
            out["propagation_bearing"] = image_to_bearing(geo_axes, dirs[k])
    elif use_ice_distance:
        x = maps.ice_distance[sel].astype(float)
        out["coordinate"] = "distance from ice edge (m)"
    else:
        X, Y = maps.cell_xy_m()
        x = X[sel] * np.cos(np.radians(theta)) + Y[sel] * np.sin(np.radians(theta))
        out["coordinate"] = "distance along mean wave axis (m)"

    edges = np.arange(x.min(), x.max() + bin_m, bin_m)
    idx = np.digitize(x, edges) - 1
    xb, yb, nb = [], [], []
    for i in range(len(edges) - 1):
        v = lnE[idx == i]
        if v.size >= min_count:
            xb.append(0.5 * (edges[i] + edges[i + 1]))
            yb.append(np.median(v))
            nb.append(v.size)
    if len(xb) < 4:
        out.update(ok=False, reason="fewer than 4 populated distance bins")
        return out
    xb, yb, nb = np.array(xb), np.array(yb), np.array(nb)
    slope, icpt, lo, hi = stats.theilslopes(yb, xb, 0.95)
    if not use_ice_distance:
        if slope > 0:
            xb, slope, icpt, lo, hi = -xb, -slope, icpt, -hi, -lo
            theta = (theta + 180.0) % 360.0
        order = np.argsort(xb)
        xb, yb, nb = xb[order], yb[order], nb[order]
        shift = xb.min()
        xb, icpt = xb - shift, icpt + slope * shift
        out["propagation_dir_img"] = theta
        if geo_axes is not None:
            out["propagation_bearing"] = image_to_bearing(geo_axes, theta)
    rho, p = stats.spearmanr(xb, yb)
    out.update(alpha=-slope, alpha_lo=-hi, alpha_hi=-lo, alpha_amplitude=-slope / 2.0,
               alpha_per_km=-slope * 1e3,
               e_folding_km=(1.0 / -slope / 1e3) if slope < 0 else np.inf,
               intercept=icpt, spearman_rho=rho, spearman_p=p,
               x=xb.tolist(), lnE=yb.tolist(), bin_counts=nb.astype(int).tolist())
    return out
