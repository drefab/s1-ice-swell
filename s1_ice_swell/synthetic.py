"""Synthetic Sentinel-1-like scenes of swell penetrating sea ice (for testing)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def synthetic_scene(shape=(4096, 4096), spacing=(10.0, 10.0), wavelength=250.0,
                    direction_deg=20.0, dir_spread_deg=10.0, k_spread_rel=0.06,
                    modulation=0.35, alpha=1.0e-4, edge_col=600, enl=4.4, seed=0,
                    wavelength_end=None):
    """Return (sigma0, ice_mask, truth).

    * Open water for ``col < edge_col``, sea ice beyond (ice edge = straight line).
    * Swell with peak ``wavelength`` (m) travelling at ``direction_deg`` in image
      coordinates (from +col towards +row), narrow-banded, random phases.
    * Relative intensity modulation ``modulation`` (std) at the ice edge, energy
      decaying as exp(-alpha * d) with d = distance into the ice (m).
    * Floe-scale brightness texture, ~20 m resolution, gamma speckle with ENL ``enl``.
    * If ``wavelength_end`` is given, the swell is a single train whose wavelength
      varies linearly from ``wavelength`` to ``wavelength_end`` along the propagation
      direction (across the scene), with a random group envelope. The true local
      wavelength map is returned as ``truth["wavelength_map"]``.
    """
    rng = np.random.default_rng(seed)
    H, W = shape
    dy, dx = spacing

    # --- narrow-banded wave field built in the Fourier domain
    kx = np.fft.fftfreq(W, d=dx)[None, :]
    ky = np.fft.fftfreq(H, d=dy)[:, None]
    K = np.hypot(kx, ky)
    k0 = 1.0 / wavelength
    th0 = np.radians(direction_deg)
    dang = np.angle(np.exp(1j * (np.arctan2(ky, kx) - th0)))
    amp = np.exp(-0.5 * ((K - k0) / (k_spread_rel * k0)) ** 2) * \
        np.exp(-0.5 * (dang / np.radians(dir_spread_deg)) ** 2)  # one-sided: no ambiguity in truth
    phase = np.exp(2j * np.pi * rng.random((H, W)))
    eta = np.real(np.fft.ifft2(np.sqrt(amp) * phase))
    eta /= eta.std()
    lam_map = None
    if wavelength_end is not None:
        # chirped train: phase = 2 pi * integral of k(s) ds along the propagation axis
        yy, xx = np.mgrid[0:H, 0:W]
        sp = xx * dx * np.cos(th0) + yy * dy * np.sin(th0)
        s0, s1 = sp.min(), sp.max()
        lam_map = wavelength + (wavelength_end - wavelength) * (sp - s0) / (s1 - s0)
        g = (wavelength_end - wavelength) / (s1 - s0)          # d(lambda)/ds
        phi = 2 * np.pi * np.log(lam_map / wavelength) / g if g != 0 else 2 * np.pi * (sp - s0) / wavelength
        group = np.fft.ifft2(np.exp(-0.5 * (K / (0.15 * k0)) ** 2) * phase)  # slow envelope
        group = np.abs(group) / np.abs(group).std()
        eta = group * np.cos(phi)
        eta /= eta.std()

    cols = np.arange(W)[None, :]
    ice = np.broadcast_to(cols >= edge_col, (H, W)).copy()
    d_ice = np.clip((cols - edge_col) * dx, 0, None)
    envelope = np.exp(-0.5 * alpha * d_ice)       # amplitude decays at alpha / 2

    # --- background: water brighter/rougher, ice with floe-scale texture
    tex = ndimage.gaussian_filter(rng.standard_normal((H, W)), 30)
    tex /= tex.std()
    bg_db = np.where(ice, -17.0 + 1.5 * tex, -14.0 + 0.5 * tex)
    I = 10 ** (bg_db / 10.0) * np.clip(1.0 + modulation * envelope * eta, 0.05, None)
    I = ndimage.gaussian_filter(I, 0.9)            # ~20 m resolution
    I *= rng.gamma(enl, 1.0 / enl, size=(H, W))     # multilook speckle

    truth = dict(wavelength=wavelength, direction_deg=direction_deg % 360.0,
                 dir_img_axial=direction_deg % 180.0, alpha=alpha, edge_col=edge_col,
                 wavelength_map=lam_map)
    return I.astype(np.float32), ice, truth


def synthetic_geo(shape, spacing=(10.0, 10.0), lat0=76.0, lon0=15.0, heading=-165.0):
    """Geolocation function for a synthetic scene (GRD-like geometry, sphere).

    Rows run along the satellite heading (azimuth), columns to its right (range,
    right-looking). Returns ``geo(rows, cols) -> (lat, lon, incidence)``.
    """
    from .polar import destination

    H, W = shape
    dy, dx = spacing

    def geo(rows, cols):
        rows = np.atleast_1d(np.asarray(rows, float))
        cols = np.atleast_1d(np.asarray(cols, float))
        la, lo = destination(lat0, lon0, heading, (rows - H / 2.0) * dy)
        la, lo = destination(la, lo, heading + 90.0, (cols - W / 2.0) * dx)
        return la, lo, 30.0 + 15.0 * cols / W
    return geo


def synthetic_ice_ocean(shape=(2048, 3072), spacing=(10.0, 10.0), cutoff_ocean=250.0,
                        ocean_xpol_db=-28.0, ice_xpol_db=-21.0, noise_db=-24.0,
                        ocean_copol_db=-12.0, ice_copol_db=-17.0, floe_scale_px=30.0,
                        enl=4.4, seed=0):
    """Co-pol and noise-corrected cross-pol scenes of an ice edge, plus the true mask.

    * Ice edge: wavy line, ocean on the left (low columns).
    * Ocean co-pol: broadband wind-wave texture (60-200 m), smeared in azimuth
      (rows) with a Gaussian of azimuth cut-off ``cutoff_ocean`` (ACF ~ exp(-(pi y / lc)^2)).
    * Ice co-pol: floe-scale log-normal texture (isotropic) and 250 m swell, no smearing.
    * Cross-pol: ``ice_xpol_db`` / ``ocean_xpol_db`` true levels plus a scalloped
      thermal noise floor around ``noise_db``. Speckle is applied to the noisy power,
      then the known noise is subtracted (negative values are kept), as for a
      noise-corrected Sentinel-1 product.
    Returns (copol, crosspol, ice_mask).
    """
    rng = np.random.default_rng(seed)
    H, W = shape
    dy, dx = spacing
    rows = np.arange(H)[:, None]
    cols = np.arange(W)[None, :]
    edge = 0.45 * W + 0.08 * W * np.sin(2 * np.pi * rows / (0.8 * H)) \
        + 0.03 * W * np.sin(2 * np.pi * rows / (0.23 * H) + 1.0)
    ice = cols >= edge

    kx = np.fft.fftfreq(W, d=dx)[None, :]
    ky = np.fft.fftfreq(H, d=dy)[:, None]
    K = np.hypot(kx, ky)
    # wind sea: broadband ring 60-200 m, then azimuth smearing (power x exp(-(lc ky)^2))
    ring = ((K > 1 / 200.0) & (K < 1 / 60.0)).astype(float)
    smear = np.exp(-0.5 * (cutoff_ocean * ky) ** 2)          # amplitude filter
    sea = np.real(np.fft.ifft2(np.sqrt(ring) * smear * np.exp(2j * np.pi * rng.random((H, W)))))
    sea /= sea.std()
    # swell (250 m, travelling into the ice) and floe texture
    th = np.radians(15.0)
    swell = np.cos(2 * np.pi * (cols * dx * np.cos(th) + rows * dy * np.sin(th)) / 250.0)
    d_ice = np.clip((cols - edge) * dx, 0, None)
    tex = ndimage.gaussian_filter(rng.standard_normal((H, W)), floe_scale_px)
    tex /= tex.std()

    co = np.where(ice, 10 ** ((ice_copol_db + 1.5 * tex) / 10) *
                  np.clip(1 + 0.25 * np.exp(-0.5e-4 * d_ice) * swell, 0.05, None),
                  10 ** ((ocean_copol_db + 0.3 * tex) / 10) * np.clip(1 + 0.5 * sea + 0.2 * swell, 0.05, None))
    co = ndimage.gaussian_filter(co, 0.9) * rng.gamma(enl, 1 / enl, (H, W))

    sub = np.mod(cols, W / 3.0) / (W / 3.0)                    # three sub-swaths
    noise = 10 ** ((noise_db + 3.0 * (2 * sub - 1) ** 2 - 1.0) / 10) * np.ones((H, 1))
    xtrue = np.where(ice, 10 ** ((ice_xpol_db + 1.5 * tex) / 10), 10 ** (ocean_xpol_db / 10))
    meas = ndimage.gaussian_filter(xtrue + noise, 0.9) * rng.gamma(enl, 1 / enl, (H, W))
    xp = meas - noise
    return co.astype(np.float32), xp.astype(np.float32), ice
