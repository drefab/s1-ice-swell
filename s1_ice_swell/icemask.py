"""Sea-ice / open-water mask from cross-pol backscatter and the azimuth cut-off.

Rationale
---------
* **Cross-pol backscatter** (VH or HV, thermal-noise corrected): volume and
  multiple scattering make sea ice brighter in cross-pol than open water, which
  is close to the noise floor except at high wind.
* **Azimuth cut-off**: over the ocean, the orbital motion of wind waves smears
  the image in azimuth (velocity bunching). The azimuth autocorrelation (ACF)
  is therefore wide, giving a cut-off of typically 150-400 m. Sea ice damps
  short waves, so the cut-off is low.

The azimuth ACF width over ice also reflects floe/ridge texture, which can be as
wide as ocean smearing. Smearing broadens only the azimuth direction, while
texture broadens both directions. So, besides the classical azimuth cut-off
``lambda_az`` (Gaussian fit of the azimuth ACF, Kerbaol et al., 1998), the range
ACF width ``lambda_rg`` is fitted the same way, and the texture-corrected cut-off

    lambda_c = sqrt(max(lambda_az^2 - lambda_rg^2, 0))

is used as the classification feature (``cutoff_feature='corrected'``, default;
``'azimuth'`` uses the raw azimuth cut-off).

Processing
----------
1. Sliding windows (``window`` px, every ``step`` px). On the co-pol band, the
   image is normalised by a local mean, and azimuth and range ACF profiles are
   computed with zero-padded 1-D FFTs. A Gaussian ``a exp(-(pi y / lambda)^2)``
   is fitted to each profile, for lags >= ``min_lag_m`` (beyond speckle and
   resolution) while the ACF stays above ``min_rho``. The fit is a weighted
   linear fit of ln(ACF) against lag^2, vectorised over all windows.
2. Cross-pol: mean of the noise-corrected sigma0 per window (negative values are
   kept, so dark-water averages are unbiased), in dB.
3. Two-class Gaussian mixture (EM) in (cross-pol dB, log10 cut-off). The ice
   class is the one with higher cross-pol and lower cut-off. If the classes are
   not separated (single-surface scene) or inconsistent, fixed thresholds are
   used instead. Windows without a cut-off use the cross-pol marginal.
4. Clean-up: 3x3 median of P(ice), threshold 0.5, opening/closing, removal of
   ice or water patches smaller than ``min_object_km2``.

The mask is on a regular grid of ``step``-pixel cells covering the scene. It can
be passed directly as ``ice_mask`` to ``analyze_scene`` / ``track_swell``, which
rescale masks to the image.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz  # np.trapz removed in numpy 2.5
from scipy import fft as sfft
from scipy import ndimage

from .analysis import corner_latlon


@dataclass
class IceMaskConfig:
    window: int = 256                 # px (2.56 km at 10 m)
    step: int = 64                    # px (640 m) -> mask resolution
    min_lag_m: float = 30.0           # skip speckle / resolution correlation
    max_lag_m: float = 800.0
    min_rho: float = 0.02             # fit lags while normalised ACF > min_rho ...
    lobe_frac: float = 0.25           # ... and > lobe_frac x ACF at the first fitted lag (main lobe)
    int_max_m: float = 300.0          # integration limit of the ACF equivalent widths
    land_mask: bool = True            # exclude land (Natural Earth via cartopy, if available)
    # coastal band treated as land: the 2.56 km windows touching the coast mix land / glacier
    # fronts (bright in cross-pol) and the Natural Earth coastline is off by a few 100 m, which
    # gives thin false-ice strips along every coast
    land_buffer_km: float = 0.0   # 2 km tested: it changed the classes and created false ice
    compute_cutoff: bool = True       # False: no azimuth cut-off (~20x faster)
    use_copol: bool = True            # classify in (cross-pol, cross/co-pol ratio) vs incidence
    n_classes: int = 3                # ice, calm water, wind-roughened water
    flat_ice_class: bool = True       # ice class means independent of incidence
    # passive-microwave SIC prior (tuned on S1A 2023-05-20 / AMSR2 ASI 6.25 km, 2 scenes)
    sic_radius_km: float = 6.25       # prior from the max SIC within this radius
    sic_prior_range: tuple = (0.001, 0.98)   # prior P(ice) = clip(SIC / 100, *range)
    max_likelihood_ratio: Optional[float] = 100.0   # cap the (overconfident) SAR evidence
    sic_force_ice: Optional[float] = 100.0  # cells whose SIC pixel is >= this are always ice
    sic_ice_threshold: float = 15.0   # SIC (%) for ice when the SAR classes are not separable
    # passive-microwave land spillover: near coasts the coarse footprint mixes land and sea and
    # the SIC is spurious (e.g. 30-70 % in ice-free Svalbard fjords); no SIC within this
    # distance of land (prior, forced ice and SIC-decides are all skipped; the SAR decides)
    sic_coast_buffer_km: float = 6.0    # no SIC at all within it (prior, SIC-decides, forced ice)
    sic_coast_fill: bool = False        # True: use the nearest offshore SIC in the band instead
    # the passive-microwave product has its own coastline (land = no data), different from the
    # Natural Earth one: its pixels within this distance of its own land are dropped as well
    # (at least the first ring of pixels)
    sic_native_coast_km: float = 6.0
    # the ice class must have a cross-pol mean above this (dB), else there is no SAR ice class:
    # low-wind water has a high cross/co-pol ratio, its cross-pol being at the noise floor, and
    # can form the highest-ratio class (-29 / -33.5 dB in two ice-free scenes; ice classes of
    # 45 ice scenes: -26.9 to -17.6 dB)
    ice_class_min_crosspol_db: Optional[float] = -28.0
    # optional relative rule: ice class brighter than every water class by this margin; None =
    # off (wind-roughened water can be within 0.5 dB of ice in cross-pol, the ratio separates)
    ice_min_crosspol_margin_db: Optional[float] = None
    # optional per-cell gate: ice cells must exceed the brightest water class (at their
    # incidence) by this many dB in cross-pol; None = off
    ice_cell_gate_db: Optional[float] = None
    # the ice class must also have an ice-like cross/co-pol ratio (>= -12.4 dB in all 40 ice
    # scenes seen so far, ~ -11 dB typical); a lower-ratio class is wind-roughened water
    ice_class_min_ratio_db: Optional[float] = -13.5
    # other classes are ice too if their ratio is above this and their cross-pol above
    # ice_class_min_crosspol_db: several ice types can form separate classes (e.g. S1A
    # 2024-02-27 08:39:09: classes at ratio -8.8 and -10.1 dB, both ice); None = one ice class
    extra_ice_min_ratio_db: Optional[float] = -12.0
    # ... and a cross-pol mean above this: a dark class can reach an ice-like ratio because
    # its cross-pol nears the noise floor (S1A 2024-02-27: open water at -25.9 dB, ratio -11.4)
    extra_ice_min_crosspol_db: Optional[float] = -24.5
    # fallback classifiers (no SAR ice class from cross-pol + ratio): ice also needs a
    # cross/co-pol ratio above this (wind-roughened water can be bright in cross-pol but has a
    # low ratio, ~ -20 dB)
    threshold_min_ratio_db: Optional[float] = -15.0
    # fallback when cross-pol + ratio give no SAR ice class: 'vh-valley' = threshold the
    # cross-pol at the valley of the scene histogram (Otsu, within fallback_vh_range) with the
    # ratio condition; the passive-microwave SIC only gates out water far from any ice (no ice
    # if max SIC within fallback_sic_gate_km < sic_ice_threshold). 'legacy' = cross-pol-only
    # mixture + SIC prior, or fixed thresholds + SIC decides (lost ice the SIC misses: S1A
    # 2023-02-06 20:13:19, SE Greenland, ice edge at cross-pol -22 -> -26 dB)
    fallback: str = "vh-valley"
    fallback_vh_range: tuple = (-28.0, -20.0)
    fallback_sic_gate_km: float = 25.0
    # consistency check of the cross-pol threshold: if less than this fraction of its ice
    # cells lies in passive-microwave ice (pixel SIC >= sic_ice_threshold), the SAR does not
    # separate ice from water (e.g. S1A 2023-02-02 19:08:06: strong-wind water as bright as
    # the ice, 30 % agreement; 77 % for S1A 2023-02-06 20:13:19) and the SIC decides
    fallback_min_sic_agreement: float = 0.5
    # when the SIC decides after that check: bilinear SIC smoothed over this scale (km), ice
    # above this concentration (%), then a median filter of this size (cells) on the result
    sic_decide_native_median: int = 3      # median filter (pixels) of the raw SIC grid first
    sic_decide_smooth_km: float = 0.0
    sic_decide_threshold: float = 30.0
    sic_decide_median_cells: int = 0
    norm_sigma_m: float = 600.0       # local-mean normalisation scale
    cutoff_feature: str = "corrected"  # 'corrected' (sqrt(az^2 - rg^2)) or 'azimuth'
    method: str = "gmm"               # 'gmm' or 'threshold'
    crosspol_threshold_db: float = -30.0   # fallback thresholds (single-surface scenes)
    cutoff_threshold_m: float = 150.0
    cutoff_ratio_min: float = 1.3     # cut-off used only if water/ice median ratio exceeds this
    min_separation: float = 2.0       # GMM: min Mahalanobis distance between classes
    min_object_km2: float = 2.0
    min_valid: float = 0.5
    chunk_rows: int = 16              # grid rows processed per read


@dataclass
class IceMask:
    mask: np.ndarray                  # True = sea ice
    p_ice: np.ndarray                 # probability of ice (GMM) or 0/1 (thresholds)
    crosspol_db: np.ndarray
    cutoff_az: np.ndarray             # raw azimuth cut-off (m)
    width_rg: np.ndarray              # range ACF width (m)
    cutoff: np.ndarray                # feature actually used (m)
    valid: np.ndarray
    step: int
    spacing: tuple
    shape: tuple
    config: IceMaskConfig
    method_used: str = ""
    gmm: dict = field(default_factory=dict)
    lat: Optional[np.ndarray] = None  # cell corners
    lon: Optional[np.ndarray] = None
    land: Optional[np.ndarray] = None
    features: dict = field(default_factory=dict)   # raw window features
    incidence: Optional[np.ndarray] = None
    sic: Optional[np.ndarray] = None   # passive-microwave SIC (%) at cells (max within radius)

    def ice_fraction(self):
        return float(self.mask[self.valid].mean()) if self.valid.any() else float("nan")

    def save(self, path):
        d = dict(mask=self.mask, p_ice=self.p_ice, crosspol_db=self.crosspol_db,
                 cutoff_az=self.cutoff_az, width_rg=self.width_rg, cutoff=self.cutoff,
                 valid=self.valid, land=self.land, step=self.step, spacing=np.array(self.spacing),
                 shape=np.array(self.shape), method=self.method_used)
        if self.lat is not None:
            d.update(lat=self.lat, lon=self.lon)
        np.savez_compressed(path, **d)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

def _read_padded(scene, r0, h, allow_negative=False):
    H, W = scene.shape
    out = np.full((h, W), np.nan, np.float32)
    ra, rb = max(r0, 0), min(r0 + h, H)
    if rb > ra:
        try:
            out[ra - r0:rb - r0] = scene.read(ra, 0, rb - ra, W, allow_negative=allow_negative)
        except TypeError:  # reader without the option
            out[ra - r0:rb - r0] = scene.read(ra, 0, rb - ra, W)
    return out


def _normalise(I, spacing, sigma_m):
    valid = np.isfinite(I) & (I > 0)
    sig = (sigma_m / spacing[0], sigma_m / spacing[1])
    num = ndimage.gaussian_filter(np.where(valid, I, 0).astype(np.float32), sig, mode="constant")
    den = ndimage.gaussian_filter(valid.astype(np.float32), sig, mode="constant")
    with np.errstate(all="ignore"):
        x = np.where(valid, I / (num / np.maximum(den, 1e-6)) - 1.0, 0.0)
    return np.clip(x, -1, 4).astype(np.float32), valid


def fit_gaussian_width(rho, lags, min_lag, min_rho, lobe_frac=0.25):
    """Vectorised fit of rho(y) = a exp(-(pi y / lam)^2); rho: (n_lag, M). Returns lam (M,).

    Only the main lobe is fitted: contiguous lags from ``min_lag`` while
    rho > max(min_rho, lobe_frac * rho(min_lag)). Slow tails (large-scale texture,
    normalisation residuals) would otherwise dominate and inflate the width."""
    k0 = int(np.ceil(min_lag / lags[1]))
    r = rho[k0:]
    u = (lags[k0:] ** 2)[:, None]
    thr = np.maximum(min_rho, lobe_frac * r[0])
    ok = np.cumprod(r > thr, axis=0).astype(bool)            # contiguous from the first lag
    w = np.where(ok, np.clip(r, 0, None) ** 2, 0.0)
    v = np.log(np.where(ok, r, 1.0))
    S0, S1, S2 = w.sum(0), (w * u).sum(0), (w * u * u).sum(0)
    T0, T1 = (w * v).sum(0), (w * u * v).sum(0)
    with np.errstate(all="ignore"):
        b = (S0 * T1 - S1 * T0) / (S0 * S2 - S1 ** 2)
        lam = np.pi / np.sqrt(-b)
    lam[(ok.sum(0) < 3) | ~(b < 0)] = np.nan
    return lam


def equivalent_width(rho, lags, min_lag, max_lag):
    """Equivalent Gaussian width (m) of ACF profiles rho (n_lag, M), robust to non-Gaussian shapes.

    The profile is normalised at ``min_lag`` (beyond speckle and resolution) and assumed
    flat below it. Its integral up to ``max_lag`` is converted to the width lam of a
    Gaussian exp(-(pi y / lam)^2), whose integral is lam / (2 sqrt(pi)).
    """
    k0 = int(np.ceil(min_lag / lags[1]))
    k1 = int(max_lag / lags[1]) + 1
    with np.errstate(all="ignore"):
        r = rho[k0:k1] / rho[k0]
        integral = min_lag + np.clip(_trapz(r, lags[k0:k1], axis=0), 0, None)
    return 2 * np.sqrt(np.pi) * integral


def _window_mean_db(q, starts, n, off, W, Wp):
    """Mean (dB) of a strip over windows [start, start + n) of the padded columns; NaN-aware."""
    qv = np.isfinite(q)
    qs = np.zeros((q.shape[0], Wp))
    qn = np.zeros((q.shape[0], Wp))
    qs[:, off:off + W] = np.where(qv, q, 0)
    qn[:, off:off + W] = qv
    csq = np.concatenate([[0.0], np.cumsum(qs.sum(0))])
    csn = np.concatenate([[0.0], np.cumsum(qn.sum(0))])
    with np.errstate(all="ignore"):
        m = (csq[starts + n] - csq[starts]) / (csn[starts + n] - csn[starts])
    return 10 * np.log10(np.clip(m, 1e-4, None))           # floor -40 dB


def _acf_profiles(xs, vs, starts, idx, n, nlag):
    """Normalised azimuth and range ACF profiles (n_lag, n_windows) of a strip of windows.

    ``xs``: normalised strip (zeros on no-data), ``vs``: validity; window j covers
    columns idx[j]. Zero-padded FFTs; each lag is divided by its number of valid pairs.
    """
    # azimuth: column-wise FFT, then sums over each window's columns (cumulative sums)
    F = sfft.rfft(xs, n=2 * n, axis=0)
    Fv = sfft.rfft(vs, n=2 * n, axis=0)
    cs = np.concatenate([np.zeros((F.shape[0], 1)), np.cumsum(np.abs(F) ** 2, 1)], 1)
    cv = np.concatenate([np.zeros((F.shape[0], 1)), np.cumsum(np.abs(Fv) ** 2, 1)], 1)
    Pw, Pv = cs[:, starts + n] - cs[:, starts], cv[:, starts + n] - cv[:, starts]
    acf = sfft.irfft(Pw, n=2 * n, axis=0)[:nlag]
    pairs = sfft.irfft(Pv, n=2 * n, axis=0)[:nlag]
    # range: row-wise FFT within each window (batched)
    xw = xs[:, idx].transpose(1, 0, 2)                     # (gw, n_rows, n_cols)
    vw = vs[:, idx].transpose(1, 0, 2)
    A = (np.abs(sfft.rfft(xw, n=2 * n, axis=2)) ** 2).sum(1)
    Av = (np.abs(sfft.rfft(vw, n=2 * n, axis=2)) ** 2).sum(1)
    acr = sfft.irfft(A, n=2 * n, axis=1)[:, :nlag].T
    prr = sfft.irfft(Av, n=2 * n, axis=1)[:, :nlag].T
    with np.errstate(all="ignore"):
        c = acf / np.maximum(pairs, 1.0)
        cr = acr / np.maximum(prr, 1.0)
        return c / c[0], cr / cr[0]


def window_features(copol, crosspol, cfg: IceMaskConfig, progress=True):
    """Per-window azimuth/range ACF widths (co-pol) and mean cross-pol sigma0."""
    H, W = copol.shape
    dy, dx = copol.spacing
    n, s = cfg.window, cfg.step
    gh, gw = int(np.ceil(H / s)), int(np.ceil(W / s))
    nlag = int(cfg.max_lag_m / min(dx, dy)) + 1
    lag_az, lag_rg = np.arange(nlag) * dy, np.arange(nlag) * dx
    off = n // 2 - s // 2                       # window j covers cols j*s - off ... + n
    Wp = (gw - 1) * s + n
    out = {k: np.full((gh, gw), np.nan, np.float32)
           for k in ("az", "rg", "az_fit", "rg_fit", "xpol", "copol", "valid")}
    marg = int(3 * cfg.norm_sigma_m / dy) + off
    for g0 in range(0, gh, cfg.chunk_rows):
        g1 = min(g0 + cfg.chunk_rows, gh)
        if progress:
            sys.stderr.write("ice mask features: rows %d/%d\n" % (g1, gh))
            sys.stderr.flush()
        top = g0 * s - marg
        h = (g1 - 1) * s + n - off - top + marg
        I = _read_padded(copol, top, h)
        if cfg.compute_cutoff:
            x, valid = _normalise(I, copol.spacing, cfg.norm_sigma_m)
        else:
            valid = np.isfinite(I) & (I > 0)
            x = np.zeros(I.shape, np.float32)
        xp = _read_padded(crosspol, top, h, allow_negative=True) if crosspol is not None else None
        for gi in range(g0, g1):
            r0 = gi * s - off - top
            xs = np.zeros((n, Wp), np.float32)
            vs = np.zeros((n, Wp), np.float32)
            xs[:, off:off + W] = x[r0:r0 + n] * valid[r0:r0 + n]
            vs[:, off:off + W] = valid[r0:r0 + n]
            # windows j = columns [j*s, j*s + n) of the padded strip
            starts = np.arange(gw) * s
            idx = starts[:, None] + np.arange(n)[None, :]         # (gw, n)
            out["valid"][gi] = vs[:, idx].mean(axis=(0, 2))
            if cfg.compute_cutoff:
                rho_az, rho_rg = _acf_profiles(xs, vs, starts, idx, n, nlag)
                out["az"][gi] = equivalent_width(rho_az, lag_az, cfg.min_lag_m, cfg.int_max_m)
                out["rg"][gi] = equivalent_width(rho_rg, lag_rg, cfg.min_lag_m, cfg.int_max_m)
                # classical Kerbaol-type Gaussian fits, for reference
                out["az_fit"][gi] = fit_gaussian_width(rho_az, lag_az, cfg.min_lag_m,
                                                       cfg.min_rho, cfg.lobe_frac)
                out["rg_fit"][gi] = fit_gaussian_width(rho_rg, lag_rg, cfg.min_lag_m,
                                                       cfg.min_rho, cfg.lobe_frac)
            out["copol"][gi] = _window_mean_db(I[r0:r0 + n], starts, n, off, W, Wp)
            if xp is not None:
                out["xpol"][gi] = _window_mean_db(xp[r0:r0 + n], starts, n, off, W, Wp)
    return out


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------

def _gmm2(X, m_init, n_iter=200):
    """Two-component full-covariance Gaussian mixture (EM). X: (N, D)."""
    N, D = X.shape
    mu = np.array(m_init, float)
    cov = np.array([np.cov(X.T) + 1e-6 * np.eye(D)] * 2)
    w = np.array([0.5, 0.5])
    for _ in range(n_iter):
        logp = np.empty((N, 2))
        for k in range(2):
            d = X - mu[k]
            ic = np.linalg.inv(cov[k])
            logp[:, k] = np.log(w[k]) - 0.5 * (np.einsum("ni,ij,nj->n", d, ic, d)
                                               + np.log(np.linalg.det(cov[k])) + D * np.log(2 * np.pi))
        m = logp.max(1, keepdims=True)
        r = np.exp(logp - m)
        r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-9
        w_new = nk / N
        mu_new = (r.T @ X) / nk[:, None]
        for k in range(2):
            d = X - mu_new[k]
            cov[k] = (r[:, k, None] * d).T @ d / nk[k] + 1e-6 * np.eye(D)
        if np.allclose(mu_new, mu, atol=1e-6) and np.allclose(w_new, w, atol=1e-6):
            mu, w = mu_new, w_new
            break
        mu, w = mu_new, w_new
    return w, mu, cov


def _posterior(X, w, mu, cov, dims):
    """P(component 0) using only feature columns ``dims`` (marginal Gaussians)."""
    lp = []
    for k in range(2):
        c = cov[k][np.ix_(dims, dims)]
        d = X[:, dims] - mu[k][dims]
        ic = np.linalg.inv(c)
        lp.append(np.log(w[k]) - 0.5 * (np.einsum("ni,ij,nj->n", d, ic, d) + np.log(np.linalg.det(c))))
    lp = np.array(lp)
    return 1.0 / (1.0 + np.exp(np.clip(lp[1] - lp[0], -50, 50)))


def _gmm_regression(X, t, init, n_iter=300, flat=()):
    """Gaussian mixture whose component means vary linearly with a covariate t.

    X: (N, D) features, t: (N,) covariate (e.g. scaled incidence), init: (K, D) initial
    means. Means mu_k(t) = A_k + B_k t, full covariances, constant weights. EM.
    Components listed in ``flat`` have B_k = 0 (no dependence on t).
    Returns weights, coefficients (K, 2, D) [A; B], covariances (K, D, D), resp (N, K).
    """
    N, D = X.shape
    K = len(init)
    Dm = np.column_stack([np.ones(N), t])                     # design matrix
    coef = np.zeros((K, 2, D))
    coef[:, 0] = init
    cov = np.array([np.cov(X.T) + 1e-3 * np.eye(D)] * K)
    w = np.full(K, 1.0 / K)
    for it in range(n_iter):
        logp = np.empty((N, K))
        for k in range(K):
            d = X - Dm @ coef[k]
            ic = np.linalg.inv(cov[k])
            logp[:, k] = np.log(w[k]) - 0.5 * (np.einsum("ni,ij,nj->n", d, ic, d)
                                               + np.log(np.linalg.det(cov[k])))
        mx = logp.max(1, keepdims=True)
        r = np.exp(logp - mx)
        r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-9
        old = coef.copy()
        for k in range(K):
            if k in flat:
                coef[k, 0] = (r[:, k, None] * X).sum(0) / nk[k]
                coef[k, 1] = 0.0
            else:
                Wd = Dm * r[:, k, None]
                coef[k] = np.linalg.solve(Dm.T @ Wd + 1e-9 * np.eye(2), Wd.T @ X)
            d = X - Dm @ coef[k]
            cov[k] = (r[:, k, None] * d).T @ d / nk[k] + 1e-3 * np.eye(D)
        w = nk / N
        if np.abs(coef - old).max() < 1e-5:
            break
    return w, coef, cov, r


def classify_copol(xpol_db, copol_db, inc_deg, valid, cfg: IceMaskConfig):
    """Ice probability from cross-pol and the cross/co-pol ratio, with incidence-dependent
    class means (mixture of regressions, ``cfg.n_classes`` classes).

    Wind-roughened open water can be as bright as ice in cross-pol, but its co-pol is
    brighter still, so its cross/co-pol ratio is lower than over ice. Over the ocean the
    co-pol falls steeply with incidence, so the ratio rises towards far range; letting the
    water class means depend on incidence handles this. The ice class (initialised bright,
    high ratio) has incidence-independent means: otherwise, when ice and water occupy
    different parts of the swath, a slope could absorb the water into the ice class. Ice = the class with the highest ratio
    among those whose cross-pol is clearly (> 3 dB) above the darkest class, both taken at
    the median incidence. Returns (p_ice, info) or (None, info) if not applicable.
    """
    ratio = xpol_db - copol_db
    ok = valid & np.isfinite(xpol_db) & np.isfinite(ratio)
    inc = np.where(np.isfinite(inc_deg), inc_deg, np.nanmedian(inc_deg)) if np.isfinite(inc_deg).any() \
        else np.zeros(xpol_db.shape)
    if ok.sum() < 100:
        return None, {"reason": "not enough cells with co-pol"}
    t0 = float(np.median(inc[ok]))
    t = (inc[ok] - t0) / 10.0
    X = np.column_stack([xpol_db[ok], ratio[ok]])
    q = lambda a, p: np.percentile(a, p)
    init = [[q(X[:, 0], 85), q(X[:, 1], 85)],      # ice: bright, high ratio
            [q(X[:, 0], 5), q(X[:, 1], 50)],       # calm water: dark
            [q(X[:, 0], 50), q(X[:, 1], 10)]][:cfg.n_classes]   # windy water: low ratio
    w, coef, cov, r = _gmm_regression(X, t, init, flat=(0,) if cfg.flat_ice_class else ())
    mu0 = coef[:, 0]                                  # class means at the median incidence
    darkest = mu0[:, 0].min()
    cand = [k for k in range(len(w)) if mu0[k, 0] > darkest + 3.0 and w[k] > 0.02
            and (cfg.ice_class_min_ratio_db is None or mu0[k, 1] >= cfg.ice_class_min_ratio_db)]
    info = dict(classes=[dict(weight=float(w[k]), crosspol_db=float(mu0[k, 0]),
                              ratio_db=float(mu0[k, 1]),
                              crosspol_slope_db_per_deg=float(coef[k, 1, 0] / 10),
                              ratio_slope_db_per_deg=float(coef[k, 1, 1] / 10))
                         for k in range(len(w))], median_incidence=t0)
    if not cand:
        info["reason"] = ("no class clearly brighter in cross-pol than the darkest with an "
                          "ice-like cross/co-pol ratio")
        return None, info
    ice = max(cand, key=lambda k: mu0[k, 1])
    others = [k for k in range(len(w)) if k != ice]
    extra = [k for k in others if w[k] > 0.02 and cfg.extra_ice_min_ratio_db is not None
             and mu0[k, 1] >= cfg.extra_ice_min_ratio_db
             and (cfg.ice_class_min_crosspol_db is None or mu0[k, 0] >= cfg.ice_class_min_crosspol_db)
             and (cfg.extra_ice_min_crosspol_db is None or mu0[k, 0] >= cfg.extra_ice_min_crosspol_db)]
    others = [k for k in others if k not in extra]
    water = [k for k in others if w[k] > 0.02] or others   # ignore empty classes
    margin = float(mu0[ice, 0] - max(mu0[k, 0] for k in water)) if water else np.inf
    info["ice_crosspol_margin_db"] = margin
    if cfg.ice_class_min_crosspol_db is not None and mu0[ice, 0] < cfg.ice_class_min_crosspol_db:
        info["reason"] = ("ice class cross-pol %.1f dB below %.1f dB (noise floor, low-wind "
                          "water): no SAR ice class" % (mu0[ice, 0], cfg.ice_class_min_crosspol_db))
        return None, info
    if cfg.ice_min_crosspol_margin_db is not None and margin < cfg.ice_min_crosspol_margin_db:
        info["reason"] = ("highest-ratio class not brighter in cross-pol than the water classes "
                          "(%.1f dB < %.1f dB): no SAR ice class"
                          % (margin, cfg.ice_min_crosspol_margin_db))
        return None, info
    # the ice class must also be well separated in ratio or cross-pol from the others
    sep = min([float(np.sqrt((mu0[ice] - mu0[k]) @ np.linalg.inv(0.5 * (cov[ice] + cov[k]))
                             @ (mu0[ice] - mu0[k]))) for k in others] or [np.inf])
    info.update(ice_class=int(ice), separation=sep, extra_ice_classes=[int(k) for k in extra])
    if sep < cfg.min_separation:
        info["reason"] = "ice class not separated (single surface type?)"
        return None, info
    p = np.full(xpol_db.shape, np.nan)
    p[ok] = r[:, [ice] + extra].sum(axis=1)
    if cfg.ice_cell_gate_db is not None and water:
        # per-cell gate: not brighter than the brightest water class at this incidence -> water
        ref = np.max([coef[k, 0, 0] + coef[k, 1, 0] * t for k in water], axis=0)
        dark = X[:, 0] < ref + cfg.ice_cell_gate_db
        gated = dark & (p[ok] > 0.5)
        pv = p[ok]
        pv[dark] = np.minimum(pv[dark], 1e-3)
        p[ok] = pv
        info["gated_dark_cells"] = int(gated.sum())
    info["ice_weight"] = float(min(w[[ice] + extra].sum(), 0.999))
    return p, info


def classify(xpol_db, cutoff_m, valid, cfg: IceMaskConfig):
    """Returns (p_ice, method_used, info).

    1. Two-class 1-D Gaussian mixture on cross-pol (dB): ice = brighter class.
    2. The cut-off is added (2-D mixture) only if it is informative in this scene:
       its median over confident HV-water cells must exceed ``cutoff_ratio_min`` x the
       median over confident HV-ice cells. Over calm water the cut-off is low (little
       orbital motion), and over ice it is widened by swell and floe texture, so it can
       be uninformative or even reversed.
    3. If cross-pol is not bimodal (single surface type), cells are classified with
       the fixed thresholds (water: cross-pol below ``crosspol_threshold_db`` or
       cut-off above ``cutoff_threshold_m``).
    """
    lc = np.log10(np.clip(cutoff_m, 20.0, None))
    p = np.full(xpol_db.shape, np.nan)
    okx = valid & np.isfinite(xpol_db)
    info = {}

    def thresholds():
        water = (xpol_db < cfg.crosspol_threshold_db) | (cutoff_m > cfg.cutoff_threshold_m)
        return np.where(okx, (~water).astype(float), np.nan)

    if cfg.method != "gmm" or okx.sum() < 50:
        return thresholds(), "threshold", info
    x = xpol_db[okx][:, None]
    w1, mu1, cov1 = _gmm2(x, [[np.percentile(x, 80)], [np.percentile(x, 20)]])
    ice = int(np.argmax(mu1[:, 0]))
    sep1 = float(abs(mu1[0, 0] - mu1[1, 0]) / np.sqrt(0.5 * (cov1[0, 0, 0] + cov1[1, 0, 0])))
    info.update(crosspol_means_db=sorted(mu1[:, 0].tolist()), crosspol_separation=sep1)
    if sep1 < cfg.min_separation or min(w1) < 0.02:
        info["reason"] = "cross-pol not bimodal (single surface type?)"
        return thresholds(), "threshold", info
    if ice == 1:
        w1, mu1, cov1 = w1[::-1], mu1[::-1], cov1[::-1]
    p_hv = np.full(xpol_db.shape, np.nan)
    p_hv[okx] = _posterior(x, w1, mu1, cov1, [0])
    info["ice_weight"] = float(w1[0])

    # is the cut-off informative here?
    conf_i = (p_hv > 0.95) & np.isfinite(lc)
    conf_w = (p_hv < 0.05) & np.isfinite(lc)
    use_cut = False
    if conf_i.sum() > 30 and conf_w.sum() > 30:
        ci, cw = np.median(cutoff_m[conf_i]), np.median(cutoff_m[conf_w])
        info.update(cutoff_median_ice_m=float(ci), cutoff_median_water_m=float(cw))
        use_cut = cw > cfg.cutoff_ratio_min * max(ci, 20.0)
    if not use_cut:
        info["cutoff_used"] = False
        info["reason"] = "cut-off not informative in this scene (not higher over water)"
        return p_hv, "gmm-crosspol", info

    both = okx & np.isfinite(lc)
    X = np.column_stack([xpol_db[both], lc[both]])
    init = [[mu1[0, 0], np.median(lc[conf_i])], [mu1[1, 0], np.median(lc[conf_w])]]
    w, mu, cov = _gmm2(X, init)
    ice2 = int(np.argmax(mu[:, 0]))
    if ice2 != int(np.argmin(mu[:, 1])):
        info.update(cutoff_used=False, reason="2-D mixture inconsistent; cross-pol only")
        return p_hv, "gmm-crosspol", info
    if ice2 == 1:
        w, mu, cov = w[::-1], mu[::-1], cov[::-1]
    p = p_hv.copy()
    p[both] = _posterior(X, w, mu, cov, [0, 1])
    info.update(cutoff_used=True, means=mu.tolist())
    return p, "gmm-crosspol+cutoff", info


# ---------------------------------------------------------------------------
# passive-microwave sea-ice concentration prior (e.g. AMSR2 ASI 6.25 km)
# ---------------------------------------------------------------------------

def load_sic(path):
    """Sea-ice concentration grid from a NetCDF file on a polar stereographic grid.

    Reads variable ``z`` (University of Bremen ASI) or the first 2-D variable with a
    ``grid_mapping``. Returns dict(x, y, sic [%], a, e, lat_ts, lon0, hemi).
    """
    import netCDF4

    d = netCDF4.Dataset(path)
    d.set_auto_mask(False)          # old netCDF4 + new NumPy: masked reads fail
    name = "z" if "z" in d.variables else next(
        n for n, v in d.variables.items() if v.ndim == 2 and "grid_mapping" in v.ncattrs())
    v = d.variables[name]
    z = v[:].astype(float)
    if "_FillValue" in v.ncattrs():
        z[z == v.getncattr("_FillValue")] = np.nan
    gm = d.variables[v.getncattr("grid_mapping")]
    att = {k: gm.getncattr(k) for k in gm.ncattrs()}
    a = float(att.get("semi_major_axis", 6378137.0))
    inv_f = float(att.get("inverse_flattening", 298.257223563))
    f = 1.0 / inv_f
    out = dict(x=d.variables["x"][:].astype(float), y=d.variables["y"][:].astype(float),
               sic=z, a=a, e=float(np.sqrt(2 * f - f * f)),
               lat_ts=float(att.get("standard_parallel", 70.0)),
               lon0=float(att.get("straight_vertical_longitude_from_pole", -45.0)),
               hemi="north" if float(att.get("latitude_of_projection_origin", 90.0)) > 0 else "south")
    d.close()
    return out


def sic_on_grid(sic, lat_c, lon_c, radius_km=12.5, nearest=False):
    """SIC (%) at the mask cell centres: maximum within ``radius_km`` (tolerance for the
    coarse footprint and geolocation), bilinear, or the value of the containing SIC pixel
    with ``nearest``. NaN where there is no data (land, gaps)."""
    from .polar import project

    lc = lambda a: 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])
    z = np.exp(1j * np.radians(lon_c))
    clat, clon = lc(lat_c), np.degrees(np.angle(lc(z)))
    px, py = project(clat, clon, sic["hemi"], a=sic["a"], e=sic["e"],
                     lat_ts=sic["lat_ts"], lon0=sic["lon0"])
    x, y, g = sic["x"], sic["y"], sic["sic"]
    dx, dy = x[1] - x[0], y[1] - y[0]
    nrad = max(int(np.ceil(radius_km * 1e3 / abs(dx))), 0)
    if nrad:
        filled = np.where(np.isfinite(g), g, -1.0)
        size = 2 * nrad + 1
        yy, xx = np.mgrid[-nrad:nrad + 1, -nrad:nrad + 1]
        disk = (xx ** 2 + yy ** 2) <= nrad ** 2
        g = ndimage.maximum_filter(filled, footprint=disk, mode="nearest")
        g = np.where(g < 0, np.nan, g)
    ii, jj = (py - y[0]) / dy, (px - x[0]) / dx
    order = 0 if nearest else 1
    val = ndimage.map_coordinates(np.nan_to_num(g, nan=0.0), [ii, jj], order=order, mode="nearest")
    nan = ndimage.map_coordinates(np.isnan(g).astype(float), [ii, jj], order=order, mode="nearest")
    out = np.where(nan > 0.5, np.nan, val)
    outside = (ii < 0) | (ii > len(y) - 1) | (jj < 0) | (jj > len(x) - 1)
    out[outside] = np.nan
    return out


def apply_prior(p, ice_weight, prior, max_lr=None):
    """Replace the mixture's scene-wide ice weight by a per-cell prior (Bayes' rule):
    likelihood ratio = posterior odds / prior odds of the mixture; NaN prior -> unchanged.
    ``max_lr`` caps the SAR likelihood ratio (and its inverse): Gaussian-mixture tails and
    overlapping windows make the SAR evidence overconfident."""
    q = np.clip(p, 1e-9, 1 - 1e-9)
    lr = (q / (1 - q)) * ((1 - ice_weight) / ice_weight)
    if max_lr:
        lr = np.clip(lr, 1.0 / max_lr, max_lr)
    pi = np.asarray(prior)
    post = pi * lr / (pi * lr + (1 - pi))
    return np.where(np.isfinite(pi) & np.isfinite(p), post, p)


def clean_mask(p_ice, valid, step_area_km2, cfg: IceMaskConfig):
    q = np.where(np.isfinite(p_ice), p_ice, 0.5)
    q = ndimage.median_filter(q, size=3, mode="nearest")
    m = q > 0.5
    # opening / closing on an edge-padded grid: scipy erodes with "outside = 0",
    # which would strip ice from every image border
    pad = np.pad(m, 2, mode="edge")
    pad = ndimage.binary_closing(ndimage.binary_opening(pad, iterations=1), iterations=1)
    m = pad[2:-2, 2:-2]
    min_cells = max(int(np.ceil(cfg.min_object_km2 / step_area_km2)), 1)
    for target in (True, False):          # small ice patches, then small water holes
        lab, n = ndimage.label(m == target)
        if n:
            sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            small = np.isin(lab, 1 + np.flatnonzero(sizes < min_cells))
            m[small] = not target
    return m & valid


def land_mask(lat_c, lon_c):
    """Land cells (True) from Natural Earth 10 m land polygons via cartopy, or None.

    ``lat_c``, ``lon_c``: cell-corner arrays; cells are tested at their centres."""
    try:
        import cartopy.feature as cfeature
        from matplotlib.path import Path
    except ImportError:
        return None
    la = 0.25 * (lat_c[:-1, :-1] + lat_c[1:, :-1] + lat_c[:-1, 1:] + lat_c[1:, 1:])
    lo = 0.25 * (lon_c[:-1, :-1] + lon_c[1:, :-1] + lon_c[:-1, 1:] + lon_c[1:, 1:])
    pts = np.column_stack([lo.ravel(), la.ravel()])
    ext = (lo.min() - 1, lo.max() + 1, la.min() - 1, la.max() + 1)
    land = np.zeros(len(pts), bool)
    try:
        from shapely.geometry import box

        bb = box(ext[0], ext[2], ext[1], ext[3])
        geoms = [g.intersection(bb) for g in
                 cfeature.NaturalEarthFeature("physical", "land", "10m").intersecting_geometries(ext)]
    except Exception:
        return None
    for g in geoms:
        for poly in getattr(g, "geoms", [g]):
            if poly.is_empty or not hasattr(poly, "exterior"):
                continue
            path = Path(np.asarray(poly.exterior.coords)[:, :2])
            cand = ~land
            land[cand] = path.contains_points(pts[cand])
            for hole in poly.interiors:     # lakes inside land
                hp = Path(np.asarray(hole.coords)[:, :2])
                land[land & hp.contains_points(pts)] = False
    return land.reshape(la.shape)


def estimate_ice_mask(copol, crosspol, cfg: Optional[IceMaskConfig] = None,
                      progress=True, sic=None) -> IceMask:
    """Ice mask from a co-pol scene (azimuth cut-off) and a noise-corrected cross-pol
    scene on the same grid (e.g. ``SafeScene(safe, 'vh', denoise=True)``)."""
    cfg = cfg or IceMaskConfig()
    f = window_features(copol, crosspol, cfg, progress)
    lat, lon = corner_latlon(copol, f["valid"].shape, cfg.step)
    gh, gw = f["valid"].shape
    R, C = np.meshgrid(np.minimum((np.arange(gh) + 0.5) * cfg.step, copol.shape[0] - 1),
                       np.minimum((np.arange(gw) + 0.5) * cfg.step, copol.shape[1] - 1),
                       indexing="ij")
    g = copol.geo(R.ravel(), C.ravel())
    inc = g[2].reshape(gh, gw) if g is not None else None
    return mask_from_features(f, cfg, copol.spacing, copol.shape, lat, lon, inc, sic)


def otsu_threshold(v, bins=200):
    """Otsu threshold of a 1-D sample (maximises the between-class variance)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    h, e = np.histogram(v, bins=bins)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu0 = m0 / w0
        mu1 = (m0[-1] - m0) / w1
        sb = w0 * w1 * (mu0 - mu1) ** 2
    return float(c[np.nanargmax(sb[:-1])])


def mask_from_features(f, cfg, spacing, shape, lat=None, lon=None, inc=None,
                       sic=None) -> IceMask:
    """Classification and clean-up from precomputed window features (fast; re-tuning).

    ``sic``: optional passive-microwave concentration (``load_sic``), used as a per-cell
    prior on top of the SAR mixture: it suppresses false ice (e.g. wind-roughened water
    at low incidence) far from any ice, while the SAR decides near the ice edge."""
    land = land_mask(lat, lon) if (cfg.land_mask and lat is not None) else None
    if land is not None and land.any() and cfg.land_buffer_km > 0:
        dyb, dxb = spacing
        land = ndimage.distance_transform_edt(~land, sampling=(cfg.step * dyb, cfg.step * dxb)) \
            < cfg.land_buffer_km * 1e3
    valid = f["valid"] >= cfg.min_valid
    if land is not None:
        valid &= ~land
    az, rg = f["az"], f["rg"]
    if cfg.cutoff_feature == "corrected":
        with np.errstate(invalid="ignore"):
            cut = np.sqrt(np.clip(az ** 2 - rg ** 2, 0, None))
        cut = np.where(np.isfinite(az) & np.isfinite(rg), cut, np.nan)
    else:
        cut = az
    p, method, info = None, "", {}
    if cfg.use_copol and "copol" in f and np.isfinite(f["copol"]).any():
        p, info = classify_copol(f["xpol"], f["copol"],
                                 inc if inc is not None else np.full(valid.shape, np.nan),
                                 valid, cfg)
        method = "gmm-crosspol+ratio(incidence)"
        if p is not None:   # cells without co-pol: cross-pol-only posterior
            miss = valid & np.isfinite(f["xpol"]) & ~np.isfinite(p)
            if miss.any():
                p2, _, _ = classify(f["xpol"], cut, valid, cfg)
                p[miss] = p2[miss]
    sic_gate = False
    has_copol = "copol" in f and np.isfinite(f["copol"]).any()
    if p is None and cfg.fallback == "vh-valley" and has_copol:
        x = f["xpol"]
        with np.errstate(invalid="ignore"):
            ratio = x - f["copol"]
        ok = valid & np.isfinite(x) & np.isfinite(ratio)
        thr = float(np.clip(otsu_threshold(x[ok]), *cfg.fallback_vh_range)) if ok.sum() > 100 \
            else cfg.fallback_vh_range[0]
        rmin = cfg.threshold_min_ratio_db if cfg.threshold_min_ratio_db is not None else -np.inf
        p = np.where(ok, ((x > thr) & (ratio > rmin)).astype(float), np.nan)
        info = dict(copol_classifier=info, fallback="vh-valley", vh_threshold_db=thr,
                    min_ratio_db=float(rmin))
        method = "vh-valley(%.1f dB)+ratio" % thr
        sic_gate = True
    elif p is None:
        p, method, info2 = classify(f["xpol"], cut, valid, cfg)
        info = dict(info2, copol_classifier=info) if info else info2
        # fallback classifiers (cross-pol only or thresholds): also require an ice-like ratio,
        # as wind-roughened water can be the brightest cross-pol class (ratio ~ -20 dB)
        if cfg.threshold_min_ratio_db is not None \
                and "copol" in f and np.isfinite(f["copol"]).any():
            with np.errstate(invalid="ignore"):
                low = (f["xpol"] - f["copol"]) < cfg.threshold_min_ratio_db
            p = np.where(low & np.isfinite(p), 0.0, p)
            method += "+ratio"
            info["threshold_low_ratio_cells"] = int((low & valid).sum())
    sic_grid = None
    coast = None   # cells where the SIC is not trusted (land spillover)
    if sic is not None and cfg.sic_native_coast_km > 0:
        raw = np.asarray(sic["sic"], float)
        landn = ~np.isfinite(raw)
        if landn.any():
            px = float(np.median(np.abs(np.diff(sic["x"]))))
            dn = ndimage.distance_transform_edt(~landn) * px
            near = (dn <= max(cfg.sic_native_coast_km * 1e3, px)) & ~landn
            sic = dict(sic, sic=np.where(near, np.nan, raw))
            info["sic_native_coast_pixels"] = int(near.sum())
    if sic is not None and lat is not None and land is not None and land.any() \
            and cfg.sic_coast_buffer_km > 0:
        dy, dx = spacing
        d_land = ndimage.distance_transform_edt(~land, sampling=(cfg.step * dy, cfg.step * dx))
        coast = d_land < cfg.sic_coast_buffer_km * 1e3
        info["sic_coast_buffer_km"] = cfg.sic_coast_buffer_km
        info["sic_coast_cells"] = int((coast & valid).sum())

    def _sic(*a, fill=cfg.sic_coast_fill, **k):
        """SIC on the mask grid. In the coastal band (land spillover): NaN with fill=False,
        else the value of the nearest offshore cell (NaN if the scene has none)."""
        g = sic_on_grid(sic, lat, lon, *a, **k)
        if coast is None:
            return g
        if not fill:
            return np.where(coast, np.nan, g)
        off = ~coast & np.isfinite(g)
        if not off.any():
            return np.where(coast, np.nan, g)
        idx = ndimage.distance_transform_edt(~off, return_distances=False, return_indices=True)
        filled = g[idx[0], idx[1]]
        return np.where(coast & ~land, filled, g)

    if sic is not None and lat is not None and sic_gate:
        pix = _sic(radius_km=0.0, nearest=True)
        have = np.isfinite(pix) & valid
        sar_ice = have & (p > 0.5)
        with np.errstate(invalid="ignore"):
            agree = float((pix[sar_ice] >= cfg.sic_ice_threshold).mean()) if sar_ice.any() else 1.0
        info["sar_sic_agreement"] = agree
        if agree >= cfg.fallback_min_sic_agreement:
            # SAR threshold decides; the SIC only removes 'ice' far from any passive-microwave ice
            sic_grid = _sic(cfg.fallback_sic_gate_km)
            with np.errstate(invalid="ignore"):
                far = np.isfinite(sic_grid) & (sic_grid < cfg.sic_ice_threshold)
            info["sic_gated_cells"] = int((far & valid & (p > 0.5)).sum())
            p = np.where(far, 0.0, p)
            method += "+SIC gate (%g km)" % cfg.fallback_sic_gate_km
        else:
            # SAR 'ice' mostly outside the passive-microwave ice: the SIC decides where it has
            # data (with the ratio condition), the SAR threshold in the coastal band only
            sic_d = sic
            if cfg.sic_decide_native_median and cfg.sic_decide_native_median > 1:
                # median of the raw passive-microwave grid: removes isolated pixels (land
                # and gaps count as 0 for the filter and stay NaN)
                raw = np.asarray(sic["sic"], float)
                med = ndimage.median_filter(np.where(np.isfinite(raw), raw, 0.0),
                                            size=cfg.sic_decide_native_median, mode="nearest")
                sic_d = dict(sic, sic=np.where(np.isfinite(raw), med, np.nan))
            sm = sic_on_grid(sic_d, lat, lon, 0.0)    # bilinear, smoother than the nearest pixel
            if coast is not None:
                sm = np.where(coast, np.nan, sm)
            # coastal band (and pixels dropped near the SIC coastline): the SAR threshold is not
            # reliable in this branch, so they take the nearest offshore SIC
            gap = ~np.isfinite(sm) & valid
            off = np.isfinite(sm)
            if gap.any() and off.any():
                idx = ndimage.distance_transform_edt(~off, return_distances=False,
                                                     return_indices=True)
                sm = np.where(gap, sm[idx[0], idx[1]], sm)
                info["sic_filled_coastal_cells"] = int(gap.sum())
            dyc, dxc = cfg.step * spacing[0], cfg.step * spacing[1]
            if cfg.sic_decide_smooth_km > 0:
                ok_s = np.isfinite(sm)
                sig = (cfg.sic_decide_smooth_km * 1e3 / dyc, cfg.sic_decide_smooth_km * 1e3 / dxc)
                num = ndimage.gaussian_filter(np.where(ok_s, sm, 0.0), sig, mode="nearest")
                den = ndimage.gaussian_filter(ok_s.astype(float), sig, mode="nearest")
                with np.errstate(invalid="ignore", divide="ignore"):
                    sm = np.where(ok_s, num / den, np.nan)
            sic_grid = sm
            with np.errstate(invalid="ignore"):
                low_ratio = (f["xpol"] - f["copol"]) < (cfg.threshold_min_ratio_db
                                                        if cfg.threshold_min_ratio_db is not None
                                                        else -np.inf)
                ice = (sm >= cfg.sic_decide_threshold) & ~low_ratio
            if cfg.sic_decide_median_cells and cfg.sic_decide_median_cells > 1:
                ice = ndimage.median_filter(ice.astype(np.uint8), size=cfg.sic_decide_median_cells,
                                            mode="nearest").astype(bool)
            p = np.where(np.isfinite(sm), ice.astype(float), p)
            method += "+SIC decides (SAR/SIC agreement %.0f %%, SIC >= %g %% smoothed)" % (
                100 * agree, cfg.sic_decide_threshold)
    elif sic is not None and lat is not None:
        # prior: none in the coastal band, where the SAR (with the cross-pol gate) decides
        sic_grid = _sic(cfg.sic_radius_km, fill=cfg.sic_coast_fill and "ice_weight" not in info)
        if "ice_weight" in info and np.isfinite(sic_grid).any():
            prior = np.clip(sic_grid / 100.0, *cfg.sic_prior_range)
            p = apply_prior(p, info["ice_weight"], prior, cfg.max_likelihood_ratio)
            method += "+SIC prior"
            info["sic_prior_cells"] = int(np.isfinite(sic_grid).sum())
        elif np.isfinite(sic_grid).any():
            # the SAR classes are not separable (single surface type, e.g. an all-ocean or
            # all-ice scene): fixed SAR thresholds are unreliable (wind-roughened ocean exceeds
            # them), so the passive-microwave product decides wherever it has data
            pix = _sic(radius_km=0.0, nearest=True)
            have = np.isfinite(pix)
            p = np.where(have, (pix >= cfg.sic_ice_threshold).astype(float), p)
            method += "+SIC decides (SAR classes not separable)"
            info["sic_decided_cells"] = int((have & valid).sum())
    dy, dx = spacing
    area = cfg.step ** 2 * dy * dx / 1e6
    mask = clean_mask(p, valid, area, cfg)
    if sic is not None and lat is not None and cfg.sic_force_ice is not None:
        # never call water a cell lying in a passive-microwave pixel at full concentration
        pix = _sic(radius_km=0.0, nearest=True)
        with np.errstate(invalid="ignore"):
            force = valid & (pix >= cfg.sic_force_ice - 1e-3)
        info["forced_ice_cells"] = int((force & ~mask).sum())
        mask |= force
    return IceMask(mask=mask, p_ice=p.astype(np.float32), crosspol_db=f["xpol"], cutoff_az=az,
                   width_rg=rg, cutoff=cut.astype(np.float32), valid=valid, step=cfg.step,
                   spacing=(dy, dx), shape=shape, config=cfg, method_used=method,
                   gmm=info, lat=lat, lon=lon, incidence=inc,
                   land=land if land is not None else np.zeros(mask.shape, bool),
                   features=f, sic=sic_grid)


def cross_polarisation(pols, copol):
    """Cross-pol partner of a co-pol channel present in ``pols`` (vv->vh, hh->hv)."""
    want = {"vv": "vh", "hh": "hv"}.get(copol)
    return want if want in pols else next((p for p in pols if p[0] != p[1]), None)


# ---------------------------------------------------------------------------
# validation against a reference ice-edge line (e.g. a GeoJSON LineString)
# ---------------------------------------------------------------------------

def load_edge_line(path):
    """(lon, lat) arrays of a GeoJSON LineString / MultiLineString (Feature or collection)."""
    import json

    d = json.load(open(path))
    feats = d["features"] if d.get("type") == "FeatureCollection" else [d]
    pts = []
    for f in feats:
        g = f.get("geometry", f)
        if g["type"] == "LineString":
            pts += g["coordinates"]
        elif g["type"] == "MultiLineString":
            for part in g["coordinates"]:
                pts += part
    a = np.asarray(pts, float)
    return a[:, 0], a[:, 1]


def validate_against_edge(im: "IceMask", line_lon, line_lat, ice_side=None):
    """Compare an IceMask with a reference ice-edge line.

    Cells are assigned to a side of the line using the nearest segment; only cells
    whose nearest point is inside the line (not beyond its ends) are scored.
    ``ice_side``: 'left' / 'right' of the line direction, or None to choose the side
    holding most land cells (ice usually lies between the coast and the edge).
    Returns a dict of scores and the reference arrays.
    """
    from scipy.spatial import cKDTree

    from .polar import hemisphere, project

    hemi = hemisphere(line_lat)
    lc = lambda a: 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])
    z = np.exp(1j * np.radians(im.lon))
    clat, clon = lc(im.lat), np.degrees(np.angle(lc(z)))
    px, py = project(clat, clon, hemi)
    lx, ly = project(line_lat, line_lon, hemi)
    P = np.column_stack([px.ravel(), py.ravel()])
    A = np.column_stack([lx[:-1], ly[:-1]])
    B = np.column_stack([lx[1:], ly[1:]])
    AB = B - A
    best_d = np.full(len(P), np.inf)
    best_s = np.zeros(len(P))
    best_t = np.zeros(len(P))
    best_k = np.zeros(len(P), int)
    for k in range(len(A)):
        ap = P - A[k]
        t = np.clip((ap @ AB[k]) / (AB[k] @ AB[k]), 0, 1)
        d = np.hypot(*(ap - t[:, None] * AB[k]).T)
        upd = d < best_d
        best_d[upd], best_t[upd], best_k[upd] = d[upd], t[upd], k
        best_s[upd] = np.sign(AB[k, 0] * ap[upd, 1] - AB[k, 1] * ap[upd, 0])   # >0: left
    interior = ~(((best_k == 0) & (best_t == 0)) | ((best_k == len(A) - 1) & (best_t == 1)))
    side = best_s.reshape(clat.shape)
    interior = interior.reshape(clat.shape)
    if ice_side is None:
        land = im.land if im.land is not None else np.zeros(side.shape, bool)
        nl, nr = (land & (side > 0)).sum(), (land & (side < 0)).sum()
        ice_side = "left" if nl >= nr else "right"
    ref = side > 0 if ice_side == "left" else side < 0
    score = im.valid & interior
    agree = (im.mask == ref)[score]

    # edge distances: boundary cells of the estimated mask vs the reference line
    m = im.mask & im.valid
    water = ~im.mask & im.valid
    nb = np.zeros_like(m)
    for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb |= np.roll(water, sh, axis=(0, 1))
    boundary = m & nb & interior
    d_est = best_d.reshape(clat.shape)[boundary]
    seg = np.linspace(0, 1, 20)[:, None]
    dense = (A[:, None] + seg[None] * AB[:, None]).reshape(-1, 2)
    bxy = np.column_stack([px[boundary], py[boundary]])
    # only line points lying over the analysed scene (the reference may extend beyond it)
    vxy = np.column_stack([px[im.valid], py[im.valid]])
    cell = max(np.nanmedian(np.hypot(np.diff(px, axis=0), np.diff(py, axis=0))),
               np.nanmedian(np.hypot(np.diff(px, axis=1), np.diff(py, axis=1))))
    if len(vxy):
        dense = dense[cKDTree(vxy).query(dense)[0] <= 1.5 * cell]
    d_ref = cKDTree(bxy).query(dense)[0] if (len(bxy) and len(dense)) else np.array([np.nan])
    tp = (im.mask & ref)[score].sum()
    return dict(ice_side=ice_side, n_scored=int(score.sum()),
                accuracy=float(agree.mean()) if agree.size else np.nan,
                ice_recall=float(tp / max(ref[score].sum(), 1)),
                ice_precision=float(tp / max(im.mask[score].sum(), 1)),
                edge_to_line_km=dict(median=float(np.median(d_est) / 1e3) if d_est.size else np.nan,
                                     p90=float(np.percentile(d_est, 90) / 1e3) if d_est.size else np.nan),
                line_to_edge_km=dict(median=float(np.median(d_ref) / 1e3),
                                     p90=float(np.percentile(d_ref, 90) / 1e3)),
                reference=ref, scored=score, distance_m=best_d.reshape(clat.shape))
