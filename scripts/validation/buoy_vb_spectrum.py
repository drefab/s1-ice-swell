"""Buoy frequency spectrum vs SAR height spectrum (linear velocity bunching) around the buoy.

usage: python buoy_vb_spectrum.py SAFE_NAME LAT LON HEADING_DEG OUT.png
SAR: sigma0 in a box around the buoy (4 overlapping windows of NW px, 10 m pixels), modulation
sigma0/mean - 1, 2-D Hann periodogram, speckle noise floor (median level at wavelengths < 60 m)
removed, divided by |T_vb(k)|^2 (range/azimuth components of the image wavenumber), integrated
over directions (waves within ANG_CUT deg of the range axis left out) and converted to a
frequency spectrum with deep-water dispersion. Optional azimuth cut-off correction exp((k_az xi)^2).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator

from s1_ice_swell.io import SafeScene
from s1_ice_swell.s3 import local_product

G, R_E, H_SAT, V_SAT = 9.81, 6371e3, 693e3, 7600.0
NW, ANG_CUT, XI = 512, 12.0, 21.0
FBAND = (0.045, 0.14)                       # comparison band (Hz): all the buoy energy, no ice structure / no cut-off blow-up
CMAX = 3.0                                  # cap of the azimuth cut-off correction factor
AXES = (32.0, 114.0)                        # wave axes of the two SAR swell systems at the buoy (deg from N, mod 180)
SECTOR = 30.0                               # half-width of the directional sectors kept (deg)          # window (px), excluded sector around range (deg), cut-off scale (m)

# buoy NERSC-ROVER25-06, 2025-03-31 18:21:35Z, digitised from the spectrum figure (bins of ~0.0039 Hz),
# rescaled to Hs = 1.31 m
BF = 0.0435 + 0.0039 * np.arange(20)
BE = np.array([0.03, 0.3, 2.4, 2.8, 2.85, 2.9, 2.6, 1.75, 1.0, 0.95, 1.15, 0.9, 1.6, 1.65, 0.7, 0.7, 0.32, 0.15, 0.05, 0.02])
BE = BE * (1.31 / 4) ** 2 / (BE.sum() * 0.0039)


def main():
    safe_name, lat0, lon0, head, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    with local_product(safe_name, os.environ.get("S3CACHE", "s3cache")) as safe:
        pol = "hh" if "_1SDH_" in safe_name else "vv"
        with SafeScene(safe, pol) as sc:
            H, W = sc.shape
            rr, cc = np.meshgrid(np.linspace(0, H - 1, 80), np.linspace(0, W - 1, 80), indexing="ij")
            la, lo, inc = sc.geo(rr.ravel(), cc.ravel())
            f = LinearNDInterpolator(np.c_[la, lo], np.c_[rr.ravel(), cc.ravel(), inc])
            r0, c0, th = f(np.array([[lat0, lon0]]))[0]
            dy, dx = sc.spacing
            half = NW // 2 + NW // 4
            blk = sc.read(int(r0) - half, int(c0) - half, 2 * half, 2 * half).astype(float)
    th = np.radians(th)
    look = np.arcsin(R_E * np.sin(th) / (R_E + H_SAT))
    R = (R_E + H_SAT) * np.cos(look) - np.sqrt(R_E ** 2 - ((R_E + H_SAT) * np.sin(look)) ** 2)
    win = np.outer(np.hanning(NW), np.hanning(NW))
    P = 0
    nwin = 0
    for i0 in (0, NW // 2):
        for j0 in (0, NW // 2):
            s = blk[i0:i0 + NW, j0:j0 + NW]
            if s.shape != (NW, NW) or not np.isfinite(s).all():
                continue
            m = s / s.mean() - 1.0
            F = np.fft.fftshift(np.fft.fft2((m - m.mean()) * win))
            P = P + np.abs(F) ** 2 * dx * dy / (win ** 2).sum()     # variance density per (cycle/m)^2
            nwin += 1
    P = P / nwin
    fy = np.fft.fftshift(np.fft.fftfreq(NW, dy))                    # azimuth (rows)
    fx = np.fft.fftshift(np.fft.fftfreq(NW, dx))                    # range (columns)
    FX, FY = np.meshgrid(fx, fy)
    k_r, k_az = 2 * np.pi * FX, 2 * np.pi * FY
    k = np.hypot(k_r, k_az)
    lam = np.where(k > 0, 2 * np.pi / np.maximum(k, 1e-12), np.inf)
    noise = np.median(P[(lam < 60) & (lam > 25)])
    Pm = np.clip(P - noise, 0, None)
    w = np.sqrt(G * k)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = (R / V_SAT) * w * np.abs(k_az) * np.abs((k_r / k) * np.sin(th) + 1j * np.cos(th))
        ang = np.degrees(np.arctan2(np.abs(k_az), np.abs(k_r)))     # 0 = range-travelling waves
    # directional sectors around the two swell axes (axis mod 180 -> image frame; azimuth sign ambiguous:
    # both conventions tried, the one holding most swell-band energy is kept)
    best = None
    for sgn in (1, -1):
        dirimg = np.degrees(np.arctan2(sgn * k_az, k_r)) % 180          # wave axis in the image, from range
        sect = np.zeros_like(k, bool)
        for a in AXES:
            d = (dirimg - ((a - (head + 90.0)) % 180) + 90) % 180 - 90
            sect |= np.abs(d) <= SECTOR
        fsw = np.sqrt(G * k) / (2 * np.pi)
        e = Pm[sect & (fsw > 0.055) & (fsw < 0.11)].sum()
        if best is None or e > best[0]:
            best = (e, sgn, sect)
    sect = best[2]
    ok = (k > 0) & (ang >= ANG_CUT) & sect
    Fe = np.where(ok, Pm / np.maximum(T, 1e-9) ** 2, 0.0)          # height density per (cycle/m)^2
    Fc = Fe * np.minimum(np.exp((k_az * XI) ** 2), CMAX)            # azimuth cut-off corrected (capped)
    dA = (fx[1] - fx[0]) * (fy[1] - fy[0])
    # frequency spectrum: E(f) df = sum of the 2-D density over the annulus of wavenumbers of [f, f+df]
    fb = np.arange(FBAND[0], FBAND[1] + 1e-9, 0.005)
    ff = np.sqrt(G * k) / (2 * np.pi)
    Ef, Efc = [], []
    for a, b in zip(fb[:-1], fb[1:]):
        sel = (ff >= a) & (ff < b)
        Ef.append(Fe[sel].sum() * dA / (b - a))
        Efc.append(Fc[sel].sum() * dA / (b - a))
    fm = 0.5 * (fb[:-1] + fb[1:])
    Ef, Efc = np.array(Ef), np.array(Efc)
    df = fb[1] - fb[0]
    inb = (BF >= FBAND[0]) & (BF <= FBAND[1])
    hs_b = 4 * np.sqrt(BE[inb].sum() * 0.0039)
    hs_s = 4 * np.sqrt(Ef.sum() * df)
    hs_c = 4 * np.sqrt(Efc.sum() * df)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.step(BF, BE, where="mid", color="#257de0", lw=1.8, label="buoy NERSC-ROVER25-06 (18:21 UTC): Hs %.2f m" % hs_b)
    ax.plot(fm, Ef, color="#c8641e", lw=1.8, label="SAR, linear velocity bunching, +-%d deg around the two swell axes (18:50 UTC): Hs %.2f m" % (SECTOR, hs_s))
    ax.plot(fm, Efc, color="#c8641e", lw=1.2, ls="--", label="SAR, with azimuth cut-off correction (xi = %d m, capped x%g): Hs %.2f m" % (XI, CMAX, hs_c))
    ax.set_xlim(0.04, 0.15)
    ax.set_ylim(0, 1.25 * max(BE.max(), Ef.max(), Efc.max()))
    ax.set_title("S1C 2025-03-31 18:50:57 around the buoy (68.601N 21.335W, 10 km box); Hs over %.3f-%.2f Hz" % FBAND,
                 fontsize=10, loc="left")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("elevation variance density (m2/Hz)")
    sec = ax.secondary_xaxis("top", functions=(lambda f_: 1 / np.maximum(f_, 1e-6), lambda p_: 1 / np.maximum(p_, 1e-6)))
    sec.set_xlabel("period (s)", fontsize=9, color="#555555")
    sec.tick_params(labelsize=8, colors="#555555")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print("azimuth sign convention %+d;" % best[1], "windows %d | incidence %.1f deg, R/V %.0f s | Hs buoy %.2f, SAR VB %.2f, with cut-off %.2f m | noise %.3g"
          % (nwin, np.degrees(th), R / V_SAT, hs_b, hs_s, hs_c, noise))
    for a in (0.0635, 0.10):
        i = np.argmin(abs(fm - a)); print("  f %.3f Hz: buoy %.2f, SAR %.2f, SAR cut-off corr %.2f m2/Hz" % (a, np.interp(a, BF, BE), Ef[i], Efc[i]))


if __name__ == "__main__":
    main()
