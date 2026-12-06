"""Buoy frequency spectrum vs SAR elevation spectrum (linear velocity bunching) near the buoy.

usage: [SECTOR=90] [HP_SHARP=450,650] [HP_M=..] [BG_PCT=..] [TARGET=lat,lon] [TILT_DB=-0.3 TILT_SIGN=1]
       python buoy_vb_spectrum.py SAFE_NAME LAT LON HEADING_DEG OUT.png [RADIUS_KM]

SAR: boxes of 10 km (four overlapping 5 km windows of the full-resolution sigma0) centred on a 5 km
grid within RADIUS_KM of the buoy. In each box: modulation sigma0/mean - 1, optionally high-passed
to remove the long-scale sea-ice signal before the inversion (HP_SHARP=L1,L2: Fourier filter, scales
above L2 m removed, below L1 m kept, cosine taper; HP_M: Gaussian high-pass of sigma HP_M m),
2-D Hann periodogram, speckle floor (median level at 25-60 m) removed, optional isotropic background
per wavenumber ring (BG_PCT percentile over directions), divided by |T_vb(k)|^2 (range/azimuth
components of the image wavenumber), kept within +-SECTOR deg of the two swell axes (SECTOR=90: all
directions; waves within ANG_CUT deg of the range axis always left out), converted to a frequency
spectrum (E(f), ring sums) with deep-water dispersion.
Plotted: the box on the buoy (or the box nearest TARGET, e.g. the position of the wave field
propagated with the group velocity) and the 10-90 % range of all boxes; the spectra are saved in
OUT_spectra.npz (see plot_2buoys.py for the comparison with two buoy spectra).
TILT_DB (dB/deg, from local_tilt_slope.py) adds the tilt modulation to velocity bunching (complex sum);
the cross term has the sign of the azimuth component of the propagation (TILT_SIGN=+1: waves travelling
with the flight direction).
Report D2.3 Fig. 7: SECTOR=90 HP_SHARP=450,650, RADIUS_KM=25 (with tilt: TILT_DB=-0.30 and -0.56).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator

from sarwaves.io import SafeScene
from sarwaves.s3 import local_product

G, R_E, H_SAT, V_SAT = 9.81, 6371e3, 693e3, 7600.0
NW, ANG_CUT = 512, 12.0
FBAND = (0.045, 0.14)                       # comparison band (Hz)
F_LOW = 0.05                                # long-scale ice structure indicator: f < F_LOW
AXES = (32.0, 114.0)                        # wave axes of the two SAR swell systems at the buoy (deg from N, mod 180)
SECTOR = float(os.environ.get("SECTOR", 30.0))
STEP_KM = 5.0
HP_M = float(os.environ.get("HP_M", 0))       # Gaussian high-pass of the modulation image (sigma, m); 0 = off
HP_SHARP = os.environ.get("HP_SHARP")            # "L1,L2": Fourier high-pass of the image, 0 above L2 m, 1 below L1 m
TILT_DB = float(os.environ.get("TILT_DB", 0))       # ice backscatter incidence slope (dB/deg); 0 = velocity bunching only
TILT_SIGN = float(os.environ.get("TILT_SIGN", 1))   # sign of the tilt term relative to velocity bunching (convention check)
BG_PCT = float(os.environ.get("BG_PCT", 0))   # ring-wise isotropic background (percentile over directions); 0 = off

# buoy NERSC-ROVER25-06, 2025-03-31 18:21:35Z: spectrum values (evenly spaced bins; the rise of the
# first peak at 0.05 Hz and the middle of the second peak at 0.10 Hz), scaled to Hs = 1.31 m
DFB = 0.05 / 11
BF = 0.05 - 1.5 * DFB + DFB * np.arange(20)
BE = np.array([0.03, 0.3, 2.4, 2.8, 2.85, 2.9, 2.6, 1.75, 1.0, 0.95, 1.15, 0.9, 1.6, 1.65, 0.7, 0.7, 0.32, 0.15, 0.05, 0.02])
# the buoy spectrum is E(f) (directional spectrum integrated over directions with the polar Jacobian),
# the same quantity as the SAR E(f) below (2-D wavenumber density summed over the area of each frequency ring)
BE = BE * (1.31 / 4) ** 2 / (BE.sum() * DFB)


def box_spectrum(blk, dy, dx, th, R, head):
    win = np.outer(np.hanning(NW), np.hanning(NW))
    P, n = 0, 0
    for i0 in (0, NW // 2):
        for j0 in (0, NW // 2):
            s = blk[i0:i0 + NW, j0:j0 + NW]
            if s.shape != (NW, NW) or not np.isfinite(s).all() or (s <= 0).mean() > 0.01:
                return None
            m = s / s.mean() - 1.0
            if HP_M > 0:
                from scipy.ndimage import gaussian_filter
                m = m - gaussian_filter(m, (HP_M / dy, HP_M / dx), mode="reflect")
            if HP_SHARP:
                L1, L2 = map(float, HP_SHARP.split(","))
                kk = 2 * np.pi * np.hypot(*np.meshgrid(np.fft.fftfreq(NW, dx), np.fft.fftfreq(NW, dy)))
                k1, k2 = 2 * np.pi / L2, 2 * np.pi / L1
                Hf = np.clip((kk - k1) / (k2 - k1), 0, 1)
                Hf = 0.5 - 0.5 * np.cos(np.pi * Hf)
                m = np.real(np.fft.ifft2(np.fft.fft2(m - m.mean()) * Hf))
            F = np.fft.fftshift(np.fft.fft2((m - m.mean()) * win))
            P = P + np.abs(F) ** 2 * dx * dy / (win ** 2).sum()
            n += 1
    P = P / n
    fy = np.fft.fftshift(np.fft.fftfreq(NW, dy))
    fx = np.fft.fftshift(np.fft.fftfreq(NW, dx))
    FX, FY = np.meshgrid(fx, fy)
    k_r, k_az = 2 * np.pi * FX, 2 * np.pi * FY
    k = np.hypot(k_r, k_az)
    lam = np.where(k > 0, 2 * np.pi / np.maximum(k, 1e-12), np.inf)
    Pm = np.clip(P - np.median(P[(lam < 60) & (lam > 25)]), 0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = (R / V_SAT) * np.sqrt(G * k) * np.abs(k_az) * np.abs((k_r / k) * np.sin(th) + 1j * np.cos(th))
        if TILT_DB:
            # tilt + velocity bunching (x = ground range away from the radar, y = azimuth along flight):
            #   T_tilt = -i k_x s,  s = d ln(sigma0)/d(incidence)  (local incidence = theta - d eta/dx)
            #   T_vb   = i (R/V) w k_y [(k_x/k) sin(theta) + i cos(theta)]  (shift +(R/V) v_towards_radar along flight)
            # cross term 2 Re(T_vb T_tilt*) = -2 (R/V) w s sin(theta) k_x^2 k_y / k : its sign is that of k_y, the
            # azimuth component of the propagation. TILT_SIGN = +1: waves propagating with the flight direction.
            kyp = TILT_SIGN * np.abs(k_az)
            Tvb = 1j * (R / V_SAT) * np.sqrt(G * k) * kyp * ((k_r / k) * np.sin(th) + 1j * np.cos(th))
            s_tilt = TILT_DB * np.log(10) / 10 * 180 / np.pi
            Tt = -1j * k_r * s_tilt
            T = np.abs(Tvb + Tt)
        ang = np.degrees(np.arctan2(np.abs(k_az), np.abs(k_r)))
    ff = np.sqrt(G * k) / (2 * np.pi)
    if BG_PCT > 0:                                 # isotropic ice-texture background, ring by ring
        dk = 2 * np.pi * (fx[1] - fx[0])
        ring = np.round(k / dk).astype(int)
        valid = (k > 0) & (ang >= ANG_CUT)
        nr = ring.max() + 1
        bg = np.zeros(nr)
        for r in range(1, nr):
            v = Pm[(ring == r) & valid]
            if v.size:
                bg[r] = np.percentile(v, BG_PCT)
        Pm = np.clip(Pm - bg[ring], 0, None)
    best = None
    for sg in (1, -1):
        dirimg = np.degrees(np.arctan2(sg * k_az, k_r)) % 180
        sect = np.zeros_like(k, bool)
        for a in AXES:
            sect |= np.abs((dirimg - ((a - (head + 90.0)) % 180) + 90) % 180 - 90) <= SECTOR
        e = Pm[sect & (ff > 0.055) & (ff < 0.11)].sum()
        if best is None or e > best[0]:
            best = (e, sg, sect)
    ok = (k > 0) & (ang >= ANG_CUT) & best[2]
    Fe = np.where(ok, Pm / np.maximum(T, 1e-9) ** 2, 0.0)
    dA = (fx[1] - fx[0]) * (fy[1] - fy[0])
    fb = np.arange(0.035, FBAND[1] + 1e-9, 0.005)
    E = np.array([Fe[(ff >= a) & (ff < b)].sum() * dA / (b - a) for a, b in zip(fb[:-1], fb[1:])])
    return 0.5 * (fb[:-1] + fb[1:]), E


def main():
    safe_name, lat0, lon0, head, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    radius = float(sys.argv[6]) if len(sys.argv) > 6 else 25.0
    boxes = []
    with local_product(safe_name, os.environ.get("S3CACHE", "s3cache")) as safe:
        pol = "hh" if "_1SDH_" in safe_name else "vv"
        with SafeScene(safe, pol) as sc:
            H, W = sc.shape
            dy, dx = sc.spacing
            rr, cc = np.meshgrid(np.linspace(0, H - 1, 80), np.linspace(0, W - 1, 80), indexing="ij")
            la, lo, inc = sc.geo(rr.ravel(), cc.ravel())
            f = LinearNDInterpolator(np.c_[la, lo], np.c_[rr.ravel(), cc.ravel(), inc])
            r0, c0, _ = f(np.array([[lat0, lon0]]))[0]
            half = NW // 2 + NW // 4
            step = int(STEP_KM * 1000 / dx)
            n = int(radius * 1000 / dx / step)
            for i in range(-n, n + 1):
                for j in range(-n, n + 1):
                    if np.hypot(i, j) * step * dx / 1000 > radius:
                        continue
                    rc, cc0 = int(r0) + i * step, int(c0) + j * step
                    if rc - half < 0 or cc0 - half < 0 or rc + half > H or cc0 + half > W:
                        continue
                    blk = sc.read(rc - half, cc0 - half, 2 * half, 2 * half).astype(float)
                    gla, glo, ginc = sc.geo([rc], [cc0])
                    th = np.radians(float(ginc[0]))
                    look = np.arcsin(R_E * np.sin(th) / (R_E + H_SAT))
                    R = (R_E + H_SAT) * np.cos(look) - np.sqrt(R_E ** 2 - ((R_E + H_SAT) * np.sin(look)) ** 2)
                    res = box_spectrum(blk, dy, dx, th, R, head)
                    if res is None:
                        continue
                    fm, E = res
                    band = (fm >= 0.06) & (fm <= 0.11)
                    low = fm < F_LOW
                    boxes.append(dict(dkm=np.hypot(i, j) * step * dx / 1000, fm=fm, E=E,
                                      lowratio=E[low].mean() / max(E[band].mean(), 1e-9),
                                      lat=float(gla[0]), lon=float(glo[0])))
    target = os.environ.get("TARGET")             # "lat,lon": box nearest to the propagated wave-field position
    if target:
        tla, tlo = map(float, target.split(","))
        centre = min(boxes, key=lambda b: (b["lat"] - tla) ** 2 + ((b["lon"] - tlo) * np.cos(np.radians(tla))) ** 2)
        print("box nearest to the target %.4fN %.4fE: %.4fN %.4fE, %.1f km from the buoy" % (tla, tlo, centre["lat"], centre["lon"], centre["dkm"]))
    else:
        centre = min(boxes, key=lambda b: b["dkm"])
    fm = centre["fm"]
    inb = (fm >= FBAND[0]) & (fm <= FBAND[1])
    df = fm[1] - fm[0]

    def hs(E, sel=None):
        m = inb if sel is None else sel
        return 4 * np.sqrt(E[m].sum() * df)
    EB = BE                                                  # buoy E(f), m2/Hz
    binb = (BF >= FBAND[0]) & (BF <= FBAND[1])
    hs_b = 4 * np.sqrt(EB[binb].sum() * DFB)
    allE = np.array([b["E"] for b in boxes])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(fm[inb], np.percentile(allE, 10, axis=0)[inb], np.percentile(allE, 90, axis=0)[inb],
                    color="#f0c9a6", alpha=0.6, lw=0,
                    label="SAR, 10-90 %% range of the %d boxes of 10 km within %d km" % (len(boxes), radius))
    ax.step(BF, BE, where="mid", color="#257de0", lw=1.8, label="buoy NERSC-ROVER25-06 (18:21 UTC): Hs %.2f m" % hs_b)
    ax.plot(fm[inb], centre["E"][inb], color="#c8641e", lw=1.9,
            label=("SAR, 10 km box %.0f km from the buoy along the long-swell propagation (18:50 UTC): Hs %.2f m"
                   % (centre["dkm"], hs(centre["E"]))) if target else
                  "SAR, 10 km box on the buoy (18:50 UTC): Hs %.2f m" % hs(centre["E"]))
    ax.set_xlim(0.04, 0.15)
    ax.set_ylim(0, 1.1 * max(BE.max(), np.percentile(allE, 90, axis=0)[inb].max()))
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("elevation variance density E(f) (m2/Hz)")
    sec = ax.secondary_xaxis("top", functions=(lambda f_: 1 / np.maximum(f_, 1e-6), lambda p_: 1 / np.maximum(p_, 1e-6)))
    sec.set_xlabel("period (s)", fontsize=9, color="#555555")
    sec.tick_params(labelsize=8, colors="#555555")
    ax.set_title("S1C 2025-03-31 18:50:57 near the buoy: linear velocity bunching, +-%g deg around the two swell axes\n"
                 "Hs over %.3f-%.2f Hz" % (SECTOR, FBAND[0], FBAND[1]), fontsize=9, loc="left")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    np.savez(out.replace(".png", "_spectra.npz"), fm=fm, centre=centre["E"], all=allE, BF=BF, BE=BE)
    print("boxes %d | Hs over the band: buoy %.2f, SAR box on the buoy %.2f, SAR median %.2f (10-90 %% of boxes %.2f-%.2f) m"
          % (len(boxes), hs_b, hs(centre["E"]), hs(np.median(allE, axis=0)),
             np.percentile([hs(e) for e in allE], 10), np.percentile([hs(e) for e in allE], 90)))
    for lab, a, b in (("long-swell SAR band", 0.062, 0.070), ("short-swell SAR band", 0.103, 0.113)):
        fsel = (fm >= a - 0.0025) & (fm <= b + 0.0025)
        bsel = (BF >= a - DFB / 2) & (BF <= b + DFB / 2)
        hb = [hs(e, fsel) for e in allE]
        print("  %s %.3f-%.3f Hz: Hs buoy %.2f m | SAR selected box %.2f m | boxes median %.2f (10-90 %% %.2f-%.2f) m"
              % (lab, a, b, 4 * np.sqrt(EB[bsel].sum() * DFB), hs(centre["E"], fsel), np.median(hb),
                 np.percentile(hb, 10), np.percentile(hb, 90)))
    split = BF < 0.0864
    print("  buoy split at 0.086 Hz: low %.2f m, high %.2f m" % (4 * np.sqrt(EB[split].sum() * DFB), 4 * np.sqrt(EB[~split].sum() * DFB)))


if __name__ == "__main__":
    main()
