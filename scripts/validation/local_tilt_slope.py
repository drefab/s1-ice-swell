"""Large-scale incidence dependence of sigma0 (dB/deg) around a point of a Sentinel-1 GRD scene.
usage: python local_tilt_slope.py SAFE LAT LON [HALF_KM]
(1) azimuth-averaged range profile of sigma0 (dB of the mean intensity) in a 2*HALF_KM box, linear fit
    against incidence; (2) Theil-Sen fit on 500 m block means of the same box."""
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.stats import theilslopes

from sarwaves.io import SafeScene
from sarwaves.s3 import local_product

safe_name, lat0, lon0 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
half_km = float(sys.argv[4]) if len(sys.argv) > 4 else 25.0
with local_product(safe_name, os.environ.get("S3CACHE", "s3cache")) as safe:
    pol = "hh" if "_1SDH_" in safe_name else "vv"
    with SafeScene(safe, pol) as sc:
        H, W = sc.shape
        dy, dx = sc.spacing
        rr, cc = np.meshgrid(np.linspace(0, H - 1, 80), np.linspace(0, W - 1, 80), indexing="ij")
        la, lo, inc = sc.geo(rr.ravel(), cc.ravel())
        f = LinearNDInterpolator(np.c_[la, lo], np.c_[rr.ravel(), cc.ravel()])
        r0, c0 = f(np.array([[lat0, lon0]]))[0]
        hr, hc = int(half_km * 1000 / dy), int(half_km * 1000 / dx)
        r1, c1 = max(int(r0) - hr, 0), max(int(c0) - hc, 0)
        blk = sc.read(r1, c1, min(2 * hr, H - r1), min(2 * hc, W - c1)).astype(float)
        cols = c1 + np.arange(blk.shape[1])
        _, _, inc_c = sc.geo(np.full(cols.size, r0), cols)
blk[~np.isfinite(blk) | (blk <= 0)] = np.nan
# (1) range profile: mean intensity over azimuth, 250 m range bins
nb = int(250 / dx)
prof = np.nanmean(blk, axis=0)
n = prof.size // nb
p_db = 10 * np.log10(prof[:n * nb].reshape(n, nb).mean(1))
i_b = np.asarray(inc_c)[:n * nb].reshape(n, nb).mean(1)
ok = np.isfinite(p_db)
a1, b1 = np.polyfit(i_b[ok], p_db[ok], 1)
res = p_db[ok] - (a1 * i_b[ok] + b1)
print("range profile: slope %.3f dB/deg over %.1f-%.1f deg (rms residual %.2f dB, %d bins)"
      % (a1, i_b[ok].min(), i_b[ok].max(), res.std(), ok.sum()))
# (2) 500 m block means, Theil-Sen
m = int(500 / dx)
nr, nc = blk.shape[0] // m, blk.shape[1] // m
bm = np.nanmean(blk[:nr * m, :nc * m].reshape(nr, m, nc, m), axis=(1, 3))
ib = np.asarray(inc_c)[:nc * m].reshape(nc, m).mean(1)
X = np.broadcast_to(ib, bm.shape).ravel()
Y = 10 * np.log10(bm.ravel())
g = np.isfinite(Y)
sl, ic, lo_, hi_ = theilslopes(Y[g], X[g])
print("500 m blocks: Theil-Sen slope %.3f dB/deg (95 %%: %.3f to %.3f), %d blocks" % (sl, lo_, hi_, g.sum()))
# halves of the box in azimuth (spatial stability)
for name, sel in (("first half", slice(0, nr // 2)), ("second half", slice(nr // 2, nr))):
    y = 10 * np.log10(bm[sel].ravel()); x = np.broadcast_to(ib, bm[sel].shape).ravel(); g = np.isfinite(y)
    print("  %s: Theil-Sen %.3f dB/deg" % (name, theilslopes(y[g], x[g])[0]))
