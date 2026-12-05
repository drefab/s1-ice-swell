"""Map: SAR swell amplitude (sys1, sys2) with the six ICESat-2 beams. usage: python is2_valmap.py RUN ATL07 OUT.png"""
import os, sys, h5py, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from s1_ice_swell.polar import project, hemisphere
run, h5f, out = sys.argv[1:4]
xy = lambda la, lo: tuple(v / 1e3 for v in project(la, lo, hemisphere(la)))
q = np.load(os.path.join(run, "quicklook.npz")); ov = q["overview"]
QX, QY = xy(q["lat"], q["lon"]); QX, QY = QX[:-1, :-1], QY[:-1, :-1]
fig, ax = plt.subplots(figsize=(13, 10))
ax.pcolormesh(QX[::3, ::3], QY[::3, ::3], ov[::3, ::3], cmap="gray", vmin=np.nanpercentile(ov, 2), vmax=np.nanpercentile(ov, 98), shading="auto", rasterized=True)
for sub, cm in (("", "YlOrBr"), ("system2", "PuBu")):
    p = os.path.join(run, sub, "swell_maps.npz")
    if not os.path.exists(p): continue
    w = np.load(p); ok = np.isfinite(w["lat"]); X, Y = xy(np.where(ok, w["lat"], np.nanmean(w["lat"])), np.where(ok, w["lon"], np.nanmean(w["lon"])))
    a = np.where(w["mask"], w["amplitude"], np.nan)
    ax.pcolormesh(X[::2, ::2], Y[::2, ::2], a[::2, ::2], cmap=cm, vmin=0, vmax=np.nanpercentile(a, 98), shading="auto", rasterized=True, alpha=0.9)
lo_, hi_ = ax.get_xlim(), ax.get_ylim()
with h5py.File(h5f, "r") as h:
    for gt, c in (("gt1l", "red"), ("gt1r", "red"), ("gt2l", "lime"), ("gt2r", "lime"), ("gt3l", "cyan"), ("gt3r", "cyan")):
        if gt + "/sea_ice_segments" not in h: continue
        s = h[gt + "/sea_ice_segments"]; la, lo = s["latitude"][:], s["longitude"][:]
        X, Y = xy(la, lo); k = (X > lo_[0] - 20) & (X < lo_[1] + 20) & (Y > hi_[0] - 20) & (Y < hi_[1] + 20)
        typ = s["heights/height_segment_type"][:]
        ax.plot(X[k], Y[k], ",", color=c, alpha=0.3)
        g = k & (typ >= 1) & (s["heights/height_segment_quality"][:] == 1)
        ax.plot(X[g], Y[g], ".", color=c, ms=1)
        if k.any(): ax.text(X[k][0], Y[k][0], gt, color=c, fontsize=8)
ax.set_xlim(lo_); ax.set_ylim(hi_); ax.set_aspect("equal")
ax.set_title("%s: swell amplitude (orange sys1, blue sys2) and ICESat-2 beams (red gt1, green gt2, cyan gt3; dots = good ice segments)" % os.path.basename(run.rstrip("/")), fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=80)
