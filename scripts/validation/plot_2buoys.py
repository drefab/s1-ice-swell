"""SAR velocity-bunching elevation spectrum (npz from buoy_vb_spectrum.py) against the buoy NERSC-ROVER25-06
spectra of 18:21 and 20:22 UTC.  usage: python plot_2buoys.py SPECTRA.npz OUT.png [TITLE]"""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

npz, out = sys.argv[1], sys.argv[2]
title = sys.argv[3] if len(sys.argv) > 3 else None
d = np.load(npz)
fm, E, allE, BF, BE = d["fm"], d["centre"], d["all"], d["BF"], d["BE"]
DFB = 0.05 / 11
# buoy 20:22:13 UTC on the same frequency bins, scaled to its Hs 1.60 m
B2 = np.array([0.05, 0.25, 2.05, 7.6, 8.7, 5.35, 2.45, 1.05, 0.95, 0.65, 0.75, 0.95, 0.9, 0.8, 0.3, 0.1, 0.03, 0.02, 0.0, 0.0])
B2 = B2 * (1.60 / 4) ** 2 / (B2.sum() * DFB)
inb = (fm >= 0.045) & (fm <= 0.14)
df = fm[1] - fm[0]
hs = lambda e, m: 4 * np.sqrt(e[m].sum() * df)
hb = lambda e, m: 4 * np.sqrt(e[m].sum() * DFB)

fig, ax = plt.subplots(figsize=(9, 5))
ax.fill_between(fm[inb], np.percentile(allE, 10, 0)[inb], np.percentile(allE, 90, 0)[inb], color="#f0c9a6", alpha=0.6,
                lw=0, label="SAR, 10-90 %% range of the %d boxes of 10 km within 25 km" % len(allE))
ax.step(BF, BE, where="mid", color="#257de0", lw=1.8, label="buoy 18:21 UTC (68.601N 21.335W): Hs 1.31 m")
ax.step(BF, B2, where="mid", color="#0b3c7a", lw=1.8, ls="--", label="buoy 20:22 UTC (68.576N 21.466W): Hs 1.60 m")
ax.plot(fm[inb], E[inb], color="#c8641e", lw=1.9,
        label="SAR 18:50 UTC, linear velocity bunching, box on the buoy: Hs %.2f m" % hs(E, inb))
ax.set_xlim(0.04, 0.15)
ax.set_ylim(0, 1.1 * max(B2.max(), np.percentile(allE, 90, 0)[inb].max(), E[inb].max()))
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("elevation variance density E(f) (m2/Hz)")
sec = ax.secondary_xaxis("top", functions=(lambda f: 1 / np.maximum(f, 1e-6), lambda p: 1 / np.maximum(p, 1e-6)))
sec.set_xlabel("period (s)", fontsize=9, color="#555555")
sec.tick_params(labelsize=8, colors="#555555")
if title:
    ax.set_title(title, fontsize=9, loc="left")
ax.legend(loc="upper right", fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(out, dpi=140)
for lab, a, b in (("long band 0.062-0.070", 0.062, 0.070), ("short band 0.103-0.113", 0.103, 0.113),
                  ("total 0.045-0.14", 0.045, 0.14)):
    fs = (fm >= a - 0.0025) & (fm <= b + 0.0025) if "band" in lab else (fm >= a) & (fm < b)
    bs = (BF >= a - DFB / 2) & (BF <= b + DFB / 2) if "band" in lab else (BF >= a) & (BF < b)
    print("%-24s buoy18:21 %.2f  buoy20:22 %.2f  SAR %.2f" % (lab, hb(BE, bs), hb(B2, bs), hs(E, fs)))
