"""Along-track profiles: ICESat-2 ATL07 sea-ice height anomaly and Sentinel-1 sigma0 modulation
(full resolution, averaged along the wave crests), for the beams crossing the SAR swell.

usage: python is2_profile_plot.py RUN_DIR SAFE_NAME ATL07.h5 OUT_PREFIX [BEAMS...]
"""
import os
import sys

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from s1_ice_swell.io import SafeScene                     # noqa: E402
from s1_ice_swell.polar import destination                 # noqa: E402
from s1_ice_swell.s3 import local_product                  # noqa: E402

DX, HALF_CREST, CREST_STEP, LOWPASS = 10.0, 750.0, 50.0, 2000.0
H_SAT, V_SAT, G = 693e3, 7600.0, 9.81
BAND = (0.6, 1.6)            # band-pass around the along-track swell wavelength
R = 6371e3
EPOCH = np.datetime64("2018-01-01T00:00:00")


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * R


def axial_mean(deg):
    d = deg[np.isfinite(deg)]
    a = np.radians(2 * d)
    return (np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180


def bearing(lat1, lon1, lat2, lon2):
    la1, la2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(la2),
                                 np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(dl))) % 360


def runmean(v, n):
    ok = np.isfinite(v)
    num = ndimage.uniform_filter1d(np.where(ok, v, 0.0), n, mode="nearest")
    den = ndimage.uniform_filter1d(ok.astype(float), n, mode="nearest")
    return np.where(den > 0.3, num / np.maximum(den, 1e-9), np.nan)


def bandpass(v, lmin, lmax):
    ok = np.isfinite(v)
    u = np.where(ok, v - np.nanmean(v), 0.0)
    F = np.fft.rfft(u)
    f = np.fft.rfftfreq(u.size, DX)
    with np.errstate(divide="ignore"):
        lam = np.where(f > 0, 1 / np.maximum(f, 1e-12), np.inf)
    F[(lam < lmin) | (lam > lmax)] = 0
    out = np.fft.irfft(F, u.size)
    out[~ok] = np.nan
    return out


def t_vb(k, axis_deg, heading_deg, inc_deg):
    """|T| of velocity bunching (linear), deep water: (R/V) w |k_x| |(k_l/k) sin(th) + i cos(th)|."""
    th = np.radians(inc_deg)
    look = np.arcsin(R * np.sin(th) / (R + H_SAT))
    Rs = (R + H_SAT) * np.cos(look) - np.sqrt(R ** 2 - ((R + H_SAT) * np.sin(look)) ** 2)
    phi = np.radians(axis_deg - (heading_deg + 90.0))          # angle to the range direction (right-looking)
    kl, kx = k * np.cos(phi), k * np.sin(phi)
    return (Rs / V_SAT) * np.sqrt(G * k) * abs(kx) * abs((kl / k) * np.sin(th) + 1j * np.cos(th)), Rs


def spectrum(v):
    """One-sided variance density (units of v squared per cycle/m)."""
    v = np.where(np.isfinite(v), v, 0.0)
    v = v - v.mean()
    w = np.hanning(v.size)
    P = 2 * np.abs(np.fft.rfft(v * w)) ** 2 * DX / (w ** 2).sum()
    f = np.fft.rfftfreq(v.size, DX)
    return f[1:], P[1:]


def main():
    run, safe_name, h5f, out = sys.argv[1:5]
    beams = sys.argv[5:] or ["gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r"]
    z = np.load(os.path.join(run, "swell_maps.npz"))
    import glob
    import netCDF4
    heading = float(netCDF4.Dataset(glob.glob(os.path.join(run, "*_swell.nc"))[0]).getncattr("platform_heading"))
    ok = np.isfinite(z["lat"]) & np.isfinite(z["lon"])
    gidx = np.flatnonzero(ok.ravel())
    gtree = cKDTree(xyz(z["lat"].ravel()[gidx], z["lon"].ravel()[gidx]))
    with local_product(safe_name, os.environ.get("S3CACHE", "s3cache")) as safe:
        pol = "hh" if "_1SDH_" in safe_name else "vv"
        with SafeScene(safe, pol) as sc:
            H, W = sc.shape
            rr, cc = np.meshgrid(np.linspace(0, H - 1, 60), np.linspace(0, W - 1, 60), indexing="ij")
            g = sc.geo(rr.ravel(), cc.ravel())
            la_g, lo_g = g[0], g[1]
            inc_g = g[2]
            P = xyz(la_g, lo_g)[:, :2]
            inv = LinearNDInterpolator(P, np.c_[rr.ravel(), cc.ravel(), inc_g])
            with h5py.File(h5f, "r") as h5:
                for gt in beams:
                    if gt + "/sea_ice_segments" not in h5:
                        continue
                    s = h5[gt + "/sea_ice_segments"]
                    lat, lon, x = s["latitude"][:], s["longitude"][:], s["seg_dist_x"][:]
                    hh, ts = s["heights/height_segment_height"][:], s["delta_time"][:]
                    good = ((s["heights/height_segment_quality"][:] == 1) & (s["heights/height_segment_type"][:] >= 1)
                            & (np.abs(hh) < 10))
                    d, k = gtree.query(xyz(lat, lon))
                    inside = d < 250
                    sel = inside & good
                    if sel.sum() < 300:
                        continue
                    msk = z["mask"].ravel()[gidx[k]] > 0
                    swell_frac = msk[sel].mean()
                    lat, lon, x, hh, ts, mk = lat[sel], lon[sel], x[sel], hh[sel], ts[sel], msk[sel]
                    xs = np.arange(x.min(), x.max(), DX)
                    gap = np.interp(xs, x, np.r_[np.diff(x), 0]) > 100
                    hi = np.interp(xs, x, hh)
                    hi[gap] = np.nan
                    la_s, lo_s = np.interp(xs, x, lat), np.interp(xs, x, lon)
                    sw = np.interp(xs, x, mk.astype(float)) > 0.5
                    # wave axis from the SAR swell cells along the track
                    dg = z["dir_geo"].ravel()[gidx[k]][sel][mk]
                    if dg.size < 10:
                        continue
                    ax_wave = axial_mean(dg)
                    lam = np.nanmedian(z["wavelength"].ravel()[gidx[k]][sel][mk])
                    trk = bearing(la_s[0], lo_s[0], la_s[-1], lo_s[-1])
                    c = abs(np.cos(np.radians(((ax_wave - trk + 90) % 180) - 90)))
                    crest = (ax_wave + 90.0) % 360.0
                    offs = np.arange(-HALF_CREST, HALF_CREST + 1, CREST_STEP)
                    s0 = np.full(xs.size, np.nan)
                    for i0 in range(0, xs.size, 400):                     # chunks of 4 km
                        i1 = min(xs.size, i0 + 400)
                        la_c = np.concatenate([destination(la_s[i0:i1], lo_s[i0:i1], crest, o)[0] for o in offs])
                        lo_c = np.concatenate([destination(la_s[i0:i1], lo_s[i0:i1], crest, o)[1] for o in offs])
                        rc = inv(xyz(la_c, lo_c)[:, :2])[:, :2]
                        if not np.isfinite(rc).all(axis=1).any():
                            continue
                        r0 = int(np.nanmin(rc[:, 0])) - 2; c0 = int(np.nanmin(rc[:, 1])) - 2
                        r1 = int(np.nanmax(rc[:, 0])) + 3; c1 = int(np.nanmax(rc[:, 1])) + 3
                        r0, c0 = max(r0, 0), max(c0, 0); r1, c1 = min(r1, H), min(c1, W)
                        if r1 - r0 < 4 or c1 - c0 < 4:
                            continue
                        blk = sc.read(r0, c0, r1 - r0, c1 - c0).astype(float)
                        v = ndimage.map_coordinates(blk, [rc[:, 0] - r0, rc[:, 1] - c0], order=1, cval=np.nan)
                        v[~np.isfinite(rc).all(axis=1)] = np.nan
                        v = v.reshape(offs.size, i1 - i0)
                        s0[i0:i1] = np.nanmean(v, axis=0)
                    n_lp = int(LOWPASS / DX)
                    mod = s0 / runmean(s0, n_lp) - 1.0
                    ha = hi - runmean(hi, n_lp)
                    inc = float(np.nanmedian(inv(xyz(la_s, lo_s)[:, :2])[:, 2]))
                    lt0 = lam / max(c, 0.05)
                    T, Rs = t_vb(2 * np.pi / lam, ax_wave, heading, inc)
                    ha_bp = bandpass(ha, BAND[0] * lt0, BAND[1] * lt0)
                    eta_sar = bandpass(mod, BAND[0] * lt0, BAND[1] * lt0) / T      # velocity-bunching inversion
                    both = np.isfinite(mod) & np.isfinite(ha)
                    if both.sum() < 300:
                        continue
                    i_a, i_b = np.flatnonzero(both)[[0, -1]]
                    seg = slice(i_a, i_b + 1)
                    dkm = (xs[seg] - xs[i_a]) / 1e3
                    t_is = EPOCH + np.timedelta64(int(np.median(ts) * 1e3), "ms")
                    sw_seg = sw[seg]
                    hs_is = 4 * np.nanstd(ha_bp[seg][sw_seg]) if sw_seg.sum() > 100 else np.nan
                    hs_sar = 4 * np.nanstd(eta_sar[seg][sw_seg]) if sw_seg.sum() > 100 else np.nan
                    fig = plt.figure(figsize=(13, 9.5))
                    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.1], hspace=0.62)
                    axs = [fig.add_subplot(gs[i]) for i in range(3)]
                    fig_s, ax_s = plt.subplots(figsize=(10, 5.2))
                    axs.append(ax_s)
                    yl = np.nanpercentile(np.abs(ha_bp[seg]), 99.5) * 1.3
                    for a in axs[:2]:
                        a.set_ylim(-yl, yl)
                    band_lab = "%.0f-%.0f m along track" % (BAND[0] * lt0, BAND[1] * lt0)
                    axs[0].plot(dkm, ha_bp[seg], color="#257de0", lw=0.7,
                                label="ICESat-2 heights, band-passed %s: Hs %.2f m over the SAR swell sections" % (band_lab, hs_is))
                    axs[0].set_ylabel("height (m)")
                    lat_seg, lon_seg = la_s[seg], lo_s[seg]
                    axs[0].set_title("ICESat-2 %s UTC, beam %s   |   Sentinel-1 %s\nfrom %.3fN %.3fE (0 km) to %.3fN %.3fE (%.0f km)"
                                     % (str(t_is)[:19].replace("T", " "), gt, os.path.basename(run),
                                        lat_seg[0], lon_seg[0], lat_seg[-1], lon_seg[-1], dkm[-1]),
                                     fontsize=10, loc="left", pad=28)

                    def d2lat(d, _d=dkm, _l=lat_seg):
                        return np.interp(d, _d, _l)

                    def lat2d(l, _d=dkm, _l=lat_seg):
                        o = np.argsort(_l)
                        return np.interp(l, _l[o], _d[o])
                    axs[1].plot(dkm, eta_sar[seg], color="#c8641e", lw=0.7,
                                label="SAR height: sigma0 averaged +-%d m along the crests, modulation band-passed %s, "
                                      "/ |T_vb| = %.2f m-1: Hs %.2f m over the SAR swell sections" % (HALF_CREST, band_lab, T, hs_sar))
                    axs[1].set_ylabel("height (m)")
                    axs[1].set_xlabel("distance along the ICESat-2 beam (km)")
                    for a in axs[:2]:
                        a.legend(loc="upper left", fontsize=8, frameon=False)
                    # zoom: 8 km of the beam with the most SAR swell
                    n8 = int(8000 / DX)
                    cs = np.convolve(np.nan_to_num(sw[seg].astype(float)), np.ones(n8), "valid")
                    j0 = int(np.argmax(cs)) if cs.size else 0
                    zs = slice(j0, j0 + n8)
                    axs[2].plot(dkm[zs], ha_bp[seg][zs], color="#257de0", lw=1.2, label="ICESat-2")
                    axs[2].plot(dkm[zs], eta_sar[seg][zs], color="#c8641e", lw=1.2, label="SAR (velocity bunching)")
                    axs[2].set_ylim(-yl, yl)
                    axs[2].set_ylabel("height (m)")
                    axs[2].set_xlabel("distance along the beam (km), zoom on 8 km of swell")
                    axs[2].legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
                    for a in axs[:3]:
                        sec = a.secondary_xaxis("top", functions=(d2lat, lat2d))
                        sec.set_xlabel("latitude (deg N)", fontsize=8, color="#555555")
                        sec.tick_params(labelsize=8, colors="#555555")
                        sec.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
                    # spectra averaged over 4 km pieces of the swell section
                    idx = np.flatnonzero(sw[seg]) + i_a
                    def pieces(min_sw):
                        return [j for j in range(i_a, i_b - 400, 200)
                                if np.isfinite(ha[j:j + 400]).mean() >= 0.8 and np.isfinite(mod[j:j + 400]).mean() >= 0.8
                                and sw[j:j + 400].mean() >= min_sw]
                    js = pieces(0.5) or pieces(0.2) or pieces(0.0)
                    spec = {}
                    for key, v in (("is2", ha), ("sar", mod)):
                        acc, nacc = None, 0
                        for j in js:
                            f, Pv = spectrum(v[j:j + 400])
                            acc = Pv if acc is None else acc + Pv
                            nacc += 1
                        if acc is not None:
                            spec[key] = (f, acc / nacc, nacc)
                    if "is2" in spec and "sar" in spec:
                        f, Pi, nacc = spec["is2"]
                        _, Pm, _ = spec["sar"]
                        lamf = 1 / f
                        k_true = 2 * np.pi / (lamf * max(c, 0.05))          # waves along the SAR swell axis
                        Tk = np.array([t_vb(kk, ax_wave, heading, inc)[0] for kk in k_true])
                        Pe = Pm / np.maximum(Tk, 1e-6) ** 2                     # SAR height spectrum (velocity bunching)
                        b = (lamf >= 80) & (lamf <= 800)
                        df = f[1] - f[0]
                        bb = (lamf >= BAND[0] * lt0) & (lamf <= BAND[1] * lt0)
                        axs[3].plot(lamf[b], Pi[b], color="#257de0", lw=1.5,
                                    label="ICESat-2 heights: Hs %.2f m in the grey band" % (4 * np.sqrt(Pi[bb].sum() * df)))
                        axs[3].plot(lamf[b], Pe[b], color="#c8641e", lw=1.5,
                                    label="SAR modulation / |T_vb(k)|^2 (velocity bunching): Hs %.2f m in the grey band"
                                          % (4 * np.sqrt(Pe[bb].sum() * df)))
                        axs[3].set_yscale("log")
                        top = max(Pi[b].max(), Pe[bb].max() if bb.any() else 0)
                        axs[3].set_ylim(top * 1e-3, top * 3)
                        axs[3].text(0.99, 0.03, "%d pieces of 4 km" % nacc, transform=axs[3].transAxes, ha="right",
                                    fontsize=8, color="#555555")
                    axs[3].axvline(lt0, color="#444444", ls="--", lw=1)
                    axs[3].axvspan(BAND[0] * lt0, BAND[1] * lt0, color="#eeeeee", zorder=0)
                    axs[3].text(lt0, 1.0, " SAR swell %.0f m, along the beam %.0f m (|cos| %.2f)" % (lam, lt0, c),
                                fontsize=8, color="#444444", va="top", transform=axs[3].get_xaxis_transform())
                    axs[3].set_xscale("log")
                    axs[3].set_xlabel("along-track wavelength (m); grey: band used for the heights")
                    axs[3].set_ylabel("height spectrum (m2 per cycle/m)")
                    axs[3].invert_xaxis()                                    # larger scales on the left
                    ticks = [t for t in (80, 100, 150, 200, 300, 400, 600, 800) if 80 <= t <= 800]
                    axs[3].set_xticks(ticks)
                    axs[3].set_xticklabels([str(t) for t in ticks])
                    axs[3].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                    axs[3].set_title("ICESat-2 %s UTC, beam %s   |   Sentinel-1 %s"
                                     % (str(t_is)[:19].replace("T", " "), gt, os.path.basename(run)), fontsize=10, loc="left")
                    axs[3].legend(loc="upper left", fontsize=8, frameon=False)
                    for a in axs:
                        for sp in ("top", "right"):
                            a.spines[sp].set_visible(False)
                    fn = "%s_%s_profile.png" % (out, gt)
                    fig.savefig(fn, dpi=110, bbox_inches="tight")
                    plt.close(fig)
                    fig_s.tight_layout()
                    fig_s.savefig("%s_%s_spectrum.png" % (out, gt), dpi=130)
                    plt.close(fig_s)
                    print("written", fn, "| overlap %.1f km, SAR swell along the beam %.0f %%, lambda %.0f m, |cos| %.2f"
                          " | |T_vb| %.2f | Hs IS2 %.2f m, Hs SAR (VB) %.2f m" % (dkm[-1], 100 * swell_frac, lam, c, T, hs_is, hs_sar))


if __name__ == "__main__":
    main()
