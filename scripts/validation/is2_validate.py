"""ICESat-2 ATL07 vs Sentinel-1 IW swell (s1_ice_swell run): wavelength and wave height along the beams.

For each beam crossing the swell grid of the run (and of system2/), in WIN-long windows (step WIN/2):
* ICESat-2: sea-ice heights (type >= 1, quality 1) resampled to DX, quadratic detrend, Hann window;
  along-track spectrum; if the SAR sees swell in the window, the expected along-track wavelength is
  lambda_SAR / |cos(theta)| (theta: angle between track and wave axis). ICESat-2 peak searched within
  a factor BAND of it; Hs_IS2 = 4 sqrt(energy within +-25 % in wavenumber around the ICESat-2 peak);
  peak_ratio = spectral level in that band / level in the neighbouring bands.
* SAR: swell fraction, median wavelength, axial mean direction, mean modulation energy E (cells of the
  window, non-swell cells counting 0) per system; Hs_SAR = 4 sqrt(E) / |T|, T = tilt + velocity
  bunching (deep-water dispersion), with the incidence of the nearest tile, the platform heading, R/V
  from the incidence, and the incidence slope of the ice backscatter of the scene (ice tiles).

usage: python is2_validate.py RUN_DIR ATL07.h5 OUT_PREFIX
"""
import csv
import json
import os
import sys

import h5py
import numpy as np
from scipy.spatial import cKDTree

DX, WIN, BAND = 10.0, 4000.0, 1.6
R_E, H_SAT, V_SAT, G = 6371e3, 693e3, 7600.0, 9.81
EPOCH = np.datetime64("2018-01-01T00:00:00")


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * R_E


def bearing(lat1, lon1, lat2, lon2):
    la1, la2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(la2),
                                 np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(dl))) % 360


def axial_mean(deg):
    d = deg[np.isfinite(deg)]
    if d.size == 0:
        return np.nan
    a = np.radians(2 * d)
    return (np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180


class System:
    def __init__(self, d):
        z = np.load(os.path.join(d, "swell_maps.npz"))
        self.m = {k: z[k] for k in ("lat", "lon", "wavelength", "dir_geo", "energy", "mask")}
        ok = np.isfinite(self.m["lat"]) & np.isfinite(self.m["lon"])
        self.idx = np.flatnonzero(ok.ravel())
        self.tree = cKDTree(xyz(self.m["lat"].ravel()[self.idx], self.m["lon"].ravel()[self.idx]))

    def sample(self, lat, lon):
        dist, k = self.tree.query(xyz(lat, lon))
        f = self.idx[k]
        inside = dist < 250
        out = {key: np.where(inside, self.m[key].ravel()[f].astype(float), np.nan)
               for key in ("wavelength", "dir_geo", "energy", "mask")}
        out["inside"] = inside
        return out


def scene_geometry(run):
    tiles = list(csv.DictReader(open(os.path.join(run, "tiles.csv"))))
    tl = np.array([[float(t["lat"]), float(t["lon"]), float(t["incidence"] or np.nan),
                    float(t["sigma0_db"] or np.nan), float(t.get("ice_fraction") or np.nan)] for t in tiles])
    ice = (tl[:, 4] > 0.95) & np.isfinite(tl[:, 2]) & np.isfinite(tl[:, 3])
    slope = np.polyfit(tl[ice, 2], tl[ice, 3], 1)[0] if ice.sum() > 20 else -0.3       # dB / deg
    s = json.load(open(os.path.join(run, "summary.json")))
    meta = s.get("meta", {})
    head = meta.get("platform_heading", meta.get("heading"))
    if head is None:
        import glob
        import netCDF4
        nc = glob.glob(os.path.join(run, "*_swell.nc"))
        head = float(netCDF4.Dataset(nc[0]).getncattr("platform_heading")) if nc else np.nan
    return cKDTree(xyz(tl[:, 0], tl[:, 1])), tl[:, 2], float(slope), float(head)


def mtf(k, phi_rg, inc_deg, slope_db_deg):
    """|T| tilt + velocity bunching; phi_rg: angle between wave axis and range direction."""
    th = np.radians(inc_deg)
    look = np.arcsin(R_E * np.sin(th) / (R_E + H_SAT))
    R = (R_E + H_SAT) * np.cos(look) - np.sqrt(R_E ** 2 - ((R_E + H_SAT) * np.sin(look)) ** 2)
    kl, kx, w = k * np.cos(phi_rg), k * np.sin(phi_rg), np.sqrt(G * k)
    D = abs(slope_db_deg) * 57.296 / 4.343
    T = 1j * kl * D - (R / V_SAT) * w * kx * ((kl / k) * np.sin(th) + 1j * np.cos(th))
    return abs(T)


def main():
    run, h5f, out = sys.argv[1:4]
    systems = [("sys1", System(run))]
    if os.path.exists(os.path.join(run, "system2", "swell_maps.npz")):
        systems.append(("sys2", System(os.path.join(run, "system2"))))
    ttree, tinc, slope, head = scene_geometry(run)
    rng_dir = (head + 90.0) % 360.0                                   # right-looking
    rows, profiles = [], {}
    name = os.path.basename(run.rstrip("/"))
    with h5py.File(h5f, "r") as h5:
        for gt in ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r"):
            if gt + "/sea_ice_segments" not in h5:
                continue
            s = h5[gt + "/sea_ice_segments"]
            lat, lon, x = s["latitude"][:], s["longitude"][:], s["seg_dist_x"][:]
            hh = s["heights/height_segment_height"][:]
            good = ((s["heights/height_segment_quality"][:] == 1) & (s["heights/height_segment_type"][:] >= 1)
                    & (np.abs(hh) < 10))
            t_s = s["delta_time"][:]
            sv0 = systems[0][1].sample(lat, lon)
            sel = sv0["inside"] & good
            if sel.sum() < 300:
                continue
            lat, lon, x, hh, t_s = lat[sel], lon[sel], x[sel], hh[sel], t_s[sel]
            sv = [(lab, sy.sample(lat, lon)) for lab, sy in systems]
            xs = np.arange(x.min(), x.max(), DX)
            hi = np.interp(xs, x, hh)
            gap = np.interp(xs, x, np.diff(np.r_[x, x[-1]])) > 100
            profiles[gt] = dict(x=x, h=hh, lat=lat, lon=lon,
                                **{lab + "_mask": v["mask"] for lab, v in sv},
                                **{lab + "_energy": v["energy"] for lab, v in sv})
            w0 = xs[0]
            while w0 + WIN <= xs[-1]:
                ws = (xs >= w0) & (xs < w0 + WIN)
                xm = (x >= w0) & (x < w0 + WIN)
                if gap[ws].mean() < 0.2 and ws.sum() > 300 and xm.sum() > 50:
                    seg = hi[ws] - np.polyval(np.polyfit(xs[ws], hi[ws], 2), xs[ws])
                    n = seg.size
                    win = np.hanning(n)
                    F = np.fft.rfft(seg * win)
                    P = 2 * np.abs(F) ** 2 * DX / (win ** 2).sum()      # one-sided variance density (m2 per cycle/m)
                    f = np.fft.rfftfreq(n, DX)
                    la, lo = lat[xm], lon[xm]
                    trk = bearing(la[0], lo[0], la[-1], lo[-1])
                    tl = ttree.query(xyz([la.mean()], [lo.mean()]))[1][0]
                    row = dict(scene=name, beam=gt, x0_km=round(w0 / 1e3, 2), lat=round(float(la.mean()), 4),
                               lon=round(float(lo.mean()), 4), track=round(float(trk), 1),
                               time_is2=str(EPOCH + np.timedelta64(int(np.median(t_s[xm]) * 1e3), "ms")),
                               incidence=round(float(tinc[tl]), 2), h_std_total=round(float(np.std(seg)), 3))
                    for lab, v in sv:
                        msk = v["mask"][xm] > 0
                        row[lab + "_frac"] = round(float(np.nanmean(msk)), 2)
                        E = float(np.nanmean(np.clip(np.nan_to_num(v["energy"][xm]), 0, None)))
                        if msk.sum() < 5:
                            continue
                        lam = float(np.nanmedian(v["wavelength"][xm][msk]))
                        ax = axial_mean(v["dir_geo"][xm][msk])
                        c = abs(np.cos(np.radians(((ax - trk + 90) % 180) - 90)))
                        k = 2 * np.pi / lam
                        T = mtf(k, np.radians(ax - rng_dir), row["incidence"], slope)
                        row.update({lab + "_lambda": round(lam, 1), lab + "_axis": round(ax, 1),
                                    lab + "_cos": round(c, 2), lab + "_E": round(E, 5),
                                    lab + "_Hs_sar": round(4 * np.sqrt(E) / T, 3)})
                        if c < 0.3:
                            continue
                        lt = lam / c
                        row[lab + "_lambda_track_sar"] = round(lt, 1)
                        with np.errstate(divide="ignore"):
                            lam_f = np.where(f > 0, 1 / np.maximum(f, 1e-12), np.inf)
                        srch = (lam_f >= lt / BAND) & (lam_f <= lt * BAND)
                        if srch.sum() < 2:
                            continue
                        ipk = np.flatnonzero(srch)[np.argmax(P[srch])]
                        fp = f[ipk]
                        band = (f >= fp / 1.25) & (f <= fp * 1.25)
                        neigh = ((f >= fp / 2.0) & (f < fp / 1.25)) | ((f > fp * 1.25) & (f <= fp * 2.0))
                        df = f[1] - f[0]
                        Eb = P[band].sum() * df
                        row.update({lab + "_lambda_track_is2": round(1 / fp, 1),
                                    lab + "_Hs_is2": round(4 * np.sqrt(Eb), 3),
                                    lab + "_peak_ratio": round(float(P[band].mean() / max(P[neigh].mean(), 1e-12)), 2)})
                    rows.append(row)
                w0 += WIN / 2
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out + "_profiles.npz", **{"%s_%s" % (gt, k): v for gt, p in profiles.items() for k, v in p.items()})
    print(name, os.path.basename(h5f)[:33], "beams", sorted(profiles), "windows", len(rows),
          "with SAR swell (sys1 frac>=0.3):", sum(1 for r in rows if r.get("sys1_frac", 0) >= 0.3),
          "| ice backscatter slope %.2f dB/deg, heading %.1f" % (slope, head))


if __name__ == "__main__":
    main()
