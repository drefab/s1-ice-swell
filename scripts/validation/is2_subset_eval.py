"""Harmony ATL07 subsets for the granules of pairs.csv, then per pair: ATL07 segments that are
not cloud (height_segment_type >= 1, quality 1) inside the S1 footprint, track length and time.

usage: python is2_subset_eval.py MATCH_DIR [NPAR]   (writes MATCH_DIR/subsets/*.h5, pairs_eval.csv)
"""
import csv, datetime as dt, os, subprocess, sys, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import h5py, numpy as np
from shapely import wkt
from shapely import vectorized

D = sys.argv[1]; NPAR = int(sys.argv[2]) if len(sys.argv) > 2 else 4
COL = "C3564876395-NSIDC_CPRD"
SUB = os.path.join(D, "subsets"); os.makedirs(SUB, exist_ok=True)
BEAMS = ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r")
VARS = ",".join("%s/sea_ice_segments/%s" % (b, v) for b in BEAMS for v in
                ("latitude", "longitude", "delta_time", "heights/height_segment_type", "heights/height_segment_quality"))
EPOCH = dt.datetime(2018, 1, 1)
rows = list(csv.DictReader(open(os.path.join(D, "pairs.csv"))))
gran = {}
for r in rows:
    g = gran.setdefault(r["atl07"], dict(cid=r["atl07_cid"], b=[180, 90, -180, -90]))
    x0, y0, x1, y1 = wkt.loads(r["s1_footprint"]).bounds
    b = g["b"]; g["b"] = [min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)]


def fetch(item):
    gid, g = item
    out = os.path.join(SUB, gid)
    if os.path.exists(out) or os.path.exists(out + ".empty"):
        return
    x0, y0, x1, y1 = g["b"]
    url = ("https://harmony.earthdata.nasa.gov/%s/ogc-api-coverages/1.0.0/collections/parameter_vars/coverage/rangeset"
           "?granuleId=%s&subset=lat(%.3f:%.3f)&subset=lon(%.3f:%.3f)&variable=%s&forceAsync=false"
           % (COL, g["cid"], y0, y1, x0, x1, urllib.parse.quote(VARS, safe="")))
    for attempt in range(3):
        r = subprocess.run(["curl", "-s", "-n", "-L", "-c", os.path.expanduser("~/.urs_cookies"), "-b",
                            os.path.expanduser("~/.urs_cookies"), "--max-time", "900", "-o", out + ".part", "-w",
                            "%{http_code} %{content_type}", url], capture_output=True, text=True)
        code = r.stdout.strip()
        if code.startswith("200") and "hdf5" in code:
            os.replace(out + ".part", out); return
        if code.startswith("200") or "No matching granules" in open(out + ".part", errors="ignore").read(2000):
            pass
        msg = open(out + ".part", errors="ignore").read(300) if os.path.exists(out + ".part") else ""
        if "no data" in msg.lower() or "outside" in msg.lower() or "empty" in msg.lower():
            open(out + ".empty", "w").write(msg); os.remove(out + ".part"); return
    open(out + ".empty", "w").write(code + " " + (msg if 'msg' in dir() else ""))
    if os.path.exists(out + ".part"):
        os.remove(out + ".part")
    print("FAILED", gid, code, flush=True)


items = sorted(gran.items())
with ThreadPoolExecutor(NPAR) as ex:
    for i, _ in enumerate(ex.map(fetch, items)):
        if i % 50 == 0:
            print("subsets", i, "/", len(items), flush=True)

with open(os.path.join(D, "pairs_eval.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["s1", "s1_start", "atl07", "n_good", "n_cloud", "track_km", "beams_good", "dt_hours_actual",
                "lat", "lon"])
    for r in rows:
        f = os.path.join(SUB, r["atl07"])
        if not os.path.exists(f):
            continue
        fp = wkt.loads(r["s1_footprint"])
        ts = dt.datetime.fromisoformat(r["s1_start"].replace("Z", "")).replace(tzinfo=None)
        ng = nc = 0; km = 0.0; bg = []; times = []; la_all = []; lo_all = []
        try:
            h = h5py.File(f, "r")
        except Exception:
            continue
        with h:
            for b in BEAMS:
                if b + "/sea_ice_segments/latitude" not in h:
                    continue
                s = h[b + "/sea_ice_segments"]
                la, lo = s["latitude"][:], s["longitude"][:]
                inside = vectorized.contains(fp, lo, la)
                if not inside.any():
                    continue
                typ = s["heights/height_segment_type"][:][inside]; q = s["heights/height_segment_quality"][:][inside]
                good = (typ >= 1) & (q == 1)
                ng += int(good.sum()); nc += int((typ == 0).sum())
                if good.sum() > 10:
                    bg.append(b)
                    li, oi = la[inside][good], lo[inside][good]
                    km = max(km, float(np.hypot(np.ptp(li) * 111.2, np.ptp(oi) * 111.2 * np.cos(np.radians(li.mean())))))
                    times.append(float(np.median(s["delta_time"][:][inside][good])))
                    la_all.append(li.mean()); lo_all.append(oi.mean())
        if ng == 0 or not times:
            w.writerow([r["s1"], r["s1_start"], r["atl07"], 0, nc, 0, "", r["dt_hours"], "", ""]); continue
        tis = EPOCH + dt.timedelta(seconds=float(np.median(times)))
        w.writerow([r["s1"], r["s1_start"], r["atl07"], ng, nc, round(km, 1), " ".join(bg),
                    round((tis - ts).total_seconds() / 3600, 2), round(float(np.mean(la_all)), 3),
                    round(float(np.mean(lo_all)), 3)])
print("EVAL DONE")
