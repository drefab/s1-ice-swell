"""Sentinel-1 IW GRDH x ICESat-2 ATL07 collocations (footprint intersection, |dt| <= DT_H).

1. ATL07 granules (CMR, umm_json, along-track GPolygons and time range with data);
2. S1 IW GRDH products (CDSE OData, non-COG names, month by month);
3. pairs whose footprints intersect and whose times differ by <= DT_H hours.

usage: python s1_is2_match.py OUTDIR [START END]  (writes atl07.json, s1.json, pairs.csv)
"""
import csv
import datetime as dt
import json
import os
import sys
import time
import urllib.parse
import urllib.request

from shapely import wkt
from shapely.geometry import Polygon, shape
from shapely.strtree import STRtree

BBOX = (-45, 60, 65, 86)          # lon min, lat min, lon max, lat max
DT_H = 2.0
OUT = sys.argv[1]
START = sys.argv[2] if len(sys.argv) > 2 else "2021-11-01"
END = sys.argv[3] if len(sys.argv) > 3 else dt.date.today().isoformat()
os.makedirs(OUT, exist_ok=True)


def get(url, headers=None, tries=6):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r), {k.lower(): v for k, v in r.headers.items()}
        except Exception as e:
            err = e
            time.sleep(5 * (a + 1))
    raise err


def t(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)


def atl07():
    path = os.path.join(OUT, "atl07.json")
    if os.path.exists(path):
        return json.load(open(path))
    base = ("https://cmr.earthdata.nasa.gov/search/granules.umm_json?short_name=ATL07&version=007"
            "&page_size=2000&bounding_box=%s&temporal=%sT00:00:00Z,%sT00:00:00Z"
            % (",".join(map(str, BBOX)), START, END))
    out, after = [], None
    while True:
        d, h = get(base, {"CMR-Search-After": after} if after else None)
        for it in d["items"]:
            u = it["umm"]
            polys = []
            for gp in u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"].get("GPolygons", []):
                pts = [(p["Longitude"], p["Latitude"]) for p in gp["Boundary"]["Points"]]
                polys.append(pts)
            link = [l["URL"] for l in u.get("RelatedUrls", []) if l["URL"].endswith(".h5")
                    and l["URL"].startswith("https") and l.get("Type") == "GET DATA"]
            out.append(dict(id=u["GranuleUR"], cid=it["meta"]["concept-id"], t0=u["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"],
                            t1=u["TemporalExtent"]["RangeDateTime"]["EndingDateTime"], polys=polys,
                            url=link[0] if link else ""))
        print("ATL07", len(out), "/", h.get("cmr-hits"), flush=True)
        after = h.get("cmr-search-after")
        if not d["items"] or not after:
            break
    json.dump(out, open(path, "w"))
    return out


def s1():
    path = os.path.join(OUT, "s1.json")
    if os.path.exists(path):
        return json.load(open(path))
    area = "POLYGON((%g %g,%g %g,%g %g,%g %g,%g %g))" % (
        BBOX[0], BBOX[1], BBOX[2], BBOX[1], BBOX[2], BBOX[3], BBOX[0], BBOX[3], BBOX[0], BBOX[1])
    out = []
    d0 = dt.date.fromisoformat(START)
    end = dt.date.fromisoformat(END)
    while d0 < end:
        d1 = min(d0 + dt.timedelta(days=7), end)
        flt = ("Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_GRDH_') and not contains(Name,'_COG') "
               "and ContentDate/Start ge %sT00:00:00.000Z and ContentDate/Start lt %sT00:00:00.000Z "
               "and OData.CSC.Intersects(area=geography'SRID=4326;%s')" % (d0, d1, area))
        skip = 0
        while True:
            url = ("https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter=%s&$top=1000&$skip=%d"
                   "&$orderby=ContentDate/Start" % (urllib.parse.quote(flt), skip))
            d, _ = get(url)
            for p in d["value"]:
                out.append(dict(name=p["Name"], t0=p["ContentDate"]["Start"], t1=p["ContentDate"]["End"],
                                fp=p["GeoFootprint"]))
            if len(d["value"]) < 1000:
                break
            skip += 1000
        print("S1", d0, len(out), flush=True)
        d0 = d1
    json.dump(out, open(path, "w"))
    return out


def main():
    a = atl07()
    s = s1()
    geoms, meta = [], []
    for g in a:
        for pts in g["polys"]:
            if len(pts) >= 4:
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                geoms.append(p)
                meta.append(g)
    tree = STRtree(geoms)
    n = 0
    with open(os.path.join(OUT, "pairs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["s1", "s1_start", "atl07", "atl07_cid", "atl07_t0", "atl07_t1", "dt_hours", "overlap_km2_approx", "s1_footprint"])
        seen = set()
        for p in s:
            fp = shape(p["fp"])
            if not fp.is_valid:
                fp = fp.buffer(0)
            ts = t(p["t0"])
            for i in tree.query(fp):
                g = meta[i]
                ta, tb = t(g["t0"]), t(g["t1"])
                dth = 0.0 if ta <= ts <= tb else min(abs((ts - ta).total_seconds()), abs((ts - tb).total_seconds())) / 3600
                if dth > DT_H or not geoms[i].intersects(fp):
                    continue
                key = (p["name"], g["id"])
                if key in seen:
                    continue
                seen.add(key)
                sign = 1 if ta > ts else -1
                ov = geoms[i].intersection(fp).area * 111.2 ** 2 * 0.35
                w.writerow([p["name"], p["t0"], g["id"], g["cid"], g["t0"], g["t1"], round(sign * dth, 2), round(ov, 1), fp.wkt])
                n += 1
    print("pairs", n, "S1 products", len(s), "ATL07 granules", len(a))


if __name__ == "__main__":
    main()
