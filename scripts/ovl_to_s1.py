"""Sentinel-1 products behind OceanVirtualLab (odl.bzh) short links.

For each link: resolve the redirect, read date / timespan / extent (EPSG:3857) and the SAR_roughness
mission filter, then query the CDSE OData catalogue for Sentinel-1 GRD products (IW and EW) that
intersect the view extent within date +/- timespan. Products sensed within the OVL window
(date +/- timespan/2) and covering the view centre are flagged as the main match.

usage: python3 ovl_to_s1.py s1list_ovl.txt out.csv
"""
import csv
import json
import math
import re
import sys
import urllib.parse as up
import urllib.request as ur
from datetime import datetime, timedelta, timezone

CAT = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def resolve(u):
    class NoRedirect(ur.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    try:
        ur.build_opener(NoRedirect).open(u, timeout=30)
    except ur.HTTPError as e:
        return e.headers.get("Location")
    return None


def merc2ll(x, y):
    return math.degrees(x / 6378137.0), math.degrees(2 * math.atan(math.exp(y / 6378137.0)) - math.pi / 2)


def span(s):
    m = re.match(r"(\d+)([hdw])", s or "1d")
    return timedelta(hours=int(m.group(1)) * {"h": 1, "d": 24, "w": 168}[m.group(2)])


def parse_date(s):
    if s.isdigit():
        return datetime.fromtimestamp(int(s) / 1000, tz=timezone.utc)
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def missions(q):
    """Enabled S1 units (A/B/C/D) of the SAR_roughness layer, from the OVL 'filter' parameter."""
    prods = q.get("products", "")
    m = re.search(r"SAR_roughness\(([^)]*)\)", prods)
    if m:
        f = re.search(r"filter=([^;]*)", m.group(1))
        filt = f.group(1) if f else ""
    else:
        names = prods.split("!")
        filts = q.get("filter", "").split("!")
        i = next((k for k, n in enumerate(names) if n == "3857_SAR_roughness"), None)
        filt = filts[i] if i is not None and i < len(filts) else ""
    on = set(re.findall(r"(?:^|,)\s*\+?\s*([A-D])(?=,|$)", filt.replace(" ", "+").replace("++", "+")))
    off = set(re.findall(r"-([A-D])(?=,|$)", filt))
    return sorted((on - off) or {"A", "B", "C", "D"})


def inside(lon, lat, ring):
    c = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1):
            c = not c
    return c


def query(t0, t1, wkt):
    flt = ("Collection/Name eq 'SENTINEL-1' and (contains(Name,'_IW_GRDH_') or contains(Name,'_EW_GRDM_')) "
           f"and ContentDate/Start gt {t0:%Y-%m-%dT%H:%M:%S.000Z} and ContentDate/Start lt {t1:%Y-%m-%dT%H:%M:%S.000Z} "
           f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt}')")
    url = CAT + "?" + up.urlencode({"$filter": flt, "$top": "200", "$orderby": "ContentDate/Start"})
    req = ur.Request(url, headers={"User-Agent": "ovl-s1-list"})
    return json.load(ur.urlopen(req, timeout=120))["value"]


rows = []
for line in open(sys.argv[1]):
    m = re.search(r"https://odl\.bzh/\S+", line)
    if not m:
        continue
    short, note = m.group(0), line[m.end():].strip()
    url = resolve(short)
    q = dict(up.parse_qsl(up.urlparse(url).query))
    date, ts = parse_date(q["date"]), span(q.get("timespan"))
    x0, y0, x1, y1 = map(float, q["extent"].split("_"))
    cx, cy = map(float, q["center"].split("_")) if "center" in q else ((x0 + x1) / 2, (y0 + y1) / 2)
    (lo0, la0), (lo1, la1), (clo, cla) = merc2ll(x0, y0), merc2ll(x1, y1), merc2ll(cx, cy)
    wkt = f"POLYGON(({lo0} {la0},{lo1} {la0},{lo1} {la1},{lo0} {la1},{lo0} {la0}))"
    units = missions(q)
    found = query(date - ts, date + ts, wkt)
    n = 0
    for p in found:
        name = p["Name"]
        if name[2] not in units:
            continue
        start = datetime.fromisoformat(p["ContentDate"]["Start"].replace("Z", "+00:00"))
        ring = p.get("GeoFootprint", {}).get("coordinates", [[[]]])[0]
        if ring and isinstance(ring[0][0], list):  # MultiPolygon
            ring = ring[0]
        centre = bool(ring) and inside(clo, cla, [tuple(c) for c in ring])
        in_win = abs(start - date) <= ts / 2
        rows.append(dict(link=short, note=note, ovl_date=f"{date:%Y-%m-%dT%H:%M}", timespan=q.get("timespan"),
                         center_lon=round(clo, 3), center_lat=round(cla, 3), product=name,
                         mode=name[4:6], sensing=f"{start:%Y-%m-%dT%H:%M:%S}", in_ovl_window=in_win,
                         covers_centre=centre, main=in_win and centre))
        n += 1
    if not n:
        rows.append(dict(link=short, note=note, ovl_date=f"{date:%Y-%m-%dT%H:%M}", timespan=q.get("timespan"),
                         center_lon=round(clo, 3), center_lat=round(cla, 3), product="", mode="", sensing="",
                         in_ovl_window=False, covers_centre=False, main=False))
    print(short, date, q.get("timespan"), units, len(found), "found,", sum(r["main"] for r in rows if r["link"] == short),
          "main", file=sys.stderr)

with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
