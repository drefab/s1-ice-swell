"""Extended search around OceanVirtualLab views: Sentinel-1 IW GRD products (COG) sensed within
+/- HOURS of the OVL date and intersecting a disc of RADIUS_KM around the view centre.

usage: [OVL_RADIUS_KM=100] [OVL_HOURS=12] python3 ovl_extend.py out.csv links1.txt [links2.txt ...]
A link present in several files is queried once.
"""
import csv
import json
import math
import re
import sys
import urllib.parse as up
import urllib.request as ur
from datetime import datetime, timedelta, timezone

import os
HOURS = float(os.environ.get("OVL_HOURS", 12))
RADIUS_KM = float(os.environ.get("OVL_RADIUS_KM", 200))
CAT = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def resolve(u):
    class NoRedirect(ur.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    try:
        ur.build_opener(NoRedirect).open(u, timeout=30)
    except ur.HTTPError as e:
        return e.headers.get("Location")


def merc2ll(x, y):
    return math.degrees(x / 6378137.0), math.degrees(2 * math.atan(math.exp(y / 6378137.0)) - math.pi / 2)


def parse_date(s):
    if s.isdigit():
        return datetime.fromtimestamp(int(s) / 1000, tz=timezone.utc)
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def circle(lon, lat, r_km, n=48):
    """Geodesic circle (spherical Earth) as a counter-clockwise WKT polygon."""
    R, d = 6371.0, r_km / 6371.0
    la, lo = math.radians(lat), math.radians(lon)
    pts = []
    for k in range(n):
        b = 2 * math.pi * k / n
        la2 = math.asin(math.sin(la) * math.cos(d) + math.cos(la) * math.sin(d) * math.cos(b))
        lo2 = lo + math.atan2(math.sin(b) * math.sin(d) * math.cos(la), math.cos(d) - math.sin(la) * math.sin(la2))
        pts.append((math.degrees(lo2), math.degrees(la2)))
    pts = pts[::-1]  # bearings go clockwise; reverse for counter-clockwise
    pts.append(pts[0])
    return "POLYGON((" + ",".join(f"{x:.4f} {y:.4f}" for x, y in pts) + "))"


def query(t0, t1, wkt):
    flt = ("Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_GRDH_') and contains(Name,'_COG') "
           f"and ContentDate/Start gt {t0:%Y-%m-%dT%H:%M:%S.000Z} and ContentDate/Start lt {t1:%Y-%m-%dT%H:%M:%S.000Z} "
           f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt}')")
    url = CAT + "?" + up.urlencode({"$filter": flt, "$top": "500", "$orderby": "ContentDate/Start"})
    return json.load(ur.urlopen(ur.Request(url, headers={"User-Agent": "ovl-s1-list"}), timeout=120))["value"]


def dist_km(lon1, lat1, lon2, lat2):
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    return 6371.0 * math.acos(min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)))


rows, done_links = [], set()
for fn in sys.argv[2:]:
    for line in open(fn):
        m = re.search(r"https://odl\.bzh/\S+", line)
        if not m:
            continue
        short, note = m.group(0), line[m.end():].strip()
        if short in done_links:
            continue
        done_links.add(short)
        q = dict(up.parse_qsl(up.urlparse(resolve(short)).query))
        date = parse_date(q["date"])
        if "center" in q:
            cx, cy = map(float, q["center"].split("_"))
        else:
            x0, y0, x1, y1 = map(float, q["extent"].split("_"))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        clo, cla = merc2ll(cx, cy)
        found = query(date - timedelta(hours=HOURS), date + timedelta(hours=HOURS), circle(clo, cla, RADIUS_KM))
        for p in found:
            start = datetime.fromisoformat(p["ContentDate"]["Start"].replace("Z", "+00:00"))
            ring = p.get("GeoFootprint", {}).get("coordinates", [[[]]])[0]
            if ring and isinstance(ring[0][0], list):
                ring = ring[0]
            dmin = min((dist_km(clo, cla, x, y) for x, y in ring), default=float("nan"))
            d = start.strftime("%Y%m%d")
            rows.append(dict(link=short, note=note, list=fn, ovl_date=f"{date:%Y-%m-%dT%H:%M}",
                             center_lon=round(clo, 3), center_lat=round(cla, 3), product=p["Name"],
                             sensing=f"{start:%Y-%m-%dT%H:%M:%S}",
                             dt_hours=round((start - date).total_seconds() / 3600, 1),
                             nearest_corner_km=round(dmin, 1),
                             path=f"/eodata/Sentinel-1/SAR/IW_GRDH_1S-COG/{d[:4]}/{d[4:6]}/{d[6:]}/{p['Name']}"))
        print(short, f"{date:%Y-%m-%d %H:%M}", len(found), "IW products", file=sys.stderr)

with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
