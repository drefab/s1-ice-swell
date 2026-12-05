"""KML of the cloud-free S1 IW x ICESat-2 ATL07 collocations: ICESat-2 central beam pair (~nadir ground
track) inside each S1 scene and S1 footprint, grouped by region, with both acquisition times labelled.
usage: python make_kml.py [MAX_DT_HOURS] [--labels]   (default 2 h)
Default output: plain structure (one TimeStamp per collocation folder, LineStrings and Polygons only), as
read by OceanVirtualLab; times are in the names and descriptions. --labels: Google Earth version with
per-element time stamps (ICESat-2 time on the track, S1 time on the footprint) and a time span per collocation."""
import datetime as dt, html, json, sys
LABELS = "--labels" in sys.argv
IS2_ONLY = "--is2-only" in sys.argv          # ICESat-2 tracks only (no S1 footprint), at the ICESat-2 time
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DT = float(args[0]) if args else 2.0
T = [t for t in json.load(open("cloudfree_tracks.json")) if abs(float(t["dt_hours_actual"])) <= DT]
OUT = ("icesat2_tracks_cloudfree_collocations_%gh.kml" % DT if IS2_ONLY else
       "s1_icesat2_cloudfree_collocations_%gh%s.kml" % (DT, "_GoogleEarth" if LABELS else ""))


def coords(pts):
    return " ".join("%.5f,%.5f,0" % (x, y) for x, y in pts)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


out = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
       '<name>Sentinel-1 IW x ICESat-2 ATL07 cloud-free collocations (|dt| &lt;= %g h), Nov 2021 - Dec 2026</name>' % DT,
       '<description>ICESat-2 ATL07 central beam pair (gt2l/gt2r, ~nadir reference ground track) inside each '
       'Sentinel-1 IW GRDH scene; cloud-free over ice = at least 300 ATL07 segments of sea-ice type and quality 1 '
       'and 10 km of track in the scene. Labels: S1 start time (UTC) at the scene centre, ICESat-2 time (UTC, '
       'median time of the good segments in the scene) and time difference at the track midpoint. Track colour: '
       'green |dt| &lt;= 0.5 h, yellow &lt;= 1 h, red &lt;= 2 h. Grey outline: S1 footprint.</description>']
if not LABELS:                  # same styles as the first KML
    for name, c in (("g", "ff00c800"), ("y", "ff00d7ff"), ("r", "ff2828f0")):
        out.append('<Style id="t%s"><LineStyle><color>%s</color><width>3</width></LineStyle></Style>' % (name, c))
    out.append('<Style id="fp"><LineStyle><color>b0a0a0a0</color><width>1</width></LineStyle>'
               '<PolyStyle><color>18a0a0a0</color></PolyStyle></Style>')
else:
    for name, c in (("g", "ff00c800"), ("y", "ff00d7ff"), ("r", "ff2828f0")):
        out.append('<Style id="t%s"><IconStyle><scale>0.5</scale><color>%s</color><Icon><href>'
                   'http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon></IconStyle>'
                   '<LabelStyle><color>%s</color><scale>0.8</scale></LabelStyle>'
                   '<LineStyle><color>%s</color><width>3</width></LineStyle></Style>' % (name, c, c, c))
    out.append('<Style id="fp"><IconStyle><scale>0</scale></IconStyle><LabelStyle><color>ffe0e0e0</color><scale>0.8</scale>'
               '</LabelStyle><LineStyle><color>b0a0a0a0</color><width>1</width></LineStyle>'
               '<PolyStyle><color>18a0a0a0</color></PolyStyle></Style>')
for reg in sorted({t["region"] for t in T}):
    ts = sorted([t for t in T if t["region"] == reg], key=lambda t: t["s1_start"])
    out.append("<Folder><name>%s (%d)</name>" % (html.escape(reg), len(ts)))
    for t in ts:
        d = float(t["dt_hours_actual"])
        sty = "tg" if abs(d) <= 0.5 else ("ty" if abs(d) <= 1 else "tr")
        t_s1 = dt.datetime.fromisoformat(t["s1_start"][:19])
        t_is = t_s1 + dt.timedelta(hours=d)
        sat = t["s1"].split("_")[0]
        s1_lab = "%s %s UTC" % (sat, t_s1.strftime("%Y-%m-%d %H:%M:%S"))
        is_lab = "ICESat-2 %s UTC (%+.2f h)" % (t_is.strftime("%Y-%m-%d %H:%M:%S"), d)
        desc = ("<b>Sentinel-1</b>: %s<br/>S1 start: %s UTC<br/><b>ICESat-2</b>: %s, beam %s<br/>ICESat-2 time in "
                "the scene: %s UTC<br/>time difference (ICESat-2 - S1): %+.2f h<br/>good ice segments: %s<br/>"
                "track length in scene: %s km<br/>beams with ice: %s"
                % (t["s1"], t_s1.strftime("%Y-%m-%d %H:%M:%S"), t["atl07"], t["beam"],
                   t_is.strftime("%Y-%m-%d %H:%M:%S"), d, t["n_good"], t["track_km"], t["beams_good"]))
        longest = max(t["parts"], key=len)
        mid = longest[len(longest) // 2]
        rings = t["footprint"]
        cx = sum(p[0] for p in rings[0][:-1]) / (len(rings[0]) - 1)
        cy = sum(p[1] for p in rings[0][:-1]) / (len(rings[0]) - 1)
        tracks = "".join("<LineString><tessellate>1</tessellate><coordinates>%s</coordinates></LineString>"
                         % coords(p) for p in t["parts"])
        polys = "".join("<Polygon><outerBoundaryIs><LinearRing><coordinates>%s</coordinates></LinearRing>"
                        "</outerBoundaryIs></Polygon>" % coords(r) for r in rings)
        if IS2_ONLY:        # plain structure, ICESat-2 time stamp, track only
            desc_is = ("<b>ICESat-2 ATL07</b>: %s<br/>beam shown: %s (central pair, ~nadir ground track)<br/>"
                       "ICESat-2 time: %s UTC<br/>good ice segments: %s<br/>track length in the S1 scene: %s km<br/>"
                       "beams with ice: %s<br/>collocated Sentinel-1: %s (%s UTC, %+.2f h)"
                       % (t["atl07"], t["beam"], t_is.strftime("%Y-%m-%d %H:%M:%S"), t["n_good"], t["track_km"],
                          t["beams_good"], t["s1"], t_s1.strftime("%Y-%m-%d %H:%M:%S"), d))
            out.append("<Folder><name>%s</name><TimeStamp><when>%s</when></TimeStamp>"
                       % (html.escape(is_lab), iso(t_is)))
            out.append('<Placemark><name>%s</name><description><![CDATA[%s]]></description><styleUrl>#%s</styleUrl>'
                       '<MultiGeometry>%s</MultiGeometry></Placemark>' % (html.escape(is_lab), desc_is, sty, tracks))
        elif not LABELS:    # same structure as the first KML (read by OVL)
            out.append("<Folder><name>%s | %s</name><TimeStamp><when>%s</when></TimeStamp>"
                       % (html.escape(s1_lab), html.escape(is_lab), iso(t_s1)))
            out.append('<Placemark><name>%s</name><description><![CDATA[%s]]></description><styleUrl>#%s</styleUrl>'
                       '<MultiGeometry>%s</MultiGeometry></Placemark>' % (html.escape(is_lab), desc, sty, tracks))
            out.append('<Placemark><name>%s</name><description><![CDATA[%s]]></description><styleUrl>#fp</styleUrl>'
                       '<MultiGeometry>%s</MultiGeometry></Placemark>' % (html.escape(s1_lab), desc, polys))
        else:
            out.append("<Folder><name>%s | %s</name><TimeSpan><begin>%s</begin><end>%s</end></TimeSpan>"
                       % (html.escape(s1_lab), html.escape(is_lab), iso(min(t_s1, t_is)), iso(max(t_s1, t_is))))
            out.append('<Placemark><name>%s</name><description><![CDATA[%s]]></description><styleUrl>#%s</styleUrl>'
                       '<TimeStamp><when>%s</when></TimeStamp><MultiGeometry>%s</MultiGeometry></Placemark>'
                       % (html.escape(is_lab), desc, sty, iso(t_is), tracks))
            out.append('<Placemark><name>%s</name><description><![CDATA[%s]]></description><styleUrl>#fp</styleUrl>'
                       '<TimeStamp><when>%s</when></TimeStamp><MultiGeometry>%s</MultiGeometry></Placemark>'
                       % (html.escape(s1_lab), desc, iso(t_s1), polys))
        out.append("</Folder>")
    out.append("</Folder>")
out.append("</Document></kml>")
open(OUT, "w").write("\n".join(out))
print(len(T), "collocations written to", OUT)
