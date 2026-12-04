import os

import numpy as np
import pytest

from s1_ice_swell.icemask import (IceMask, IceMaskConfig, classify, estimate_ice_mask,
                              validate_against_edge)
from s1_ice_swell.io import ArrayScene, SafeScene
from s1_ice_swell.synthetic import synthetic_ice_ocean

H, W = 300, 400


def _mock_safe(root):
    """Tiny SAFE (HV) with calibration, range noise vectors and two azimuth noise blocks."""
    from PIL import Image

    base = "s1a-iw-grd-hv-20230101t000000-20230101t000025-000001-000001-002"
    for d in ("measurement", "annotation/calibration"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    rng = np.random.default_rng(0)
    dn = rng.integers(20, 200, (H, W)).astype(np.uint16)
    dn[:5, :5] = 0
    Image.fromarray(dn).save(os.path.join(root, "measurement", base + ".tiff"))
    lines, pix = np.arange(0, H + 100, 100), np.arange(0, W + 100, 100)
    vec = lambda tag, vals: "".join(
        "<{t}Vector><line>{l}</line><pixel>{p}</pixel><{v}>{x}</{v}></{t}Vector>".format(
            t=tag, l=l, p=" ".join(map(str, pix)), v=vals[0],
            x=" ".join("%.4f" % vals[1](l, q) for q in pix)) for l in lines)
    cal = vec("calibration", ("sigmaNought", lambda l, q: 400 + 0.1 * q))
    open(os.path.join(root, "annotation/calibration/calibration-" + base + ".xml"), "w").write(
        "<calibration><calibrationVectorList>%s</calibrationVectorList></calibration>" % cal)
    rv = vec("noiseRange", ("noiseRangeLut", lambda l, q: 900 + 2.0 * q + 0.5 * l))
    az = ("<noiseAzimuthVector><swath>IW1</swath><firstAzimuthLine>0</firstAzimuthLine>"
          "<firstRangeSample>0</firstRangeSample><lastAzimuthLine>%d</lastAzimuthLine>"
          "<lastRangeSample>199</lastRangeSample><line>0 %d</line>"
          "<noiseAzimuthLut>1.0 1.4</noiseAzimuthLut></noiseAzimuthVector>"
          "<noiseAzimuthVector><swath>IW2</swath><firstAzimuthLine>0</firstAzimuthLine>"
          "<firstRangeSample>200</firstRangeSample><lastAzimuthLine>%d</lastAzimuthLine>"
          "<lastRangeSample>%d</lastRangeSample><line>0</line>"
          "<noiseAzimuthLut>0.8</noiseAzimuthLut></noiseAzimuthVector>") % (H - 1, H - 1, H - 1, W - 1)
    open(os.path.join(root, "annotation/calibration/noise-" + base + ".xml"), "w").write(
        "<noise><noiseRangeVectorList>%s</noiseRangeVectorList>"
        "<noiseAzimuthVectorList>%s</noiseAzimuthVectorList></noise>" % (
            rv.replace("noiseRangeVector>", "noiseRangeVector>"), az))
    pts = "".join("<geolocationGridPoint><line>%d</line><pixel>%d</pixel><latitude>%f</latitude>"
                  "<longitude>%f</longitude><incidenceAngle>35</incidenceAngle></geolocationGridPoint>"
                  % (l, p, 70 - l * 1e-4, -10 + p * 3e-4) for l in (0, H - 1) for p in (0, W - 1))
    open(os.path.join(root, "annotation", base + ".xml"), "w").write(
        "<product><adsHeader><missionId>S1A</missionId><productType>GRD</productType>"
        "<polarisation>HV</polarisation><mode>IW</mode><startTime>t</startTime><stopTime>t</stopTime>"
        "</adsHeader><imageAnnotation><imageInformation><rangePixelSpacing>10</rangePixelSpacing>"
        "<azimuthPixelSpacing>10</azimuthPixelSpacing><numberOfSamples>%d</numberOfSamples>"
        "<numberOfLines>%d</numberOfLines></imageInformation></imageAnnotation><geolocationGrid>"
        "<geolocationGridPointList>%s</geolocationGridPointList></geolocationGrid></product>"
        % (W, H, pts))
    return dn


def test_thermal_noise_removal(tmp_path):
    dn = _mock_safe(str(tmp_path)).astype(float)
    sc = SafeScene(str(tmp_path), "hv", denoise=True)
    got = sc.read(0, 0, H, W, allow_negative=True)
    rows, cols = np.mgrid[0:H, 0:W]
    A = 400 + 0.1 * cols
    nr = 900 + 2.0 * cols + 0.5 * rows
    naz = np.where(cols < 200, 1.0 + 0.4 * rows / (H - 1), 0.8)
    want = (dn ** 2 - nr * naz) / A ** 2
    ok = dn > 0
    assert np.allclose(got[ok], want[ok], rtol=1e-4, atol=1e-6)
    assert np.isnan(got[~ok]).all()
    assert SafeScene.polarisations(str(tmp_path)) == ["hv"]


def test_classifier_uses_cutoff_only_when_informative():
    rng = np.random.default_rng(1)
    ice = np.zeros((60, 80), bool)
    ice[:, 40:] = True
    x = np.where(ice, -24, -33) + rng.normal(0, 1.5, ice.shape)
    valid = np.ones(ice.shape, bool)
    cfg = IceMaskConfig()
    informative = np.where(ice, 60, 250) * rng.lognormal(0, 0.2, ice.shape)
    p, method, info = classify(x, informative, valid, cfg)
    assert method == "gmm-crosspol+cutoff" and ((p > 0.5) == ice).mean() > 0.97
    reversed_ = np.where(ice, 300, 200) * rng.lognormal(0, 0.2, ice.shape)   # calm water
    p, method, info = classify(x, reversed_, valid, cfg)
    assert method == "gmm-crosspol" and not info["cutoff_used"]
    assert ((p > 0.5) == ice).mean() > 0.97


def test_mask_on_synthetic_ice_ocean():
    co, xp, truth = synthetic_ice_ocean(shape=(1024, 1536))
    im = estimate_ice_mask(ArrayScene(co), ArrayScene(xp), IceMaskConfig(land_mask=False),
                           progress=False)
    from scipy import ndimage

    s = im.step
    sl = (slice(s // 2, None, s), slice(s // 2, None, s))
    tr = truth[sl][:im.mask.shape[0], :im.mask.shape[1]]
    # distance (px) of each cell centre from the true edge; the 256 px window cannot
    # resolve the edge closer than about half a window
    d = np.maximum(ndimage.distance_transform_edt(truth), ndimage.distance_transform_edt(~truth))
    far = d[sl][:im.mask.shape[0], :im.mask.shape[1]] > 128
    assert (im.mask == tr)[im.valid & far].mean() > 0.97


def test_validation_against_edge_line():
    gh, gw = 40, 60
    lat_c = np.linspace(70.0, 69.0, gh + 1)[:, None] * np.ones(gw + 1)
    lon_c = np.ones(gh + 1)[:, None] * np.linspace(-12.0, -8.0, gw + 1)
    lon_mid = 0.5 * (lon_c[0, :-1] + lon_c[0, 1:])
    mask = np.broadcast_to(lon_mid < -10.0, (gh, gw)).copy()      # ice west of 10 W
    im = IceMask(mask=mask, p_ice=mask.astype(float), crosspol_db=np.zeros((gh, gw)),
                 cutoff_az=np.zeros((gh, gw)), width_rg=np.zeros((gh, gw)),
                 cutoff=np.zeros((gh, gw)), valid=np.ones((gh, gw), bool), step=64,
                 spacing=(10, 10), shape=(gh * 64, gw * 64), config=IceMaskConfig(),
                 lat=lat_c, lon=lon_c, land=np.zeros((gh, gw), bool))
    v = validate_against_edge(im, np.array([-10.0, -10.0]), np.array([70.5, 68.5]), "right")  # southward line: west = right
    assert v["accuracy"] > 0.97
    assert v["line_to_edge_km"]["median"] < 3.0


def test_ratio_separates_windy_water_confounded_with_incidence():
    """Windy water (bright cross-pol, low ratio) at near range, ice at far range: the
    incidence-dependent mixture must not absorb the water into the ice class."""
    rng = np.random.default_rng(3)
    gh, gw = 60, 120
    inc = np.ones((gh, 1)) * np.linspace(30, 46, gw)[None, :]
    ice = inc > 40
    windy = (inc < 36) & ~ice
    calm = ~ice & ~windy
    # ocean co-pol falls with incidence faster than cross-pol (ratio slope ~0.4 dB/deg,
    # cf. 0.2-0.8 dB/deg fitted on S1A 2023-05-20)
    x = np.where(ice, -25.0, np.where(windy, -28.5 - 0.5 * (inc - 30), -37.0)) \
        + rng.normal(0, 1.2, ice.shape)
    hh_water = -12.0 - 0.9 * (inc - 30)
    co = np.where(ice, -14.0, hh_water) + rng.normal(0, 1.0, ice.shape)
    from s1_ice_swell.icemask import classify_copol

    p, info = classify_copol(x, co, inc, np.ones(ice.shape, bool), IceMaskConfig())
    assert p is not None
    assert ((p > 0.5) == ice).mean() > 0.95
    assert ((p > 0.5) & windy).mean() < 0.01                 # windy water not called ice


def test_sic_prior_suppresses_isolated_false_ice(tmp_path):
    """AMSR2-like SIC read from NetCDF (Hughes ellipsoid grid) used as a prior: confident
    SAR ice far from any passive-microwave ice is removed; ice inside the pack is kept."""
    import netCDF4

    from s1_ice_swell.icemask import apply_prior, load_sic, sic_on_grid
    from s1_ice_swell.polar import project

    # 6.25 km grid around 66 N 33 W: ice north of 66 N
    f = 1 / 298.279411123064
    e = np.sqrt(2 * f - f * f)
    x = np.arange(400e3, 800e3, 6250.0)
    y = np.arange(-2900e3, -2400e3, 6250.0)
    X, Y = np.meshgrid(x, y)
    lat_grid = np.linspace(64, 68, 400)
    _, py = project(lat_grid, np.full(400, -33.0), "north", a=6378273.0, e=e)
    sic = np.where(Y > np.interp(66.0, lat_grid, py), 100.0, 0.0).astype(np.float32)
    path = str(tmp_path / "sic.nc")
    d = netCDF4.Dataset(path, "w")
    d.createDimension("x", len(x)); d.createDimension("y", len(y))
    d.createVariable("x", "f8", ("x",))[:] = x
    d.createVariable("y", "f8", ("y",))[:] = y
    gm = d.createVariable("polar_stereographic", "S1")
    gm.semi_major_axis, gm.inverse_flattening = 6378273.0, 298.279411123064
    gm.standard_parallel, gm.straight_vertical_longitude_from_pole = 70.0, -45.0
    gm.latitude_of_projection_origin = 90.0
    z = d.createVariable("z", "f4", ("y", "x"), fill_value=np.nan)
    z.grid_mapping = "polar_stereographic"
    z[:] = sic
    d.close()

    s = load_sic(path)
    lat_c = np.linspace(67.0, 65.0, 21)[:, None] * np.ones(11)
    lon_c = np.ones(21)[:, None] * np.linspace(-34.0, -32.0, 11)
    g = sic_on_grid(s, lat_c, lon_c, radius_km=0.0)
    clat = 0.5 * (lat_c[:-1, 0] + lat_c[1:, 0])
    assert (g[clat > 66.1] > 90).all() and (g[clat < 65.9] < 10).all()
    # cells in a 100 % pixel are ice in the final mask even if the SAR says water
    from s1_ice_swell.icemask import mask_from_features

    gh, gw = g.shape
    feats = dict(xpol=np.where(np.arange(gw)[None, :] < 5, -36.0, -25.0) * np.ones((gh, 1)),
                 copol=np.full((gh, gw), -14.0), valid=np.ones((gh, gw)),
                 az=np.full((gh, gw), np.nan), rg=np.full((gh, gw), np.nan))
    feats["xpol"] = feats["xpol"] + np.random.default_rng(0).normal(0, 0.5, (gh, gw))
    im = mask_from_features(feats, IceMaskConfig(land_mask=False, min_object_km2=0.0),
                            (10.0, 10.0), (gh * 64, gw * 64), lat_c, lon_c, None, s)
    pix = sic_on_grid(s, lat_c, lon_c, radius_km=0.0, nearest=True)
    assert not (~im.mask & (pix >= 100)).any()
    assert im.gmm["forced_ice_cells"] > 0                  # dark (water-like) cells under 100 %
    # SAR says "ice" (p=0.99) everywhere; the prior keeps it only where SIC says ice
    p = apply_prior(np.full(g.shape, 0.99), 0.3, np.clip(g / 100, 0.001, 0.98), max_lr=100)
    assert (p[clat > 66.1] > 0.9).all() and (p[clat < 65.9] < 0.5).all()


def test_single_surface_scene_follows_sic(tmp_path):
    """All-ocean scene with wind-roughened water (no separable SAR classes): the fixed SAR
    thresholds would call it ice; with a SIC product at 0 % the mask must be water."""
    from s1_ice_swell.icemask import mask_from_features

    gh, gw = 20, 30
    rng = np.random.default_rng(0)
    feats = dict(xpol=-26.0 + rng.normal(0, 0.3, (gh, gw)), copol=-12.0 + rng.normal(0, 0.3, (gh, gw)),
                 valid=np.ones((gh, gw)), az=np.full((gh, gw), np.nan), rg=np.full((gh, gw), np.nan))
    lat_c = np.linspace(67.0, 66.0, gh + 1)[:, None] * np.ones(gw + 1)
    lon_c = np.ones(gh + 1)[:, None] * np.linspace(-34.0, -30.0, gw + 1)
    x = np.arange(-1000e3, 1500e3, 6250.0)
    y = np.arange(-3500e3, -1500e3, 6250.0)
    sic = dict(x=x, y=y, sic=np.zeros((len(y), len(x))), a=6378273.0,
               e=np.sqrt(2 / 298.279411123064 - (1 / 298.279411123064) ** 2),
               lat_ts=70.0, lon0=-45.0, hemi="north")
    for fallback, tag in (("vh-valley", "SIC decides"), ("legacy", "SIC decides")):
        cfg = IceMaskConfig(land_mask=False, fallback=fallback)
        no_sic = mask_from_features(feats, cfg, (10.0, 10.0), (gh * 64, gw * 64), lat_c, lon_c,
                                    None, None)
        with_sic = mask_from_features(feats, cfg, (10.0, 10.0), (gh * 64, gw * 64), lat_c, lon_c,
                                      None, sic)
        assert tag in with_sic.method_used
        assert with_sic.ice_fraction() == 0.0
        assert no_sic.ice_fraction() > 0.2      # documents the failure mode without SIC
