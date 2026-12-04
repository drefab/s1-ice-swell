import numpy as np
import pytest

from s1_ice_swell import AnalysisConfig, ArrayScene, analyze_scene
from s1_ice_swell.rays import rays_from_tiles
from s1_ice_swell.synthetic import synthetic_scene


@pytest.mark.parametrize("tile", [512, 200])
def test_small_tiles_accurate(tile):
    s, ice, t = synthetic_scene(shape=(2048, 2048), wavelength=240.0, wavelength_end=340.0,
                                direction_deg=20.0, edge_col=200, seed=1)
    res = analyze_scene(ArrayScene(s), AnalysisConfig(tile_size=tile), ice_mask=ice,
                        progress=False)
    det = res.detected()
    assert len(det) >= 0.95 * len(res.tiles)
    lam = t["wavelength_map"]
    err = [abs(d["wavelength"] / lam[int(d["row"]), int(d["col"])] - 1) for d in det]
    assert np.percentile(err, 90) < 0.03


@pytest.mark.parametrize("tile", [512, 200])
def test_small_tiles_no_false_alarms(tile):
    s, ice, _ = synthetic_scene(shape=(2048, 2048), modulation=0.0, edge_col=200, seed=2)
    res = analyze_scene(ArrayScene(s), AnalysisConfig(tile_size=tile), ice_mask=ice,
                        progress=False)
    assert len(res.detected()) <= 0.01 * len(res.tiles)


def test_direction_window_ignores_cross_swell():
    """Main swell at 20 deg; a weaker cross swell at 100 deg is ignored by the +/-30 deg window."""
    a, ice, _ = synthetic_scene(shape=(2048, 2048), direction_deg=20.0, wavelength=300.0,
                                modulation=0.3, alpha=0, seed=1)
    b, _, _ = synthetic_scene(shape=(2048, 2048), direction_deg=100.0, wavelength=250.0,
                              modulation=0.3, alpha=0, seed=7)
    s = a * b / np.median(b)
    # in the lower half, the cross swell dominates the spectrum
    s[1024:] = (a[1024:] ** 0.3) * b[1024:] / np.median(b) ** 0.3
    res = analyze_scene(ArrayScene(s), AnalysisConfig(tile_size=512), progress=False)
    dirs = np.array([t["dir_img"] for t in res.detected()])
    assert abs(res.median_axis_img - 20) < 5 or abs(res.median_axis_img - 100) < 5
    centre = res.median_axis_img
    assert np.all(np.abs((dirs - centre + 90) % 180 - 90) <= 30.5)


def test_rays_recover_attenuation():
    s, ice, t = synthetic_scene(shape=(2048, 4096), direction_deg=0.0, alpha=1e-4,
                                edge_col=200, seed=3)
    res = analyze_scene(ArrayScene(s), AnalysisConfig(tile_size=200), ice_mask=ice,
                        progress=False)
    rays = [r for r in rays_from_tiles(res, 0.0, spacing_km=5.0) if r["ok"]]
    assert len(rays) >= 3
    a = np.array([r["alpha"] for r in rays])
    assert abs(np.median(a) - 1e-4) < 0.2e-4


def test_attenuation_excludes_mixed_edge_tiles():
    """Edge tiles mixing open water and ice (diluted modulation) are left out of the fit."""
    from s1_ice_swell.analysis import AnalysisConfig, SceneResult, attenuation_tiles, fit_attenuation

    rng = np.random.default_rng(0)
    alpha, tiles = 1e-4, []
    for k, d in enumerate(np.arange(500.0, 40000.0, 1000.0)):
        frac = min(1.0, 0.3 + d / 12000.0)           # partly open water within ~8 km of the edge
        E = frac * np.exp(-alpha * d) * rng.lognormal(0, 0.05)   # water part has no swell
        tiles.append(dict(tile_id=k, detected=True, wave_energy=E, ice_fraction=frac,
                          ice_edge_distance_m=d, dir_img=20.0, x_km=d / 1e3, y_km=0.0,
                          azimuth_cutoff_m=60.0 + 20 * np.exp(-alpha * d)))
    res = SceneResult(tiles=tiles, overview=None, overview_factor=16, spacing=(10, 10),
                      shape=(4000, 4000), config=AnalysisConfig(), spectra={})
    kept, excl = attenuation_tiles(res)
    assert excl["mixed_ice_water"] == sum(t["ice_fraction"] < 0.99 for t in tiles) > 0
    biased = fit_attenuation(res, min_ice_fraction=0)["alpha"]
    clean = fit_attenuation(res)["alpha"]
    assert abs(clean - alpha) < 0.05 * alpha < abs(biased - alpha)
    # the opt-in cut-off filter keeps the low-cut-off (far, weak) tiles only
    kept_c, _ = attenuation_tiles(res, cutoff_quantile=0.5)
    assert min(t["ice_edge_distance_m"] for t in kept_c) > 15000


def test_upwave_distance_ignores_lee_side_water():
    """Ice between open ocean (east) and a polynya (west): for waves travelling west, the
    distance into the ice is measured from the eastern edge, not from the nearer polynya."""
    from s1_ice_swell.analysis import upwave_distance

    m = np.ones((40, 100), bool)          # 100 m cells (scene 400 x 1000 px at 10 m)
    m[:, 80:] = False                     # open ocean east
    m[:, :20] = False                     # polynya west
    d_west = upwave_distance(m, (400, 1000), (10.0, 10.0), prop_dir_img=180.0)   # towards -col
    d_east = upwave_distance(m, (400, 1000), (10.0, 10.0), prop_dir_img=0.0)
    assert np.allclose(d_west[20, 79], 50, atol=60) and np.allclose(d_west[20, 25], 5450, atol=60)
    assert np.allclose(d_east[20, 25], 550, atol=60)          # from the polynya side
    assert (d_west[:, 80:] == 0).all()
    m2 = np.ones((40, 100), bool); m2[:, :20] = False         # no water upwave of westward waves
    assert np.isnan(upwave_distance(m2, (400, 1000), (10.0, 10.0), 180.0)[20, 50])
