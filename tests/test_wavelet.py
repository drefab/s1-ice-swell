import numpy as np
import pytest

from s1_ice_swell import AnalysisConfig, ArrayScene, SpectralConfig, analyze_scene
from s1_ice_swell.polar import project
from s1_ice_swell.synthetic import synthetic_geo, synthetic_scene
from s1_ice_swell.wavelet import WaveletConfig, fit_profile_attenuation, track_swell

SHAPE = (2048, 3072)
ACFG = AnalysisConfig(spectral=SpectralConfig(wavelength_min=200, wavelength_max=400))


def _run(cfg=None, main_dir=None, **kw):
    s, ice, truth = synthetic_scene(shape=SHAPE, **kw)
    scene = ArrayScene(s, geo_func=synthetic_geo(SHAPE))
    res = analyze_scene(scene, ACFG, ice_mask=ice, progress=False)
    return scene, res, track_swell(scene, res, cfg, ice_mask=ice, main_dir_deg=main_dir,
                                   progress=False), truth


@pytest.fixture(scope="module")
def chirp():
    return _run(wavelength=220.0, wavelength_end=370.0, direction_deg=25.0, alpha=1e-4,
                edge_col=300, seed=3)


def test_local_wavelength_and_direction(chirp):
    _, _, m, truth = chirp
    lam = truth["wavelength_map"][m.step // 2::m.step, m.step // 2::m.step][:m.mask.shape[0],
                                                                         :m.mask.shape[1]]
    assert m.mask[np.isfinite(m.snr)].mean() > 0.9
    err = (m.wavelength - lam)[m.mask] / lam[m.mask]
    assert abs(np.median(err)) < 0.01 and np.percentile(abs(err), 90) < 0.03
    assert abs(np.median(m.dir_img[m.mask]) - 25.0) < 1.0


def test_continuity_independent_of_blocks(chirp):
    scene, res, m, _ = chirp
    m2 = track_swell(scene, res, WaveletConfig(block_size=1024), main_dir_deg=m.main_dir_img,
                     progress=False)
    ok = np.isfinite(m.snr) & np.isfinite(m2.snr)
    assert np.nanmax(abs(m2.snr[ok] - m.snr[ok]) / m.snr[ok]) < 1e-3
    assert np.nanmax(abs(m2.wavelength[ok] - m.wavelength[ok])) < 0.1


def test_no_jump_at_tile_borders(chirp):
    _, _, m, _ = chirp
    j = 1024 // m.step                          # tile border between cells j-1 and j
    for a in (m.wavelength, m.amplitude):
        border = np.nanmedian(abs(a[:, j] - a[:, j - 1]))
        inside = np.nanmedian(abs(np.diff(a[:, 5:j - 5], axis=1)))
        assert border < 2 * inside


def test_profile_attenuation(chirp):
    _, _, m, truth = chirp
    f = fit_profile_attenuation(m, distance="nearest")
    assert f["ok"] and abs(f["alpha"] - truth["alpha"]) < 0.1 * truth["alpha"]
    # along the waves (25 deg oblique to the edge normal) the decay rate is alpha cos(25 deg)
    g = fit_profile_attenuation(m)
    along = truth["alpha"] * np.cos(np.radians(25.0))
    assert g["ok"] and abs(g["alpha"] - along) < 0.1 * along
    assert abs(((g["propagation_dir_img"] - 25.0) + 180) % 360 - 180) < 5   # sense resolved


def test_out_of_band_swell_rejected():
    _, _, m, _ = _run(main_dir=20.0, wavelength=520.0, edge_col=300, seed=4)
    assert m.mask.mean() < 0.005


def test_no_false_alarms():
    _, _, m, _ = _run(main_dir=20.0, modulation=0.0, edge_col=300, seed=4)
    assert m.mask.mean() < 0.01


def test_polar_stereographic():
    x, y = project(np.array([90.0, -90.0]), np.array([0.0, 0.0]), "north")
    assert abs(x[0]) < 1e-6 and abs(y[0]) < 1e-6
    pyproj = pytest.importorskip("pyproj")
    lat, lon = np.array([60.0, 75.0, 85.0]), np.array([-170.0, 20.0, 100.0])
    for hemi, epsg, sgn in (("north", 3413, 1), ("south", 3031, -1)):
        t = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
        ref = t.transform(lon, sgn * lat)
        assert np.allclose(project(sgn * lat, lon, hemi), ref, atol=1e-3)


def test_geolocation_bounded_to_image():
    """SAFE geolocation grids do not extrapolate: axes at the image corners must still work."""
    from s1_ice_swell.analysis import _enu_axes

    g = synthetic_geo(SHAPE)

    def bounded(rows, cols):
        rows, cols = np.atleast_1d(rows).astype(float), np.atleast_1d(cols).astype(float)
        la, lo, inc = g(rows, cols)
        out = (rows < 0) | (rows > SHAPE[0] - 1) | (cols < 0) | (cols > SHAPE[1] - 1)
        return np.where(out, np.nan, la), np.where(out, np.nan, lo), inc

    scene = ArrayScene(np.ones(SHAPE, np.float32), geo_func=bounded)
    centre = np.concatenate(_enu_axes(scene, SHAPE[0] / 2, SHAPE[1] / 2))
    corner = _enu_axes(scene, SHAPE[0] - 1, SHAPE[1] - 1)
    assert corner is not None
    assert np.allclose(np.concatenate(corner), centre, atol=0.05)


def test_open_ocean_skipped_with_ice_mask():
    """Tiles and wavelet blocks in open water are not processed when an ice mask is given."""
    shape = (2048, 4096)
    s, ice, _ = synthetic_scene(shape=shape, edge_col=2600, seed=6)       # water on the left
    scene = ArrayScene(s)
    acfg = AnalysisConfig(tile_size=512, min_ice_fraction=0.5,
                          spectral=SpectralConfig(wavelength_min=200, wavelength_max=400))
    res = analyze_scene(scene, acfg, ice_mask=ice, progress=False)
    water = [t for t in res.tiles if t["col"] < 2400]
    assert water and all(t["skipped"] and t["skip_reason"] == "open_water" for t in water)
    assert res.detected()
    m = track_swell(scene, res, WaveletConfig(block_size=1024), ice_mask=ice, progress=False)
    assert m.tile_grid["blocks_skipped"] >= 2                    # water-only blocks
    cols = (np.arange(m.snr.shape[1]) + 0.5) * m.step
    assert np.isnan(m.snr[:, cols < 2600]).all()                 # no open-water cells
    assert np.isfinite(m.snr[:, cols > 2900]).mean() > 0.8       # ice cells computed
