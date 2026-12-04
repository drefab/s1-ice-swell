import numpy as np
import pytest

from s1_ice_swell import ArrayScene, analyze_scene, fit_attenuation, summarize
from s1_ice_swell.synthetic import synthetic_scene

SHAPE = (2048, 4096)  # 2 x 4 tiles of 1024 px


@pytest.fixture(scope="module")
def waves():
    s, ice, truth = synthetic_scene(shape=SHAPE, wavelength=260.0, direction_deg=35.0,
                                    alpha=1.5e-4, edge_col=300, seed=11)
    return analyze_scene(ArrayScene(s), ice_mask=ice, progress=False), truth


def test_detects_every_tile(waves):
    res, _ = waves
    assert len(res.detected()) == len(res.tiles) == 8


def test_wavelength_and_direction(waves):
    res, truth = waves
    s = summarize(res)
    assert abs(s["wavelength"]["median"] - truth["wavelength"]) < 0.05 * truth["wavelength"]
    d = (s["mean_dir_img_axial"] - truth["dir_img_axial"] + 90) % 180 - 90
    assert abs(d) < 3.0


def test_attenuation(waves):
    res, truth = waves
    # the synthetic decay is defined from the (straight) ice edge: nearest-water distance
    fit = fit_attenuation(res, distance="nearest")
    assert fit["ok"]
    assert fit["alpha_lo"] <= truth["alpha"] * 1.25 and fit["alpha_hi"] >= truth["alpha"] * 0.75
    assert abs(fit["alpha"] - truth["alpha"]) < 0.3 * truth["alpha"]


def test_no_false_alarms_without_waves():
    s, ice, _ = synthetic_scene(shape=SHAPE, modulation=0.0, edge_col=300, seed=5)
    res = analyze_scene(ArrayScene(s), ice_mask=ice, progress=False)
    assert len(res.detected()) == 0


def test_nodata_tiles_are_skipped():
    s, _, _ = synthetic_scene(shape=SHAPE, seed=2)
    s[:, :1100] = np.nan
    res = analyze_scene(ArrayScene(s), progress=False)
    assert sum(t["skipped"] for t in res.tiles) == 2
