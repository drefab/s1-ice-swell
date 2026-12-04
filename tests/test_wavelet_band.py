"""Wavelet bank band around the tile peak wavelengths (cli.wavelet_band)."""
from s1_ice_swell.cli import wavelet_band


def tiles(lams, energies=None):
    return [dict(wavelength=l, wave_energy=1.0 if energies is None else e)
            for l, e in zip(lams, energies or lams)]


def test_band_around_short_swell():
    lo, hi = wavelet_band(tiles([140, 150, 145, 160, 155]), 100, 400, 1.25)
    assert 100 <= lo <= 140 / 1.2 and 160 * 1.2 <= hi <= 220


def test_low_energy_outlier_ignored():
    lo, hi = wavelet_band(tiles([140, 150, 350], [10, 10, 0.1]), 100, 400, 1.25)
    assert hi < 250


def test_minimum_width_at_bound():
    lo, hi = wavelet_band(tiles([390, 395, 398]), 200, 400, 1.25)
    assert hi == 400 and hi / lo >= 2 ** 0.5 - 1e-6


def test_disabled_or_empty():
    assert wavelet_band([], 100, 400, 1.25) == (100, 400)
    assert wavelet_band(tiles([300]), 200, 400, 1.0) == (200, 400)
