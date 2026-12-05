"""s1_ice_swell: detection and quantitative analysis of swell in sea ice on Sentinel-1 IW images."""
from .analysis import AnalysisConfig, SceneResult, analyze_scene, fit_attenuation, summarize
from .io import ArrayScene, GeoTiffScene, SafeScene, open_scene
from .spectral import SpectralConfig

__version__ = "0.3.0"
