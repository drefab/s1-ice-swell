# s1-ice-swell

Detection, tracking and attenuation of **swell penetrating sea ice** on Sentinel-1
Interferometric Wide swath (IW) GRD images.

For each scene the processor:

1. builds a **sea-ice mask** from the SAR (cross-pol + cross/co-pol ratio) with a
   passive-microwave (AMSR2) concentration used as a prior or a safeguard;
2. detects the swell **spectral peak on regular tiles** (5 km by default in batch use);
3. finds up to **two distinct swell systems** in the scene;
4. follows each system **continuously at sub-tile scale** with a bank of Morlet wavelets
   (160 m grid): local wavelength, direction, modulation amplitude and SNR;
5. fits the **energy attenuation** into the ice, scene-wide and along parallel rays in the
   propagation direction;
6. writes control plots, tables and one **CF/ACDD NetCDF-4 file per swell system**.

Products can be read from a local `.SAFE` folder, from the `/eodata` mount of a Copernicus
cloud machine, or **directly from the CDSE S3 bucket** (`s1_ice_swell.s3`).

---

## 1. Input

* Sentinel-1 IW GRDH product (`.SAFE`, standard or COG), dual polarisation (HH+HV or VV+VH).
  sigma0 is calibrated with the product LUT; geolocation and incidence come from the
  annotation grid; the cross-pol channel is thermal-noise corrected for the ice mask.
* Optionally a daily **AMSR2 ASI sea-ice concentration** (University of Bremen, 6.25 km,
  `asi-AMSR2-n6250-YYYYMMDD-v5.4.nc`) or any polar-stereographic SIC NetCDF.
* Also accepted: a sigma0 GeoTIFF or a `.npy` array (no ice mask from SAR then).

## 2. Ice mask (`icemask.py`)

Features are computed on sliding windows (2.56 km, every 640 m): noise-corrected
cross-pol (VH/HV, dB), co-pol (HH/VV, dB) and their ratio, plus incidence. Land is removed
(Natural Earth via cartopy).

**SAR classification.** A 3-class Gaussian mixture is fitted in (cross-pol, ratio), with
class means varying linearly with incidence for the water classes (ocean co-pol falls
steeply with incidence) and constant for the ice class.

* The **main ice class** is the highest-ratio class among those clearly brighter in
  cross-pol than the darkest one, and it must have
  * a cross-pol mean ≥ **−28 dB** — a class at the noise floor is low-wind water whose ratio
    is inflated by the noise (ice classes of 45 validation scenes: −26.9 to −17.6 dB);
  * a ratio ≥ **−13.5 dB** (ice classes: −12.4 to −8.2 dB; lower = wind-roughened water).
* **Other classes are ice too** if their ratio ≥ **−12 dB** and cross-pol ≥ **−24.5 dB**:
  several ice types can form separate classes (e.g. ratio −8.8 and −10.1 dB, both ice),
  while open water near the noise floor can reach a ratio of −11 dB with a dark cross-pol.

**Passive-microwave prior.** Where a SAR ice class exists, the AMSR2 concentration
replaces the mixture's scene-wide class weights by Bayes' rule (the SAR likelihood ratio is
capped at 100). Pixels at 100 % SIC are always ice.

**Fallback when the SAR gives no ice class** (`fallback="vh-valley"`):

* the cross-pol is thresholded at the **valley of the scene histogram** (Otsu, bounded to
  −28…−20 dB), with a ratio > −15 dB; e.g. a scene with an ice edge where cross-pol drops
  from −22 to −26 dB gets a threshold of −25.3 dB;
* **consistency check**: if less than 50 % of that SAR "ice" lies in AMSR2 ice (pixel
  SIC ≥ 15 %), the SAR does not separate ice from water (e.g. strong-wind water as bright as
  the ice) and **AMSR2 decides**: raw SIC median-filtered (3×3 pixels), bilinear,
  ice where SIC ≥ 30 % (and ratio > −15 dB); coastal cells take the nearest offshore value;
* otherwise the SAR threshold decides and AMSR2 only removes "ice" farther than 25 km from
  any AMSR2 ice.

**Coasts (land spillover of the radiometer).** No AMSR2 information is used within 6 km of
the Natural Earth coastline, and AMSR2 pixels within 6 km of the radiometer's own
coastline are dropped as well (the two coastlines differ).

The figure `ice_mask.png` shows the features, the SIC prior, P(ice), the mask and the
feature space with the class means.

## 3. Spectral tile analysis (`analysis.py`, `spectral.py`)

* Tiles of `--tile` pixels (1024 = 10 km, 512 = 5 km). Tiles with < 50 % ice (with a
  mask), land or no data are skipped.
* **Normalisation**: bright targets clipped; relative modulation `I/<I>_local − 1`
  (Gaussian local mean removes floe/lead brightness and incidence trends).
* **Spectrum** normalised to the modulation variance: Welch (tiles ≥ 1024 px) or 2-D sine
  multitaper 3×3 (smaller tiles; no false alarms in wave-free synthetic scenes).
* **Detection**: ratio of the spectrum to an isotropic ring-median background in the swell
  band (`--lmin/--lmax`, **100–500 m** in batch use) ≥ 3, compact peak, not a radial streak
  (ice edges, leads and ridges). A first pass finds the median wave axis; the second pass
  searches only within **±30°** of it.
* Per tile: peak wavelength, direction (image and geographic, mod 180°), spreads, modulation
  energy and amplitude, peak ratio, azimuth cut-off (GRD geometry).

## 4. Several swell systems

The mean normalised spectrum of all analysed tiles is searched for a second peak outside
±30° of the dominant axis. The tiles are re-analysed (stored spectra, no re-reading) in a
band around that wavelength and window. The second system is **kept only if**

* it is **distinct**: axis ≥ **45°** from the first **or** median wavelength differing by
  ≥ **20 %** (else it is the same swell, refracted or spread across the window);
* and **significant**: ≥ 20 detected tiles, ≥ 10 % of the analysed tiles and a total wave
  energy ≥ 5 % of the dominant system.

Each kept system gets its own wavelet tracking, attenuation, rays, plots and NetCDF
(`system2/`). Example: a short 206 m swell from the east (system 1) and a long 425 m swell
from the south propagating farther into the ice (system 2, 10 600 km²).
`--max-systems 1` keeps the dominant system only.

## 5. Wavelet tracking (`wavelet.py`)

One fixed bank of analytic 2-D Morlet wavelets per system, log-spaced (6 per octave) over a
band **limited around the tile peak wavelengths** (energy-weighted 10–90 % range widened by
1.25, `--wl-band-margin`) and spaced 10° over the system axis ±30°.

* Envelope std = `--wl-envelope` × wavelength (**2 in batch use**: narrower bandwidth, so
  the swell SNR over speckle is ~2–4× higher than with 1 and the field much more continuous
  — coverage ×3 on a test scene — at ~2.5 wavelengths resolution); energies smoothed over
  1.5 wavelengths.
* Noise normalisation interpolated between tile centres: no seams at tile/block borders.
* Output grid (160 m): local wavelength and direction (parabolic refinement), energy,
  amplitude `sqrt(2E)`, SNR.
* **Swell mask**: SNR ≥ 4, wavelength in the band, radially peaked response (rejects edges,
  leads, ridges), patch ≥ 6 cells.

## 6. Attenuation (`analysis.py`, `rays.py`)

Robust Theil–Sen fit of `ln E = ln E0 − α x`, where x is the distance into the ice (with a
mask) or along the wave axis (the decay also resolves the 180° ambiguity):

* from the tiles (edge tiles < 99 % ice excluded) and from the wavelet maps (cells within
  1 km of the edge excluded; 500 m bins);
* **along parallel rays** in the propagation direction (5 km apart): α, 95 % CI,
  e-folding distance, Spearman ρ, end points.

## 7. Outputs

Per scene folder (`system2/` for a second system):

| file | content |
|---|---|
| `overview.png`, `swell_{amplitude,wavelength,direction,snr}.png` | quick-look with tile bars; wavelet fields (`--plot-scale 2` = twice the resolution) |
| `ice_mask.png`, `maps.png`, `spectra.png`, `crests_tile*.png` | ice mask; tile parameter maps; strongest tile spectra; band-passed crests |
| `attenuation*.png`, `rays_map.png`, `rays_profiles.png` | attenuation fits |
| `summary.json` | scene statistics, ice-mask method and classes, systems found (`systems`, with `retained`, `distinct`) |
| `tiles.csv`, `tiles.geojson`, `rays.csv` | per-tile and per-ray results |
| `swell_maps.npz`, `ice_mask.npz`, `quicklook.npz` | gridded fields (for `replot` and the NetCDF) |
| `<product>_swell.nc` (`_swell_sys2.nc`) | NetCDF-4 product, see [docs/netcdf_product.md](docs/netcdf_product.md) |

The NetCDF holds the swell maps (with lat/lon and cell bounds), tile results, rays with
binned profiles, scene-level results and the SAR quick-look (`--overview-factor 8` =
80 m). The processing parameters actually used are global attributes. A typical file is
20–60 MB. (The tables in `docs/netcdf_product.md` quote the original 200–400 m / ±20°
example settings.)

## 8. Installation

```bash
pip install .            # numpy, scipy, matplotlib, rasterio, netCDF4
pip install .[s3,maps]   # + boto3 (CDSE S3 access) and cartopy (land, coastlines)
pip install h5py shapely  # for scripts/validation (ICESat-2 ATL07)
pytest tests/            # 33 tests on synthetic scenes (~3 min)
```

## 9. Usage

Single scene (settings used for the reprocessing):

```bash
python -m s1_ice_swell S1A_IW_GRDH_1SDH_....SAFE -o out/ \
    --tile 512 --lmin 100 --lmax 500 --wavelet --wl-envelope 2 \
    --ice-mask auto-xpol --sic asi-AMSR2-n6250-YYYYMMDD-v5.4.nc \
    --plot-scale 2 --overview-factor 8 --max-systems 2
python -m s1_ice_swell.netcdf out/ --tile 512 --lmin 100 --lmax 500 --wl-envelope 2
python -m s1_ice_swell.netcdf out/system2 --tile 512 --lmin 100 --lmax 500 --wl-envelope 2
```

Products from the CDSE S3 bucket (credentials from the CDSE S3 keys manager in
`~/.cdse_s3` as `ACCESS_KEY:SECRET_KEY`; never commit them):

```bash
python -m s1_ice_swell.s3 S1A_IW_GRDH_1SDH_..._COG.SAFE /tmp/cache   # prints the local SAFE
```

Batch (S3 download, processing, NetCDF, clean-up; 7 scenes in parallel; AMSR2 files are
downloaded per date):

```bash
WORK=$HOME/run PY=python scripts/run_batch.sh products.txt   # one SAFE name per line
```

Re-plot an existing run: `python -m s1_ice_swell.replot out/ --plots overview swell_amplitude --plot-scale 2`
(`--plot-dir DIR` writes the plots elsewhere; `--ice-outline` adds the ice edge and the swell limit,
see below; `--no-ice-edge` keeps the swell limit only). `scripts/replot_outline.sh` replots the
overviews of a whole set of runs in parallel.

Self-test on a synthetic scene: `python -m s1_ice_swell --synthetic --wavelet -o test/`.

### Selecting scenes from OceanVirtualLab views

`scripts/ovl_to_s1.py` and `scripts/ovl_extend.py` resolve `odl.bzh` short links, read the
date, time window and view extent, and query the CDSE catalogue (OData) for the Sentinel-1
IW GRD products of each view:

```bash
OVL_RADIUS_KM=100 OVL_HOURS=12 python scripts/ovl_extend.py selection.csv links.txt
```

keeps the IW products sensed within ±12 h and intersecting a 100 km disc around each view
centre.

## 10. Ice edge and swell limit on the maps

With `--ice-outline` (replot), the overview and swell maps show two lines computed from the run
(`plotting.ice_outline_lines`, `plotting.swell_limit_lines`):

* **Ice edge** (white): smoothed outline of the 640 m ice mask (Gaussian blur of 0.7 cells, 4x
  cubic interpolation, contour at 0.5; no line along land or the image border). Only the
  pieces along the **main open-water area** of the scene are kept (largest connected
  open-water region, >= 10 km), plus pieces >= 50 km ending at the image border **with swell
  along them** (median local swell share >= 20 %); loops around leads and floes inside the pack
  and the outlines of the AMSR2-driven parts of the mask are dropped.
* **Swell limit** (dashed cyan): inner limit of the wave-affected ice of the system. Local mean
  of the swell modulation amplitude (2.5 km, cells without swell = 0) contoured at a quarter of
  its 90th percentile; patches >= 2 % of the largest; zone closed over 5 km, holes filled,
  outline smoothed over 2 km; the parts within 3 km of the drawn ice edge or of the image border
  are removed, so that only the limit inside the ice remains.

## 11. Validation tools (`scripts/validation/`)

* `s1_is2_match.py OUTDIR START END`: Sentinel-1 IW GRDH x ICESat-2 ATL07 collocations within
  2 h over a region (CDSE OData catalogue, NASA CMR along-track footprints).
* `is2_subset_eval.py OUTDIR`: ATL07 subsets inside each S1 footprint (NASA Harmony
  trajectory subsetter; Earthdata login in `~/.netrc`), cloud-free sea-ice segments per pair.
* `make_kml.py [MAX_DT] [--labels|--is2-only]`: KML of the collocations (ICESat-2 central beam
  pair inside each S1 scene, S1 footprint, both times in the names; plain structure readable
  by OceanVirtualLab).
* `is2_validate.py RUN ATL07.h5 OUT`: along-track windows (4 km) on the six beams: ICESat-2
  spectral peak and Hs in the SAR swell band vs SAR wavelength, direction and Hs.
* `is2_profile_plot.py RUN SAFE ATL07.h5 OUT [BEAMS]`: profiles of ICESat-2 heights and of
  the SAR height obtained from the full-resolution sigma0 (averaged +-750 m along the wave
  crests, band-passed around the along-track swell wavelength) with the **linear
  velocity-bunching transfer function**
  |T_vb| = (R/V) w |k_x| |(k_l/k) sin(theta) + i cos(theta)| (deep water), and height spectra
  (SAR modulation spectrum / |T_vb(k)|^2), with latitude along the profiles.
* `is2_valmap.py RUN ATL07.h5 OUT.png`: map of the SAR swell amplitude with the six beams.
* `buoy_vb_spectrum.py SAFE LAT LON HEADING OUT.png [RADIUS_KM]`: wave-buoy frequency spectrum vs
  SAR elevation spectrum in 10 km boxes around the buoy (full-resolution image spectrum, speckle
  floor removed, divided by |T_vb(k)|^2, deep-water dispersion). Because |T_vb|^2 decreases as k^3,
  the long-scale sea-ice backscatter signal must be removed first: `HP_SHARP=450,650` applies a
  Fourier high-pass to the image modulation (scales above 650 m removed). `SECTOR=90` integrates
  over all directions (+-12 deg around range always excluded). The buoy spectrum values are set at
  the top of the script.
* `local_tilt_slope.py SAFE LAT LON [HALF_KM]`: large-scale incidence slope of sigma0 (dB/deg) around a
  point, for the tilt term (`TILT_DB`) of `buoy_vb_spectrum.py`; the tilt/velocity-bunching cross
  term has the sign of the azimuth component of the propagation (`TILT_SIGN`).
* `plot_2buoys.py SPECTRA.npz OUT.png`: SAR spectrum (box on the buoy and 10-90 % range of the
  boxes) against the buoy spectra before and after the image (D2.3 Fig. 7).

On S1A 2026-04-06 15:44:57 (east of Svalbard, ICESat-2 +0.35 h, waves along the beams), the
SAR Hs from velocity bunching agrees with ICESat-2 on the six beams (0.17-0.23 m vs
0.19-0.24 m) and the height spectra coincide across the swell band. When the waves travel
close to the azimuth direction, velocity bunching becomes non-linear and the linear
inversion underestimates the height.

## 12. Notes and limitations

* The modulation energy is an image quantity: relating its decay to the wave energy decay
  assumes a uniform modulation transfer function in the ice. The wave height is not a product
  variable; the velocity-bunching inversion of the validation tools is linear.
* Very dark open water (cross-pol below the noise floor) is flagged invalid by the ice mask and
  treated as ice by the processing (`ice_mask | ~valid`): a few weak false swell cells can
  appear there.
* Thin or very smooth ice can be darker than −28 dB in cross-pol and is then missed by the
  SAR classes; scenes with very little ice are the hardest cases for the mixture model and
  should be checked visually (`ice_mask.png`).
* In scenes where strong-wind water is as bright as the ice in both polarisations, the
  mask follows AMSR2 (6.25 km) rather than the SAR.
* The azimuth cut-off from the autocorrelation is experimental; in the ice it grows with the
  swell orbital velocity.
* Reading through an s3fs mount of `/eodata` can fail when its cache goes stale; direct S3
  access (`s1_ice_swell.s3`) avoids it.
