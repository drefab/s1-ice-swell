# NetCDF product description: swell in sea ice from Sentinel-1 IW

One NetCDF-4 file is produced per Sentinel-1 IW scene. It follows the
CF-1.8 and ACDD-1.3 conventions. All floating-point variables are stored
in single precision (f4) with \_FillValue = NaN, zlib compression (level
4), and chunks of 256 × 256 cells for 2-D fields. Every gridded variable
carries the attributes long_name, units and coordinates ("lat lon" for
the swell grid, "tile_lat tile_lon" for tiles). Swell fields are given
on the wavelet grid, which is in image geometry (rows = azimuth, columns
= ground range). Its 2-D latitude and longitude are auxiliary
coordinates with cell bounds, so the data can be regridded or projected,
for example to polar stereographic EPSG:3413/3031 as in the figures. The
file contains five components: the swell maps, the tile results, the
rays, the scene-level results and the SAR quick-look. Their variables
use the prefixes swell\_, tile\_ and ray\_. The column "Source in
sarwaves" gives the current output from which each variable is filled;
entries marked "to add" require a small extension of the code. For a
full IW GRDH scene (≈ 250 × 170 km) with default settings, the file is
about 30–60 MB after compression.

## Dimensions and coordinates

**Table 1. Dimensions**

| **Dimension** | **Typical size (full IW scene)** | **Description** |
|----|----|----|
| y, x | ≈ 1560 × 1050 | Rows (azimuth) and columns (ground range) of the wavelet swell grid; one cell per out_step × out_step pixels (default 16 px = 160 m). |
| ql_y, ql_x | ≈ 1563 × 1050 | Rows and columns of the SAR quick-look (block mean of 16 × 16 pixels). |
| tile_y, tile_x | 25 × 17 (10 km), 49 × 33 (5 km), 125 × 84 (2 km) | Rows and columns of the regular tile grid used for the spectral analysis. |
| ray | ≈ 30–50 | Parallel rays along which attenuation is fitted (default spacing 5 km). |
| ray_bin | ≤ ≈ 500 | Along-ray distance bins (default 500 m); padded with \_FillValue for shorter rays. |
| nv | 4 | Cell corners, for CF bounds of 2-D latitude/longitude (counter-clockwise). |
| time | 1 | Acquisition time (scalar coordinate; may be kept as a size-1 dimension for aggregation). |

**Table 2. Coordinate and auxiliary variables**

| **Variable** | **Dimensions** | **Type** | **Units** | **Description** | **Source in sarwaves** |
|----|----|----|----|----|----|
| time | () | f8 | seconds since 1970-01-01 | Mid-acquisition time. standard_name = time. | SAFE adsHeader start/stop |
| y, x | (y), (x) | f4 | m | Distance of the cell centre from the first image row / column along the image axes (row and column of the GRD image times the pixel spacing). | SwellMaps.cell_xy_m() |
| lat, lon | (y, x) | f4 | degree_north / degree_east | Latitude and longitude of the cell centres. standard_name = latitude / longitude; bounds = lat_bnds / lon_bnds. | swell_maps.npz: lat, lon |
| lat_bnds, lon_bnds | (y, x, nv) | f4 | degree | Cell corners (from the geolocation grid at cell corners). | SwellMaps.lat / .lon (corner arrays) |
| ql_lat, ql_lon | (ql_y, ql_x) | f4 | degree | Centres of the quick-look cells; corners optional (ql_lat_bnds, ql_lon_bnds). | quicklook.npz: lat, lon (corners) |
| tile_lat, tile_lon | (tile_y, tile_x) | f4 | degree | Tile centres. | tiles.csv: lat, lon |
| tile_row_px, tile_col_px | (tile_y), (tile_x) | f4 | 1 | Tile centres in image pixels. | tiles.csv: row, col |
| crs | () | i4 | – | Grid-mapping container describing the geodetic datum (WGS84, EPSG:4326) of lat/lon. Quick-look figures use polar stereographic EPSG:3413 (north) or EPSG:3031 (south); these EPSG codes are given in the attribute plot_projection. | – |

## Swell maps (wavelet tracking)

**Table 3. Sub-tile swell fields on the wavelet grid (default 160 m)**

| **Variable** | **Dimensions** | **Type** | **Units** | **Description** | **Source in sarwaves** |
|----|----|----|----|----|----|
| swell_mask | (y, x) | i1 | 1 | Swell classification flag. flag_values = 0 1 2 3 4 5 6; flag_meanings = no_data swell low_snr out_of_band not_radially_peaked small_cluster outside_dir_window. Cells with value 1 satisfy SNR ≥ 4, 200 ≤ λ ≤ 400 m, a radially peaked response and a patch of ≥ 6 cells. | swell_maps.npz: mask (0/1); rejection reasons: to add |
| swell_wavelength | (y, x) | f4 | m | Local peak wavelength from the best-matching Morlet filter, refined by parabolic interpolation. | swell_maps.npz: wavelength |
| swell_wavenumber | (y, x) | f4 | rad m-1 | 2π / swell_wavelength. | derived |
| swell_direction | (y, x) | f4 | degree | Local wave axis, clockwise from geographic north, modulo 180° (propagation sense ambiguous; see global attribute propagation_bearing). | swell_maps.npz: dir_geo |
| swell_direction_image | (y, x) | f4 | degree | Local wave axis in image coordinates (from +column towards +row), modulo 180°. | swell_maps.npz: dir_img |
| swell_energy | (y, x) | f4 | 1 | Noise-subtracted swell modulation variance of x = I/⟨I⟩ − 1 in the 200–400 m band (may be slightly negative where no swell). | swell_maps.npz: energy |
| swell_amplitude | (y, x) | f4 | 1 | Relative intensity-modulation amplitude sqrt(2 · max(E, 0)). Not a wave height. | swell_maps.npz: amplitude |
| swell_snr | (y, x) | f4 | 1 | Local signal-to-noise ratio ⟨\|W\|²⟩ / N of the best filter. | swell_maps.npz: snr |
| ice_edge_distance | (y, x) | f4 | m | Distance from the nearest open-water pixel of the ice mask (0 in open water). Present only if an ice mask was supplied. | swell_maps.npz: ice_distance |

## Tile results (spectral analysis)

**Table 4. Per-tile spectral parameters**

| **Variable** | **Dimensions** | **Type** | **Units** | **Description** | **Source in sarwaves** |
|----|----|----|----|----|----|
| tile_detected | (tile_y, tile_x) | i1 | 1 | 1 if a swell peak was detected (ratio ≥ 3, compact peak, axis within ±20° of the median axis), else 0; flag_values 0 1, flag_meanings no_swell swell. | tiles.csv: detected |
| tile_skipped | (tile_y, tile_x) | i1 | 1 | 1 if the tile was not analysed (valid fraction \< 0.9 or ice fraction below threshold). | tiles.csv: skipped |
| tile_wavelength | (tile_y, tile_x) | f4 | m | Peak wavelength (energy-weighted centroid of the peak region). | tiles.csv: wavelength |
| tile_wavenumber | (tile_y, tile_x) | f4 | rad m-1 | Peak wavenumber. | tiles.csv: wavenumber_rad |
| tile_direction | (tile_y, tile_x) | f4 | degree | Wave axis clockwise from north, modulo 180°. | tiles.csv: dir_geo |
| tile_direction_image | (tile_y, tile_x) | f4 | degree | Wave axis in image coordinates, modulo 180°. | tiles.csv: dir_img |
| tile_k_spread | (tile_y, tile_x) | f4 | 1 | Relative radial (wavenumber) spread of the peak, σk / k. | tiles.csv: k_spread_rel |
| tile_dir_spread | (tile_y, tile_x) | f4 | degree | Directional spread of the peak. | tiles.csv: dir_spread |
| tile_energy | (tile_y, tile_x) | f4 | 1 | Modulation energy of the peak region (both halves of the spectrum). | tiles.csv: wave_energy |
| tile_amplitude | (tile_y, tile_x) | f4 | 1 | sqrt(2 · tile_energy). | tiles.csv: amplitude |
| tile_band_excess_energy | (tile_y, tile_x) | f4 | 1 | Excess energy over the background in the whole search band. | tiles.csv: band_excess_energy |
| tile_total_variance | (tile_y, tile_x) | f4 | 1 | Total variance of the normalised tile. | tiles.csv: total_variance |
| tile_peak_ratio | (tile_y, tile_x) | f4 | 1 | Peak-to-background spectral ratio (detection statistic); tile_snr_db = 10 log10 of it may also be stored. | tiles.csv: peak_ratio, snr_db |
| tile_elongation | (tile_y, tile_x) | f4 | 1 | Radial / tangential width ratio of the peak (streak rejection). | tiles.csv: elongation |
| tile_azimuth_cutoff | (tile_y, tile_x) | f4 | m | Azimuth cut-off wavelength from a Gaussian fit to the azimuth autocorrelation (experimental). | tiles.csv: azimuth_cutoff_m |
| tile_sigma0_mean | (tile_y, tile_x) | f4 | dB | Mean σ0 of the tile. | tiles.csv: sigma0_db |
| tile_sigma0_cv | (tile_y, tile_x) | f4 | 1 | Coefficient of variation of σ0. | tiles.csv: sigma0_cv |
| tile_incidence | (tile_y, tile_x) | f4 | degree | Incidence angle at the tile centre. | tiles.csv: incidence |
| tile_valid_fraction | (tile_y, tile_x) | f4 | 1 | Fraction of valid pixels. | tiles.csv: valid_fraction |
| tile_ice_fraction | (tile_y, tile_x) | f4 | 1 | Ice fraction of the tile from the ice mask; standard_name = sea_ice_area_fraction. | tiles.csv: ice_fraction |
| tile_ice_edge_distance | (tile_y, tile_x) | f4 | m | Distance of the tile centre from the ice edge. | tiles.csv: ice_edge_distance_m |

## Attenuation along rays

**Table 5. Per-ray attenuation and binned profiles**

| **Variable** | **Dimensions** | **Type** | **Units** | **Description** | **Source in sarwaves** |
|----|----|----|----|----|----|
| ray_offset | (ray) | f4 | m | Across-wave position of the ray centre line. | rays.csv: offset_km × 1000 |
| ray_fitted | (ray) | i1 | 1 | 1 if enough populated bins (≥ 4) were available for a fit. | rays.csv: ok |
| ray_alpha | (ray) | f4 | m-1 | Energy attenuation rate (Theil–Sen slope of ln E against along-ray distance); attributes: method, bin_length. | rays.csv: alpha |
| ray_alpha_lower, ray_alpha_upper | (ray) | f4 | m-1 | 95 % confidence interval of ray_alpha. | rays.csv: alpha_lo, alpha_hi |
| ray_alpha_amplitude | (ray) | f4 | m-1 | Amplitude attenuation rate, ray_alpha / 2. | rays.csv: alpha_amplitude |
| ray_e_folding_distance | (ray) | f4 | m | Energy e-folding distance 1 / ray_alpha. | rays.csv: e_folding_km × 1000 |
| ray_spearman_rho, ray_spearman_p | (ray) | f4 | 1 | Spearman rank correlation of the profile and its p-value. | rays.csv |
| ray_n_cells, ray_n_bins | (ray) | i4 | 1 | Number of swell cells and of populated bins used. | rays.csv |
| ray_length | (ray) | f4 | m | Length of the ray within the swell area. | rays.csv: length_km × 1000 |
| ray_start_lat, ray_start_lon, ray_end_lat, ray_end_lon | (ray) | f4 | degree | End points of the ray (start = upstream, waves propagate from start to end). | rays.csv: start_latlon, end_latlon |
| ray_profile_distance | (ray, ray_bin) | f4 | m | Along-ray distance of each bin centre from the first swell (or ice) cell. | rays: x |
| ray_profile_log_energy | (ray, ray_bin) | f4 | 1 | Median ln(swell_energy) of the bin. | rays: lnE |
| ray_profile_count | (ray, ray_bin) | i4 | 1 | Number of cells in the bin. | rays: bin_counts |

## Scene-level results and quick-look

**Table 6. Scene-level variables**

| **Variable** | **Dimensions** | **Type** | **Units** | **Description** | **Source in sarwaves** |
|----|----|----|----|----|----|
| attenuation_alpha | () | f4 | m-1 | Scene-wide energy attenuation rate from the wavelet maps; attributes alpha_lower, alpha_upper (95 % CI), coordinate (distance from ice edge or along the mean wave axis), spearman_rho, n_cells. | summary.json: wavelet.attenuation |
| attenuation_alpha_tiles | () | f4 | m-1 | Same, from the tile results. | summary.json: attenuation |
| median_wave_axis | () | f4 | degree | Median wave axis of the first-pass tile detections (image coordinates); centre of the ±20° search window. | summary.json: median_axis_img_pass1 |
| propagation_bearing | () | f4 | degree | Propagation direction resolved from the energy decay, clockwise from north (0–360°). | summary.json: attenuation.propagation_bearing |
| sigma0_quicklook | (ql_y, ql_x) | f4 | dB | Block-mean σ0 (16 × 16 px) used as figure background. | quicklook.npz: overview |

## Global attributes

**Table 7. Global attributes (ACDD discovery metadata and processing
parameters)**

| **Global attribute** | **Example / content** |
|----|----|
| Conventions | CF-1.8, ACDD-1.3 |
| title | Swell in sea ice from Sentinel-1 IW: wavelength, direction, amplitude and attenuation |
| summary | Short description of the method (spectral tile detection, Morlet wavelet tracking, attenuation along rays). |
| source | Sentinel-1 IW GRDH product identifier (SAFE name), polarisation |
| platform, instrument | Sentinel-1A / 1B / 1C; C-SAR |
| polarisation, pass, platform_heading | HH; Descending; −165.3 |
| time_coverage_start, time_coverage_end | ISO 8601 acquisition start and stop (from the annotation) |
| geospatial_lat_min/max, geospatial_lon_min/max, geospatial_bounds | Scene footprint (WKT polygon for geospatial_bounds) |
| pixel_spacing_range, pixel_spacing_azimuth | 10.0, 10.0 (m) |
| tile_size, tile_step | Tile size and step in pixels and metres |
| wavelength_min, wavelength_max | 200, 400 (m): swell band kept |
| direction_window | 20 (degrees around the median wave axis) |
| spectral_method | Welch (9 segments) for tiles ≥ 1024 px; 2-D sine multitaper 3 × 3 for smaller tiles |
| detection_threshold, max_elongation, max_k_spread | 3.0, 2.5, 0.25 |
| wavelet_scales_per_octave, wavelet_direction_step, wavelet_envelope, wavelet_smoothing | 6, 10°, 1.0 and 1.5 wavelengths |
| wavelet_grid_step, wavelet_snr_threshold, wavelet_min_cluster | 16 px, 4.0, 6 cells |
| ray_spacing, ray_width, ray_bin_length | 5000, 5000, 500 (m) |
| ice_mask_source | Origin of the ice mask, if any (e.g. AMSR2, OSI SAF) |
| processing_software, processing_version | sarwaves 0.1.0 (Python 3.8, NumPy, SciPy) |
| date_created, history, creator_name, creator_email, institution | Provenance (ACDD) |
| caveats | Energies are SAR image-modulation quantities, not wave heights; directions are ambiguous by 180° except propagation_bearing. |
