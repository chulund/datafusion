# Multi-sensor brightness temperature fusion with STS weighting and data assimilation

MATLAB code for:

> N. F. Trihantoro, K. J. Reinke, S. D. Jones. *Multi-Sensor Brightness Temperature Fusion for Satellite
> Wildfire Monitoring via Spatio-Temporal-Spectral Weighting and Data Assimilation.* Under review (2026).

The code estimates a continuous mid-infrared background brightness temperature (BT) for each Himawari-9 AHI
pixel from AHI, GEO-KOMPSAT-2A AMI and Sentinel-3 SLSTR observations. It contains four data-assimilation
methods, a forecast-only baseline, and the tuning and evaluation scripts used in the paper.

| Method | Implementation |
|---|---|
| KF | Kalman Filter |
| EnKF | Ensemble Kalman Filter, 51 members, perturbed observations, multiplicative inflation |
| 4D-Var | Weak-constraint 4D-Var, two-epoch windows, exact solution of the quadratic cost |
| SIR | Sequential Importance Resampling particle filter, 51 particles, systematic resampling |
| DTC | Diurnal Temperature Cycle forecast without assimilation |

Version 2.0.0 matches the revised manuscript. Version 1.0.0 is the code of the first submission; see
[CHANGELOG.md](CHANGELOG.md).

## Quick start

Requirements: MATLAB R2023b or later with the Mapping Toolbox. Tuning and the multi-site evaluation also need
the Parallel Computing Toolbox, and tuning needs the Statistics and Machine Learning Toolbox.

```matlab
test_run          % runs every method on both example sites and compares with stored values
run_fusion        % asks for a site and a method, then writes a CSV file and a figure to output/
```

Without prompts:

```matlab
cfg = struct('siteDir', 'data/example_site_0618', 'method', 'KF', 'seed', 42, ...
             'plotFigures', false, 'outputDir', 'output');
run_fusion
```

`cfg.params` replaces tuned settings, for example `struct('covInfl', 1.5)` for the EnKF.

## Contents

| Path | Content |
|---|---|
| `run_fusion.m`, `test_run.m`, `setup_paths.m`, `load_site_data.m` | Entry points and the CSV reader |
| `methods/` | The four methods, observation weights, quality control |
| `evaluation/` | Settings (`revision_config.m`), tuning, evaluation on the validation sites, timing |
| `data/example_site_0007`, `data/example_site_0618` | Input data of one unburned validation site and one burned training site |
| `data/sites.csv` | The 254 sites: coordinates, training or validation set, burned or unburned |
| `data/burn_dates.csv` | MCD64A1 (Collection 6.1) and VNP64A1 (Version 2) burn dates at these sites |
| `data/tuned_parameters.csv`, `data/tuning/` | Tuned settings of each method, with the optimisation history |
| `data/results/` | Result tables of the paper (below) |

## How the observations are weighted

Each sensor has a fixed cap (AHI 0.25, AMI 0.25, SLSTR 0.50). The caps of the sensors that pass the consensus
test at an epoch are rescaled to sum to one, which gives the share of each sensor. The share is then divided
among the pixels of that sensor in proportion to the Spatio-Temporal-Spectral (STS) weight, and the
observation-error variance is the base variance divided by the final weight. In this configuration the spectral
and temporal weights have one value per sensor and epoch, so they cancel in the normalisation, and the distance
to the AHI pixel divides the share (Section 3.4 of the paper).

## Input data

Each site folder holds four CSV files on the same 10-minute time steps (`Time`, `yyyy-MM-dd HH:mm:ss`, UTC).

| File | Columns |
|---|---|
| `himawari9_B7_XXXX.csv` | `HimMIR` (screened BT, K), `HimRAW` (all BT), `HimFMA` (BRIGHT fire flag confirmed by burned area), `HimCMA` (cloud mask, 0 = clear), `HimLat`, `HimLong` |
| `dtc_XXXX.csv` | `DtcMIR_raw`, `DtcMIR_filled` (DTC forecast, K) |
| `gk2a_AMI_XXXX.csv` | `MIR_pxN`, `Lat_pxN`, `Long_pxN` for each matched AMI pixel |
| `sentinel3_S7_XXXX.csv` | `MIR_pxN`, `Lat_pxN`, `Long_pxN` for each matched SLSTR pixel, `TimeDiff_min` |

The screening test against the DTC forecast has two limits, `deltaT_day` and `deltaT_night`. The code applies
`deltaT_day` from 06:00 to 18:00 of the UTC time stamp and `deltaT_night` at other times. With local solar time
instead, the detection counts on the 76 validation sites are the same (seed 1 for EnKF and SIR).

To run another site, build these files from the sources below and pass the folder as `cfg.siteDir`.

| Data | Source |
|---|---|
| Himawari-9 AHI band 7 | Bureau of Meteorology, [10.25914/61A609F9E7FFA](https://doi.org/10.25914/61A609F9E7FFA) |
| AHI cloud mask | Bureau of Meteorology, [10.25914/5QRS-QB54](https://doi.org/10.25914/5QRS-QB54) |
| GEO-KOMPSAT-2A AMI SW038 (Level 1B) and cloud mask (Level 2) | National Meteorological Satellite Center, Korea Meteorological Administration |
| Sentinel-3A and 3B SLSTR SL_1_RBT, collection 004 | Copernicus Data Space Ecosystem |
| MCD64A1 Collection 6.1 | [10.5067/MODIS/MCD64A1.061](https://doi.org/10.5067/MODIS/MCD64A1.061) |
| VNP64A1 Version 2 | [10.5067/VIIRS/VNP64A1.002](https://doi.org/10.5067/VIIRS/VNP64A1.002) |

The fire flag `HimFMA` marks BRIGHT active-fire detections (Engel et al., 2021) confirmed by MCD64A1 or VNP64A1.
The DTC forecast comes from the TRI model of Trihantoro et al. (2025), whose code is not part of this repository.

### Licences of the example data

The MIT licence covers the code only. The example input files are extracts of the data above and keep the terms
of their sources: the Bureau of Meteorology licences given at the two DOIs, the data policy of the National
Meteorological Satellite Center (KMA) for AMI, and the Copernicus Sentinel data terms for SLSTR. The SLSTR
values contain modified Copernicus Sentinel data [2023].

## Reproducing the evaluation

```matlab
setup_paths
build_ft_sites        % one file per site folder in ft_sites/ (default: the example sites)
run_revision_eval     % main run: five methods, ten seeds for EnKF and SIR
```

With the two example sites these commands run as a demonstration: `run_revision_eval` evaluates site 7 only and
prints a warning. The numbers in the paper need the input files of all 254 sites, which are not distributed
here. To repeat the study, prepare the four CSV files of each site from the sources above, with one folder per
site whose name ends in the site id, and run `build_ft_sites(siteDirs)` with the list of folders. The sensitivity runs
use the environment variables described in the script header (`DF_N`, `DF_NW`, `DF_COVINFL`, `DF_AHI_ONLY`).
`run_revision_tuning` repeats the tuning on the 178 training sites, and `run_revision_timing` the runtime
measurement.

The random seed of a run is `10000 * run + site_id` for EnKF and SIR, `50000 + site_id` for the withheld periods
and `100000 + site_id` in tuning.

## Results on the 76 validation sites

| Method | AF-BA F1 | RMSE against AHI (K) | RMSE, withheld periods (K) | Runtime per AHI scene (s) |
|---|---|---|---|---|
| KF | 0.864 | 4.09 | 4.14 | 14.2 |
| EnKF | 0.861 ± 0.001 | 4.20 | 4.26 | 30.1 |
| 4D-Var | 0.863 | 4.15 | 4.20 | 20.7 |
| SIR | 0.842 ± 0.002 | 3.56 | 3.67 | 16.0 |
| DTC only | 0.604 | 11.65 | 12.18 | 5.9 |

| File in `data/results/` | Content |
|---|---|
| `detection_main_by_run.csv` | Detection counts and scores of every run (Table 4) |
| `section4_summary.csv` | RMSE, comparison with BRIGHT and residuals for the main, AHI-only and sensitivity runs (Tables 3, 5, S1, S2) |
| `section4_sweep.csv` | Scores for thresholds from 5 to 40 K (Figure 4) |
| `section4_sites.csv` | RMSE per site (Figure 2) |
| `summary_revised_labelfree_lambda15.csv` | EnKF with inflation factor 1.5 (Section 4.3.3) |
| `example_site_check.csv` | Expected output of `test_run` |

## Licence and citation

The code is under the [MIT License](LICENSE). Please cite the paper and this repository; `CITATION.cff` gives
the citation.
