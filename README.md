# Fusing Multi-Sensor Brightness Temperatures with Spatio-Temporal-Spectral Weighting and Data Assimilation

[![MATLAB](https://img.shields.io/badge/MATLAB-R2023b%2B-blue.svg)](https://www.mathworks.com/)

Companion code for:

> **Fusing Multi-Sensor Brightness Temperatures with Spatio-Temporal-Spectral Weighting and Data Assimilation**
> Nur Trihantoro, Karin J. Reinke, Simon D. Jones
> *under review* (2026)

This repository provides MATLAB implementations of four data-assimilation methods and a DTC baseline for fusing multi-sensor mid-infrared (MIR) brightness temperatures into a background temperature estimate used for active-fire detection. Two example sites are included so that results can be reproduced without downloading the full dataset.

---

## Methods

| Method | Description |
|--------|-------------|
| **KF** | Standard Kalman Filter with STS weighting |
| **EnKF** | Ensemble Kalman Filter (51 members) |
| **4D-Var** | Weak-constraint 4D-Variational assimilation (gradient descent) |
| **SIR** | Sequential Importance Resampling particle filter (51 particles) |
| **DTC** | Diurnal Temperature Cycle baseline (no assimilation) |

All methods share:
- **Spatio-Temporal-Spectral (STS) weighting**: observation error variance is modulated by Gaussian PSF distance weight, spectral proximity to AHI Band 7 (3.8853 μm), and linear temporal decay (12-hour half-life).
- **Fire-robustness gates**: consensus threshold, DTC exceedance (day/night), innovation gate, and trimmed-mean screening.
- **DTC ratio forecast model**: `x_k = (DTC(k)/DTC(k-1)) × x_{k-1}`

## Sensors

| Sensor | Band | Centre λ (μm) | GSD (km) | Cadence |
|--------|------|---------------|----------|---------|
| Himawari-9 AHI | Band 7 | 3.8853 | 2 | 10 min |
| GeoKompsat-2A AMI | Band 7 | 3.83 | 2 | 10 min |
| Sentinel-3 SLSTR | S7 | 3.74 | 1 | ~daily |

## Data Sources

| Dataset | Reference |
|---------|-----------|
| Himawari-9 AHI L1B | Bureau of Meteorology (2021). DOI: [10.25914/61A609F9E7FFA](https://doi.org/10.25914/61A609F9E7FFA) |
| Himawari-9 Derived Products | Bureau of Meteorology (2022). DOI: [10.25914/5QRS-QB54](https://dx.doi.org/10.25914/5QRS-QB54) |
| Sentinel-3 SLSTR | AWS Open Data Registry. [sentinel-3](https://registry.opendata.aws/sentinel-3) |
| GeoKompsat-2A AMI | KMA Data Service Center. [datasvc.nmsc.kma.go.kr](https://datasvc.nmsc.kma.go.kr/datasvc/html/data/listData.do) |
| MODIS Burned Area (MCD64A1 C6.1) | Giglio et al. (2018). DOI: [10.5067/MODIS/MCD64A1.061](https://doi.org/10.5067/MODIS/MCD64A1.061) |

All observations are level-1B radiances converted to brightness temperatures using sensor-specific calibrations. Cloud-masked and saturated pixels are excluded.

---

## Repository Structure

```
datafusion/
├── run_fusion.m                    # Unified interactive runner (start here)
├── test_run.m                      # Non-interactive test (all 5 methods)
├── load_site_data.m                # CSV → struct loader
├── fillMissingDTC.m                # Two-pass DTC gap filling
├── datafusion_KF_STS.m             # Standard Kalman Filter
├── datafusion_EnKF_STS.m           # Ensemble Kalman Filter
├── datafusion_4DVar_STS.m          # Weak-constraint 4D-Var
├── datafusion_SIR_STS.m            # SIR Particle Filter
├── datafusionfunction_distance2weight.m   # Gaussian PSF spatial weight
├── datafusionfunction_spectral2weight.m   # Spectral proximity weight
├── datafusionfunction_time2weight.m       # Temporal decay weight
├── data/
│   ├── optimised_parameters.csv    # Bayesian-optimised hyperparameters
│   ├── example_site_0618/          # Burned site (paper Figures 3–5)
│   │   ├── himawari9_B7_0618.csv
│   │   ├── dtc_0618.csv
│   │   ├── gk2a_AMI_0618.csv
│   │   └── sentinel3_S7_0618.csv
│   ├── example_site_0007/          # Unburned validation site
│   │   ├── himawari9_B7_0007.csv
│   │   ├── dtc_0007.csv
│   │   ├── gk2a_AMI_0007.csv
│   │   └── sentinel3_S7_0007.csv
│   └── results/                    # Pre-computed results from full study
│       ├── afba_agreement_metrics.csv
│       ├── per_sensor_rmse.csv
│       ├── sensitivity_particles_afba.csv
│       ├── sensitivity_4dvar_nw_afba.csv
│       ├── train_site_ids.csv
│       └── validation_site_ids.csv
└── output/                         # Generated outputs (gitignored)
```

### Input Data Format

Each site directory contains four CSV files, one per sensor/data source. All CSVs share a `Time` column (`yyyy-MM-dd HH:mm:ss`).

| File | Key columns | Description |
|------|-------------|-------------|
| `himawari9_B7_XXXX.csv` | `Time, HimMIR, HimRAW, Lat, Lon` | AHI Band 7 cloud-free BT (`HimMIR`) and all-weather BT (`HimRAW`) |
| `dtc_XXXX.csv` | `Time, DtcMIR` | DTC model brightness temperature at the target pixel |
| `gk2a_AMI_XXXX.csv` | `Time, GK2A_BT_1 … GK2A_BT_N, GK2A_dist_1 …, GK2A_lat_1 …, GK2A_lon_1 …` | AMI Band 7 BT for *N* nearby pixels with distances & coordinates |
| `sentinel3_S7_XXXX.csv` | `Time, S7_BT_1 … S7_BT_N, S7_dist_1 …, S7_lat_1 …, S7_lon_1 …` | SLSTR S7 BT for *N* nearby pixels with distances & coordinates |

To add your own site, create a directory `data/my_site/` with these four CSVs and select it via the runner.

---

## Quick Start

### Requirements

- MATLAB R2023b or later
- Mapping Toolbox (for `deg2km`)

### Run Interactively

```matlab
>> cd datafusion
>> run_fusion
```

The script prompts you to choose:
1. **Site** — pick from available `example_site_*` directories or enter a custom path
2. **Method** — KF, EnKF, 4D-Var, SIR, or DTC
3. **Parameters** — use the paper's Bayesian-optimised values or enter custom ones
4. **Random seed** — for reproducible Monte Carlo runs (EnKF & SIR)
5. **Plotting** — generate time-series and residual figures
6. **Output directory** — where to save CSV results and figures

### Run Non-Interactively

Set a `cfg` struct before calling the runner:

```matlab
cfg.siteDir    = 'data/example_site_0618';
cfg.method     = 'KF';        % 'KF', 'EnKF', '4DVar', 'SIR', 'DTC'
cfg.useOptimal = true;         % true = paper params, false = custom
cfg.fixedSeed  = 42;           % 0 = no fixed seed
cfg.plotFigures = false;
cfg.outputDir  = 'output';
run_fusion
```

### Run All Methods (Test)

```matlab
>> test_run
```

This runs all five methods on site 0618 with optimised parameters and seed 42.

---

## Optimised Hyperparameters

All hyperparameters were tuned via Bayesian optimisation (see paper Section 3.4) to maximise the AF–BA agreement F1 score on 80 training sites.

| Parameter | Symbol | Value | Unit | Applies To |
|-----------|--------|------:|------|------------|
| Observation variance | σ²_obs | 152.17 | K² | All |
| Process noise | Q | 0.015 | K² | All |
| Fire threshold | ΔT_fire | 25.0 | K | All |
| Innovation gain | k_fire | 13.1 | — | All |
| Consensus gate | ε_consensus | 28.7 | K | All |
| Trim percentage | trimPerc | 0.28 | — | All |
| DTC day limit | Δ_day | 89.0 | K | All |
| DTC night limit | Δ_night | 50.52 | K | All |
| Himawari weight cap | w_him | 0.25 | — | All |
| GK2A weight cap | w_gk2a | 0.25 | — | All |
| SLSTR weight cap | w_s7 | 0.50 | — | All |
| H_sys | H_sys | 0.4 | — | KF |
| Noise scale | noiseScale | 1.4 | — | EnKF |
| Covariance inflation | covInfl | 1.5 | — | EnKF |
| Ensemble size | N_ens | 51 | — | EnKF |
| Step size | α | 1.8×10⁻⁴ | — | 4D-Var |
| Window length | N_w | 2 | epochs | 4D-Var |
| Max iterations | maxIters | 100 | — | 4D-Var |
| Particle count | N_p | 51 | — | SIR |
| Process noise std | σ_process | 0.1225 | K | SIR |

These values are stored in [`data/optimised_parameters.csv`](data/optimised_parameters.csv) and loaded automatically by `run_fusion.m`.

---

## Results Summary

Performance on 111 validation sites (see paper Table 3):

| Method | AF–BA F1 | RMSE (K) | Precision | Recall | Runtime/scene (s) |
|--------|----------|----------|-----------|--------|--------------------|
| **KF** | **0.837** | 3.49 | 0.977 | 0.732 | 13.6 |
| SIR | 0.826 | 3.25 | 0.976 | 0.717 | 15.2 |
| EnKF | 0.642 | 1.54 | 0.678 | 0.609 | 26.4 |
| 4D-Var | 0.648 | 8.48 | 0.544 | 0.801 | 37.4 |
| DTC | 0.604 | 11.63 | 0.506 | 0.749 | 6.3 |

Full results are in [`data/results/`](data/results/).

---

## Output Format

Each run produces a CSV file `fusion_output_{method}.csv` with columns:

| Column | Description |
|--------|-------------|
| `Time` | Epoch timestamp (yyyy-MM-dd HH:mm:ss) |
| `bgTemp` | Estimated background temperature (K) |
| `himRAW` | Himawari-9 all-weather BT (K) |
| `himMIR` | Himawari-9 cloud-free BT (K) |
| `residual` | himRAW − bgTemp (K) |
| `fireMask` | 1 if residual ≥ fire threshold, 0 otherwise |

If plotting is enabled, two PNG figures are also saved: `timeseries_{method}.png` and `residual_{method}.png`.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{trihantoro2026,
  title   = {Fusing Multi-Sensor Brightness Temperatures with Spatio-Temporal-Spectral Weighting and Data Assimilation},
  author  = {Trihantoro, Nur and Reinke, Karin J. and Jones, Simon D.},
  journal = {Under - Review},
  year    = {2026}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
