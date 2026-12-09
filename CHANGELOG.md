# Changelog

## 2.0.0 (December 2026): revised manuscript

Methods
- Each method has its own tuned settings (`data/tuned_parameters.csv`); the detection threshold is 25 K for all.
- All methods use the same observation screening. The innovation test uses the forecast in every method, and the
  sensor shares are computed after the consensus test.
- 4D-Var: the window cost is minimised exactly, and a background term links consecutive windows.
- EnKF: the inflation factor is tuned (previously 1.5), and the observation noise is no longer scaled.
- SIR and EnKF: 51 particles or members in the main runs (previously 100 for the main SIR run), fixed random
  seeds, detection scores as the mean of ten runs.
- The method inputs no longer use the BRIGHT fire flag.
- The AHI band 7 reference wavelength is the Himawari-9 value (3.8289 µm, previously 3.8853 µm). The results do
  not change, because the spectral weight cancels in the normalisation.

Repository
- Added the tuning, evaluation and timing scripts, the site list with coordinates and burn dates, the revised
  result tables, and a test on the example sites.
- Moved the methods to `methods/`.

## 1.0.0 (April 2026): first submission

- Four data-assimilation methods with one shared parameter set, two example sites and the submitted results.
