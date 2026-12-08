# Injection-induced seismicity forecasting — Quinton, Oklahoma

Research workflow for daily seismicity classification, cumulative energy evaluation, SHAP interpretation and conditional pressure-variation scenarios, using AdaBoost, Random Forest and LightGBM.

## Installation and execution

Python 3.13.5 and the pinned dependencies document the synthetic test environment, not the confirmed original research environment. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Alternatively, `conda env create -f environment.yml` and `conda activate quinton-seismicity`.

1. Supply the original daily CSV as described in [data/README.md](data/README.md).
2. Run `jupyter lab`, open `Quinton_reproducibility.ipynb`, restart the kernel and run all cells. Alternatively run `python quinton_workflow.py`. The script is a sequential export of the canonical notebook.
3. Outputs, plots, input checksum, environment versions, ranked CV weights and model parameters are written to `outputs/`.
4. Run `python tests/smoke_test.py` for a synthetic integration test (reduced SHAP and figure resolution, optional training-window analysis skipped). It does not validate the original research results.

## Methodology

The daily magnitude thresholds are 1.8, 2.5 and 3.0. Representative magnitudes 2.303, 2.743 and 3.341 convert Classes 1–3 to daily seismic energy; Class 0 maps to zero. The provenance of the fixed representative magnitudes must be confirmed.

Section 7 evaluates 55 distinct positive integer weight ratios (weights 1–4) using four expanding-window time-series folds on Cycle 1. Phase-specific sample balancing is computed within each training fold. Chronological out-of-fold predictions are concatenated and daily energies accumulated without resets or shifts. Standard MAE between the continuous cumulative energy curves is minimized. Exact ties are resolved by higher mean-fold Classes 1–3 macro F1, then smaller weight sum, then lexicographic order. The selected ensemble is refitted on the entire first cycle. RMSE, R², final energy absolute error and macro F1 are supplementary diagnostics.

The author's supplied output selected 1:1:2, with 18 ratios tied for minimum MAE (5.38 GJ) and cumulative energy R² of 0.829, over 384 out-of-fold days. These are transcribed results, not independently reproduced using the original CSV here.

Cycle 2 comparisons are retrospective because inspection of Cycle 2 motivated the energy-based criterion. The 30-day alignment and tolerance matching are retrospective rather than independent prospective forecasts. Pressure scenarios are conditional model predictions, not causal evidence. Preprocessing retains the original first-row removal and zeroing four variables over the inclusive HF interval (2019-07-24 through 2019-08-20).

## Configuration

`WEIGHT_SELECTION = 'energy_mae'` is the default; `reference` retains 1:1:2 for comparison. Environment variables: `QUINTON_DATA`, `QUINTON_OUTPUT`, `QUINTON_DPI` (600), `QUINTON_JOBS` (1), `QUINTON_SHAP` (1), `QUINTON_SHAP_SAMPLES` (2000), `QUINTON_SHAP_BACKGROUND` (150), `QUINTON_EXTENDED` (1; set 0 to skip optional training-window sensitivity). The pressure scenarios preserve the supplied seeded constant-rate implementation.

## Data and citation

The original CSV and generated research outputs are not included; this workflow starts with a preprocessed CSV. Before publication, verify all manuscript figures using the actual CSV, confirm the fixed class-energy mapping and preprocessing, check data access permissions, and capture the original environment with `python capture_environment.py`. Update `requirements.txt` and `environment.yml` if needed. Confirm the software authors and title in `CITATION.cff` and add an approved license before archiving. No DOI is assigned yet.
