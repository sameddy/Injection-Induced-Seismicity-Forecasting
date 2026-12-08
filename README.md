# Injection-Induced Seismicity Forecasting — Quinton, Oklahoma

This repository accompanies a research study on forecasting and potentially mitigating injection-induced seismicity using operational injection parameters.

The computational framework employs a weighted soft-voting ensemble comprising AdaBoost, Random Forest, and LightGBM to model the seismic response associated with wastewater disposal operations in Quinton, Oklahoma.

## Viewing the Code and Results

The complete computational workflow, along with the generated figures and model evaluation results, can be viewed directly in the [Jupyter notebook](./Quinton_reproducibility.ipynb). The notebook includes saved outputs, allowing readers to explore the methodology and results without executing the code or accessing the original dataset.

## Repository Contents

| File | Description |
|---|---|
| `Quinton_reproducibility.ipynb` | Jupyter notebook containing the computational workflow, results, and figures. |
| `quinton_workflow.py` | Python implementation of the computational workflow. |
| `requirements.txt` | Python package dependencies and versions. |
| `environment.yml` | Conda environment configuration. |

## Computational Workflow

- Data preprocessing and feature engineering
- Seismicity classification
- Weighted ensemble model development and evaluation
- Cumulative seismic energy forecasting
- Model interpretation using SHAP
- Evaluation of injection management and potential seismicity mitigation scenarios

## Computational Environment

The required Python dependencies can be installed using:

```bash
pip install -r requirements.txt
```

Alternatively, the Conda environment can be created using:

```bash
conda env create -f environment.yml
conda activate quinton-seismicity
```

## Data Availability

The underlying research datasets are not publicly distributed through this repository. The Jupyter notebook includes saved computational outputs and figures to facilitate inspection of the methodology and results without requiring access to the original datasets.

## Citation

Citation information and the permanent software DOI will be provided upon archival of the repository on Zenodo.
