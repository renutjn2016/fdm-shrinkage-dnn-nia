# Volume shrinkage of acetone-treated ABS parts in FDM: deep neural network ensemble and nature-inspired optimisation

This repository contains the experimental data and the complete analysis code for the manuscript
*Deep neural network ensemble surrogate integrated with four nature-inspired algorithms for minimising the
volume shrinkage of acetone-treated ABS parts produced by fused deposition modelling*.

## Contents

```
data/ccd_volume_shrinkage.csv   20-run central composite design: PS (mm/s), IT (s), BPT (deg C), VS (%)
src/fdmopt/rsm.py               second-order response surface model, ANOVA, lack of fit, Box-Cox, LOOCV
src/fdmopt/dnn.py               deep neural network ensemble, early stopping, nested LOOCV, learning curves
src/fdmopt/optimizers.py        flamingo search (FSA), pelican (POA), grey wolf (GWO) and whale (WOA) algorithms
src/fdmopt/sensitivity.py       Sobol first-order and total-effect indices
run_all.py                      reproduces all tables and the main figures into results/
```

## Installation

Python 3.9 or later is required.

```bash
git clone <repository-url>
cd fdm-shrinkage-dnn-nia
pip install -r requirements.txt
```

## Usage

```bash
python run_all.py            # full analysis (8 networks, 30 runs per algorithm), about 15 min on a laptop CPU
python run_all.py --quick    # reduced settings (3 networks, 5 runs per algorithm), about 5 min
```

The script writes to `results/`:

| File | Content |
|---|---|
| `anova_coded.csv`, `rsm_coded_coefficients.csv` | ANOVA and coefficients of the quadratic model in coded units |
| `model_accuracy.csv`, `predictions.csv` | training and nested leave-one-out accuracy of RSM and the DNN ensemble |
| `sobol_indices.csv` | first-order and total-effect Sobol indices on both surrogates |
| `optimisation_results.csv` | best, mean and SD of 30 runs of each algorithm on each surrogate |
| `summary.json` | fit statistics, early-stopping epochs and confirmation-point predictions |
| `figures/*.png` | predicted versus measured, convergence, Box-Cox and learning curves |

## Methods in brief

* **RSM**: terms A, B, C, AC, BC, A^2, B^2, C^2 in coded units (centre 65 mm/s, 350 s, 95 deg C; steps 25 mm/s, 150 s, 15 deg C), fitted by least squares.
* **DNN ensemble**: 8 networks of size 3-64-64-64-1 with SiLU activations, full-batch AdamW (learning rate 5e-3, weight decay 1e-3). The number of epochs is selected by an inner leave-one-out loop; accuracy is reported by nested leave-one-out cross-validation so that the held-out run never influences training or epoch selection.
* **Optimisers**: population 30, 200 iterations, 30 independent seeds, search bounds PS 40-90 mm/s, IT 200-500 s, BPT 80-110 deg C, positions clipped to the bounds.
* **Sensitivity**: Saltelli (first-order) and Jansen (total-effect) Monte Carlo estimators with 20,000 base samples.

Small differences from the values in the article (typically in the third decimal place) can arise from random seeds, PyTorch versions and floating-point differences between machines.

## Citation

If you use this code or data, please cite the article (details to be added on publication).

## Licence

MIT, see `LICENSE`.
