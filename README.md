# Optimization of Physics-Informed Neural Networks

Homework project: training a PINN with different optimizers (GD + Armijo, SGD,
SGD + Momentum, Adam, L-BFGS) on the heat equation, then on advection–diffusion.

## Contents
| File / folder        | Content                                                     |
|----------------------|-------------------------------------------------------------|
| `projet_pinn.ipynb`  | all the experiments, in the order of the report             |
| `figures/`           | all figures, saved automatically by the notebook            |
| `rapport/`           | report (`rapport.tex`, `rapport.pdf`)                        |
| `notes.md`           | my learning notes and AI log                                |

## Requirements
Tested with Python 3.12.10, PyTorch 2.14.1 (CPU), NumPy 2.3.5, Matplotlib 3.10.7.

```
pip install torch numpy matplotlib
```

No GPU is needed.

## How to run
Open `projet_pinn.ipynb` and run the cells from top to bottom
("Run All"). Figures are written to `figures/`.

| Section                                   | Approximate time (CPU) |
|-------------------------------------------|------------------------|
| 1. Heat equation: implementation, validation | < 1 min             |
| 2. Hyperparameter tuning (58 settings × 3 seeds) | ~1 h 40         |
| 2. Comparison at equal budget             | ~3 min                 |
| 3. Advection–diffusion (tuning + β sweep) | ~40 min                |
| 3. Sensitivity test                       | ~10 min                |
| 4. Weighting + hybrid Adam → L-BFGS       | ~20 min                |

Total: about 3 hours.

## Reproducibility
- All computations use `float64`.
- Fixed random seeds:
  - heat collocation points: 1234;
  - advection collocation points: 10;
  - hyperparameter tuning: 10, 11, 12;
  - final comparisons: 0, 1, 2.
- Budget: 5000 loss evaluations per run (line-search evaluations included).
- The notebook was developed and run cell by cell, not in a single "Run All";
  a few early cells (Part 1) were edited after execution (comments, figure paths),
  which is why they have no execution number. Their outputs are unchanged.
- The printed output of the weighting cell (Part 4) was not saved; its results are
  available in `figures/advection_weighting.png`.
- Wall-clock times depend on the machine.
