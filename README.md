# Training Physics-Informed Neural Networks: an optimization study

Can a neural network solve a differential equation without seeing any data? Yes, if the
equation itself becomes the loss function. The hard part is then the **optimization**.

In this project I build a physics-informed neural network (PINN) in PyTorch, compare six
optimizers on it, push it until it breaks, and look for a way to repair it.

**Main result:** on a hard advection–diffusion problem, the best single optimizer reaches
a median error of 9.2%. Adam followed by L-BFGS, with a stronger weight on the initial and
periodic conditions, brings it down to **0.58%** for the same budget.

📄 **[Read the full report (PDF)](Rapportoptim.pdf)** ·
📓 [Notebook](projet_pinn.ipynb) ·
📝 [Learning notes](notes.md)

![Exact solution compared with Adam and L-BFGS at β = 20](figures/advection_solution_beta20.png)
*Advection–diffusion at β = 20. The exact wave is on the left. In the failed runs, the
wave is correct at first, then fades away.*

## How it works
The network u_θ(x, t) (2 → 20 → 20 → 1, tanh, 501 parameters) is trained to minimize

    L(θ) = L_pde + L_ic + L_bc

that is, the PDE residual plus the mismatch with the initial and boundary conditions.
Automatic differentiation provides the derivatives. The exact solutions are known, so I
can measure the true error on a separate grid, not only the loss.

## Results

### 1. Heat equation: six optimizers, same budget
Each run gets 5000 loss evaluations. Values are means over 3 seeds.

| Method          | Final loss | Relative error | Evaluations to reach 1% error |
|-----------------|------------|----------------|-------------------------------|
| **L-BFGS**      | 7.3e-6     | **6.4e-4**     | **275**                       |
| Adam            | 3.7e-5     | 2.3e-3         | 651                           |
| SGD + Momentum  | 1.6e-5     | 2.6e-3         | 901                           |
| GD + Armijo     | 6.0e-3     | 3.4e-2         | never                         |
| GD              | 3.5e-3     | 5.1e-2         | never                         |
| SGD             | 5.0e-3     | 7.4e-2         | never                         |

![Loss, gradient norm and error of the six optimizers](figures/optimizer_comparison.png)

### 2. Advection–diffusion: the ranking flips
The larger the advection speed β, the harder the problem. Median error over 3 seeds:

| β  | Adam     | L-BFGS    |
|----|----------|-----------|
| 1  | 1.3%     | **0.13%** |
| 5  | 2.1%     | **0.32%** |
| 10 | 1.5%     | **0.46%** |
| 20 | **9.2%** | 54%       |

I expected Adam to fail first. The opposite happened: at β = 20, L-BFGS converges
efficiently to the wrong local minimum.

### 3. Repairing the failure at β = 20
λ is the weight given to the initial and periodic conditions. Median error over 3 seeds:

| Method        | λ = 1 | λ = 10    |
|---------------|-------|-----------|
| Adam          | 9.2%  | ≈ 46%     |
| L-BFGS        | ≈ 70% | ≈ 69%     |
| Adam → L-BFGS | 9.2%  | **0.58%** |

(≈: read on the figure.) Weighting alone makes Adam worse, and switching optimizer alone
changes nothing. Only the combination works.

## What I learned

### About training neural networks
- **There is no universally best optimizer.** L-BFGS wins when the difficulty is
  ill-conditioning and fails when the difficulty is a wrong basin of attraction.
- **A low loss does not guarantee a good solution.** Momentum ends with a lower loss than
  Adam but a higher error. The loss only checks the equation at the training points.
- **A small gradient does not mean the minimum is close.** Armijo has the smallest
  gradient of the first-order methods, but a higher loss than plain gradient descent.
- **Similar results over a few seeds do not prove reliability.** L-BFGS failed on all
  3 seeds at β = 20, yet adding noise of size 1e-12 to the initial weights moved one
  error from 52% to 10%.
- **Splitting the problem helps.** My interpretation is that Adam finds the right basin,
  then L-BFGS converges precisely inside it. I have not verified this mechanism directly.

### About running fair experiments
- Count loss evaluations, not iterations: one L-BFGS or Armijo iteration can use several.
- Tune on different seeds from the ones used for the final comparison, to avoid
  selection bias.
- Write the hypothesis down before running. Two of mine were at least partly refuted, and
  those results taught me the most.

### About working with AI
I used an LLM (Claude Opus 5.5) as a tutor while reading the papers and getting started,
which was the hardest part, and to translate my French code comments into English. My main
prompt asked it to teach rather than just answer:

> Use the Feynman Technique to break down this concept for me, use first principles to
> explain complex concepts, keep me in the loop, ask me questions to evaluate my
> understanding, give me concrete examples, the bigger picture and the whys for each
> concept, use visualisations.

| What happened | What I take from it |
|---------------|---------------------|
| It rewrote my collocation-point code, although mine was correct and better balanced. | Compare every change with my own version and ask why. |
| It suggested that loss weighting would prevent the failure. My experiments refuted this for single optimizers. | Treat its suggestions as hypotheses to test. |
| It estimated the tuning at about 50 min. It took 1 h 40. | Do not plan around its time estimates. |
| It easily produced plausible explanations that my results contradicted. | Look at the loss terms and solutions myself, seed by seed. |

**In short:** AI was most useful for learning concepts and least useful for interpreting
results. A convincing explanation is not evidence; an experiment is. The full log is in
[notes.md](notes.md).

## Limitations
- Only 3 seeds, one set of collocation points per PDE and one network architecture.
- Adam's learning rate was not re-tuned for each λ, which may explain part of its
  degradation.
- The hybrid was tested with a single switch point (1000 evaluations).

## Repository
| File / folder                            | Content                                          |
|------------------------------------------|--------------------------------------------------|
| [`Rapportoptim.pdf`](Rapportoptim.pdf)   | full report: method, results, discussion, references |
| [`projet_pinn.ipynb`](projet_pinn.ipynb) | all the experiments, in the order of the report  |
| [`notes.md`](notes.md)                   | learning notes, paper takeaways and AI log       |
| [`figures/`](figures/)                   | figures generated by the notebook                |

## Run it yourself
Tested with Python 3.12.10, PyTorch 2.14.1 (CPU), NumPy 2.3.5 and Matplotlib 3.10.7.
No GPU is needed.

```
pip install torch numpy matplotlib jupyter
jupyter notebook projet_pinn.ipynb
```

Run the cells from top to bottom. The full notebook takes about 3 hours on a CPU:

| Section                                          | Approximate time |
|--------------------------------------------------|------------------|
| 1. Heat equation: implementation, validation     | < 1 min          |
| 2. Hyperparameter tuning (58 settings × 3 seeds) | 1 h 40           |
| 2. Comparison at equal budget                    | 3 min            |
| 3. Advection–diffusion (tuning + β sweep)        | 40 min           |
| 3. Sensitivity test                              | 10 min           |
| 4. Weighting + hybrid Adam → L-BFGS              | 20 min           |

<details>
<summary>Reproducibility details</summary>

- All computations use `float64`.
- Fixed random seeds: 1234 (heat points), 10 (advection points), 10–12 (tuning),
  0–2 (final comparisons).
- The notebook was developed and run cell by cell, not in a single "Run All". A few early
  cells (Part 1) were edited after execution (comments, figure paths), which is why they
  have no execution number. Their outputs are unchanged.
- The printed output of the weighting cell (Part 4) was not saved; its results are
  available in `figures/advection_weighting.png`.
- Wall-clock times depend on the machine.

</details>
