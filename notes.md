# What I learned: PINN fundamentals

## What is a PINN?
A physics-informed neural network (PINN) is a neural network u_θ(x, t) trained so that
it satisfies a differential equation. The physical law is built directly into the loss
function, so training pushes the network toward solutions that are consistent with the
physics.

PINNs can be used to:
- approximate solutions of PDEs and ODEs (forward problems);
- solve inverse problems, e.g. estimate unknown model parameters from limited data.

## Why they differ from standard neural networks
A standard network learns only from data. A PINN also uses prior knowledge in the form
of a differential equation. This has two benefits:
- better predictions outside the measured data, because the equation constrains the
  solution everywhere it is enforced;
- regularization: with noisy measurements, the physics term prevents overfitting the
  noise and helps recover the true underlying signal.

**In this project there is no measured data.** We solve a forward problem: the only
information comes from the PDE, the initial condition and the boundary conditions.

## PDE solving as an optimization problem
We replace the unknown solution u by the network u_θ and minimize

    L(θ) = L_pde + L_ic + L_bc

- L_pde: mean squared PDE residual at interior collocation points;
- L_ic: mean squared mismatch with the initial condition;
- L_bc: mean squared mismatch with the boundary conditions.

Derivatives such as u_t and u_xx are computed exactly by automatic differentiation.
Solving the PDE therefore becomes a non-convex optimization problem over θ.
Important: L(θ) = 0 only guarantees the equations hold *at the collocation points*,
so accuracy must be measured on a separate set of test points.

## References: where I found them and what I take from them
1. **Lagaris, Likas, Fotiadis (1998)**, *Artificial Neural Networks for Solving
   Ordinary and Partial Differential Equations*, https://arxiv.org/abs/physics/9705023
   - Found on arXiv with keywords like "solving partial differential equations with
     neural networks".
   - Takeaway: the original idea that a neural network can represent the solution of a
     differential equation.
2. **Raissi, Perdikaris, Karniadakis (2019)**, *Physics-informed neural networks: A deep
   learning framework for solving forward and inverse problems involving nonlinear
   partial differential equations*, J. Comput. Phys. 378,
   https://www.sciencedirect.com/science/article/abs/pii/S0021999118307125
   - Found on Google Scholar.
   - Takeaway: the founding PINN paper. The loss = PDE residual + conditions, with
     derivatives computed by automatic differentiation.
3. **Cuomo et al. (2022)**, *Scientific Machine Learning through Physics-Informed Neural
   Networks: Where we are and What's next*, http://arxiv.org/abs/2201.05624
   - Found in a GitHub repository about machine learning and physics.
   - Takeaway: a survey of the field, its variants and its open problems, including
     training difficulties.
4. **MathWorks, "What Are Physics-Informed Neural Networks (PINNs)?"** (tutorial, not a
   scientific reference), https://nl.mathworks.com/discovery/physics-informed-neural-networks.html
   - Found on Google by searching "PINNs".
   - Takeaway: an intuitive overview and a worked example, useful before reading Raissi (2019).
   5. **Krishnapriyan et al. (2021)**, *Characterizing possible failure modes in
   physics-informed neural networks*, NeurIPS 34.
   - Takeaway: PINNs fail on advection-dominated problems (large β); the failure comes
     from the loss landscape (optimization), not from the network's capacity. Basis of
     my Part 3.
6. **Wang, Teng, Perdikaris (2021)**, *Understanding and mitigating gradient flow
   pathologies in physics-informed neural networks*, SIAM J. Sci. Comput. 43(5).
   - Takeaway: the gradients of the loss terms can be very unbalanced, which is a main
     cause of failure; motivates weighting the terms (my Part 4).
7. **Rathore et al. (2024)**, *Challenges in training PINNs: a loss landscape
   perspective*, ICML.
   - Takeaway: PINN losses are ill-conditioned; recommends Adam first, then L-BFGS.
8. **Kingma & Ba (2015)**, *Adam: a method for stochastic optimization*, ICLR.
   - Takeaway: the Adam algorithm (momentum + per-parameter step size).
9. **Liu & Nocedal (1989)**, *On the limited memory BFGS method for large scale
   optimization*, Math. Programming 45.
   - Takeaway: the L-BFGS algorithm (curvature from the last m pairs).
10. **Nocedal & Wright (2006)**, *Numerical Optimization*, 2nd ed., Springer.
   - Takeaway: reference book for line searches (Armijo, Wolfe) and quasi-Newton methods.



## How I used AI to study the papers
I used an LLM (Claude Opus 5.5) as a tutor while reading. Main prompt:

> Use the Feynman Technique to break down this concept for me, use first principles to
> explain complex concepts, keep me in the loop, ask me questions to evaluate my
> understanding, give me concrete examples, the bigger picture and the whys for each
> concept, use visualisations.

## Part 1: implementation and validation (heat equation)

### Test problem
u_t = ν u_xx on x ∈ [-1, 1], t ∈ [0, 1], ν = 0.1, u(x, 0) = sin(πx), u(±1, t) = 0.
Exact solution: u = exp(-ν π² t) sin(πx). Chosen because the exact solution is known,
so the PINN can be validated.

### Implementation choices and why
- **float64**: second derivatives (u_xx) accumulate rounding errors, and L-BFGS
  compares differences of gradients to estimate curvature, which fails in float32
  when the loss is very small. Must be set before creating the network.
- **Network 2 → 20 → 20 → 1, tanh (501 parameters)**: input (x, t), output u.
  tanh is smooth, so u_xx exists (ReLU'' = 0 almost everywhere). Small network,
  because the project studies optimization, not architecture.
- **Collocation points**: 1000 interior, 100 initial, 100 boundary (50 per side).
  More interior points because the interior is a 2D region, while the initial and
  boundary sets are 1D lines: covering a surface needs many more points.
  No condition at t = 1: it is the future we want to predict, and the equation is
  first order in time (an initial state is enough), second order in x (two boundaries).
- **Test grid 101 × 101**: never used for training, only to measure the error.

### Two seeds, two sources of randomness
- Points' seed (fixed once): same collocation points at every run (reproducibility).
- Network seed (0, 1, 2 later): same initial weights for a given seed.
Keeping them separate means that, when comparing optimizers over 3 seeds, only the
initialization changes, not the points. Limitation: a single set of collocation points.

### Automatic differentiation
- create_graph=True records the derivative computation itself in the graph. Needed
  (1) to differentiate u_x again to get u_xx, and (2) to backpropagate L_pde to the
  weights θ through u_t and u_xx. Without it: error on the u_xx line.
- So each loss evaluation differentiates twice w.r.t. x and once w.r.t. θ, which makes
  it expensive. This is why the budget will be counted in loss evaluations.

### Training loop
- zero_grad(): PyTorch accumulates gradients. Without it, each step would use the sum
  of all past gradients, computed at old weights; the step grows and training diverges.
- .item() when storing the history: keeps a number, not the whole computation graph.

### Validation
- Relative L2 error ||u_θ - u|| / ||u|| on the test grid: about 1.6e-3 → PINN validated.
- The error is largest near the boundaries (corners x = ±1, t = 1, and along t = 0):
  fewer neighbouring points there, and no condition at t = 1.
- L = 0 only guarantees the equations at the collocation points, so a low loss does
  not automatically mean an accurate solution (a key question for Part 2).

## AI LOG
- For the first part, i have used AI to translate comments as i have written everything in french at the start, i have also used it as a tutor to begin at first which was the hardest part



# Part 2: the optimizers

## The common picture: an ill-conditioned valley
Minimizing L(θ) = walking down to the lowest point of a landscape in thick fog: you only
feel the slope under your feet (the gradient g = ∇L).
The PINN loss landscape looks like a **long, narrow valley**: very steep walls (high
curvature) and an almost flat floor (low curvature). The ratio between the two is the
condition number. Large ratio = ill-conditioned = hard for gradient methods
(Rathore et al., 2024).

## 1. Gradient descent (GD), fixed step
θ ← θ − η g, with the gradient computed on all points.
- Idea: step downhill, step length proportional to the slope.
- Metaphor: in the narrow valley, the steepest direction points to the opposite wall,
  not along the valley. The hiker zigzags from wall to wall and barely moves along the
  floor. If η is too large, they jump over the valley and climb the other side: divergence
  (stable only if η < 2/L_max, where L_max is the largest curvature).
- Key point: the step is limited by the steepest direction, so progress along the flat
  directions is very slow.

## 2. GD + Armijo line search
Try α; while L(θ − αg) > L(θ) − c α ||g||², halve α.
- Idea: adapt the step length automatically, with a guaranteed decrease at each step.
- Metaphor: before committing to a step, the hiker tests it: "if I land, will I really
  be lower, by an amount that matches the slope?" If not, take a step half as long.
- Key point: no step size to tune, and a monotone decrease. But each test costs one loss
  evaluation, and the DIRECTION is still −g: the hiker still zigzags; they just never
  fall. Expected: small gradient, but a loss that stays high (signature of
  ill-conditioning).

## 3. Stochastic gradient descent (SGD)
Same update, but g is computed on a random mini-batch of B interior points.
- Idea: a cheap, noisy but unbiased estimate of the gradient.
- Metaphor: instead of measuring the slope of the whole hill, the hiker checks a few
  stones around them. On average this gives the right direction, but each estimate
  wobbles.
- Key point: each step is cheaper, but the noise creates a "noise floor": near the
  bottom the steps keep wobbling and the loss stops decreasing. The noise can also help
  escape bad flat regions.

## 4. SGD with Momentum
v ← μ v + g,  θ ← θ − η v   (μ ∈ [0, 1), e.g. 0.9 or 0.99)
- Idea: accumulate the past gradients into a velocity.
- Metaphor: a heavy ball rolling instead of a hiker. In the narrow valley, the sideways
  pushes alternate (left wall, right wall) and cancel out in v, while the push along the
  floor always points the same way and adds up. The ball stops zigzagging and accelerates
  along the valley.
- Key point: effective step ≈ η / (1 − μ) (×100 for μ = 0.99). Too large → the ball
  overshoots and flies out (divergence). Tune η and μ together.

## 5. Adam (Kingma & Ba, 2015)
m ← β1 m + (1−β1) g,  v ← β2 v + (1−β2) g²,  θ ← θ − η m̂ / (√v̂ + ε)
- Idea: momentum (m), plus a separate step size for each parameter, divided by the
  typical size of its gradient (√v).
- Metaphor: the hiker has one pair of boots per direction. On a steep slope, small
  careful steps; on the flat floor, long strides. Every direction moves at about the
  same speed, whatever its slope.
- Key point: very robust to the choice of η; the standard optimizer for PINNs. Weak
  point: when the gradient becomes tiny, v collapses, η/√v becomes huge, and the
  optimizer takes a giant step. Expected: periodic loss spikes late in training.

## 6. L-BFGS (Liu & Nocedal, 1989), my additional PyTorch optimizer
Quasi-Newton: θ ← θ − α H g, where H ≈ (Hessian)⁻¹ is built from the last m pairs
(s = change in θ, y = change in g); α comes from a Wolfe line search.
- Idea: use curvature, not only the slope.
- Metaphor: from their last m steps, the hiker notices how the slope changed when they
  moved ("I moved 1 m and the slope changed a lot → steep wall; here, almost nothing →
  flat floor"). With this map of the valley's shape, they point straight to the bottom
  instead of to the nearest wall.
- Key point: corrects ill-conditioning (its direction is not −g). Very fast on smooth,
  deterministic problems, so it needs the full batch, and float64 because y is a
  difference of gradients. It costs several evaluations per step (line search), and with
  a badly estimated curvature its large steps can amplify tiny differences: possible
  chaotic behaviour on hard problems.

## Summary
| Method   | Uses             | Fixes ill-conditioning? | Main risk                    |
|----------|------------------|-------------------------|------------------------------|
| GD       | slope            | no                      | divergence if η too large    |
| Armijo   | slope + tests    | no (only the step size) | slow, costly per iteration   |
| SGD      | noisy slope      | no                      | noise floor                  |
| Momentum | slope history    | partly (damps zigzag)   | overshoot if η/(1−μ) large   |
| Adam     | per-parameter scaling | partly (diagonal)  | late spikes (v collapses)    |
| L-BFGS   | curvature        | yes (approximately)     | chaos on hard problems       |
## Part 2: protocol (how to compare optimizers fairly)

### Budget: 5000 loss evaluations, not iterations
- One iteration of L-BFGS or Armijo can contain several loss evaluations (line search,
  inner iterations). Counting iterations would favour them, so I count every evaluation,
  line-search trials included.
- Why 5000: Adam is still slowly improving at 5000, L-BFGS has already plateaued, so it
  is long enough to separate the methods and short enough to run everything.
- An evaluation does not cost the same for every method (a mini-batch of 100 points is
  cheaper than 1000), so I also report the wall-clock time.

### Tuning protocol
- Grid search for each method, 3 seeds per setting.
- **Separate seeds**: tuning on seeds 10, 11, 12, final comparison on seeds 0, 1, 2.
  If I chose and evaluated on the same seeds, the selected setting would look better
  than it is (selection bias: it was chosen precisely on them).
- **Same budget for tuning and comparison** (5000): the best learning rate depends on
  the budget. A large step is good for a short run but can become unstable in a long one.
- **Criterion: median final loss**, a divergence (nan) counting as +infinity.
  Loss and not error: in a real problem the exact solution is unknown, the loss is the
  only thing I can measure. Median: one unlucky seed does not decide.
- SGD's batch size is chosen first and reused by Momentum, so that Momentum differs from
  SGD only by μ.
- Momentum's best setting was at the edge of the grid (largest lr), so I extended the
  grid to lr = 0.1 to check the optimum was not outside it: it diverged.

### What I measure
Final loss and PDE residual (recomputed on all points), relative error, final gradient
norm, number of evaluations to reach 1% error, iterations, time.
Residual = how well the optimization problem is solved; error = how well the PDE is solved.

## Part 2: results

### Selected settings
| Method   | Selected                         |
|----------|----------------------------------|
| GD       | lr = 0.03                        |
| Adam     | lr = 0.003                       |
| SGD      | lr = 0.03, batch = 100           |
| Momentum | lr = 0.03, μ = 0.99, batch = 100 |
| Armijo   | α0 = 1, c = 0.5, growth = 2      |
| L-BFGS   | step = 0.1, memory m = 50        |

### What the tuning taught me
- **GD**: best lr = 0.03, diverges at 0.3. The best step is just below the stability
  limit η < 2/L: the step is limited by the steepest wall of the valley.
- **Adam**: flat curve between 1e-3 and 1e-2 → robust to its lr (the normalization
  makes the step almost independent of the gradient scale).
- **SGD**: the batch size changes nothing (within 5%). The noise is not the bottleneck,
  the curvature is (same limit as GD).
- **Momentum**: μ = 0.99 is 200× better than SGD with the same lr and batch (heavy ball
  accelerates along the valley floor). lr = 0.1 diverges: optimum again just before the
  stability limit. The quadratic bound ηL < 2(1+μ) does not explain everything: with
  μ = 0.99 the velocity accumulates the mini-batch noise over ~100 steps.
- **Armijo**: the 8 settings are within a factor 1.4 → the line search makes it
  insensitive to its parameters (that is its purpose).
- **L-BFGS**: memory m ≥ 10 is equivalent, m = 5 is 2–3× worse (too few pairs to
  capture the curvature). The initial step matters little (the line search corrects it).

### Comparison at equal budget (seeds 0, 1, 2)
| Method   | loss    | error   | reaches 1%      | time   |
|----------|---------|---------|-----------------|--------|
| L-BFGS   | 7.3e-6  | 6.4e-4  | 275 evals (3/3) | 44 s   |
| Momentum | 1.6e-5  | 2.6e-3  | 901 (3/3)       | 23 s   |
| Adam     | 3.7e-5  | 2.3e-3  | 651 (3/3)       | 31 s   |
| GD       | 3.5e-3  | 5.1e-2  | never           | 35 s   |
| Armijo   | 6.0e-3  | 3.4e-2  | never           | 23 s   |
| SGD      | 5.0e-3  | 7.4e-2  | never           | 22 s   |

Three groups:
1. **L-BFGS is the best on every accuracy metric**, and the most reproducible (std of
   the error = 6% of the mean). Slowest per evaluation, but fastest to reach 1%.
   It plateaus after ~1000 evaluations: then each step does 1 evaluation and stops on
   its tolerance criterion (hence 3419 iterations for 5000 evaluations).
2. **Adam and Momentum** reach 1% on all seeds. Momentum has a LOWER loss than Adam but a
   HIGHER error → first example that a low loss does not mean a better solution.
3. **GD, SGD, Armijo** never reach 1%: following −g only, they are blocked by the
   ill-conditioning whatever the step strategy.
- **Armijo**: smallest gradient of the first-order methods but a high loss → a small
  gradient does not mean being near the minimum (flat valley floor).

## Part 3: advection–diffusion (the challenging PDE)

### Problem
u_t + β u_x = ν u_xx on [0, 2π] × [0, 1], ν = 0.01, u(x, 0) = sin x, periodic.
Exact solution: u = exp(−ν t) sin(x − β t), a travelling wave.
- Two periodic conditions (u and u_x), because the PDE is second order in x.
- Left and right boundary points share the same times t: periodicity compares pairs.
- β ∈ {1, 5, 10, 20}: Péclet number 2πβ/ν from 600 to 12 600 → transport dominates.

### Research question and hypothesis
- **Question**: how does the optimization difficulty evolve with β, and does L-BFGS keep
  its advantage over Adam?
- **Hypothesis**: β multiplies the PDE residual, so its gradient by β and its curvature
  by β² → more ill-conditioning → Adam fails first, L-BFGS resists longer.

### Protocol
Only β changes. Adam's lr is re-tuned for each β (same protocol), L-BFGS keeps its heat
setting (its line search adapts the step). Selected Adam lr: 0.01 for β ≤ 10, 0.03 at
β = 20 (harder problem → larger step preferred).

### Results (median error over 3 seeds)
| β  | Adam  | L-BFGS |
|----|-------|--------|
| 1  | 1.3%  | 0.13%  |
| 5  | 2.1%  | 0.32%  |
| 10 | 1.5%  | 0.46%  |
| 20 | 9.2%  | 54%    |

- β ≤ 10: L-BFGS 3–10× better than Adam. Its error grows with β (harder problem).
- **β = 20: the ranking flips.** L-BFGS fails on all 3 seeds (52–72%), Adam succeeds on
  2/3 (8.5%, 9.2%) and fails on seed 2 (70%).
- Adam also has a bad seed at β = 1 (11%) → optimizer robustness problem, not the PDE.
- **Hypothesis: half confirmed** (difficulty grows with β, abruptly between 10 and 20),
  **half refuted** (L-BFGS breaks first, not Adam).

### What the failure looks like (β = 20)
- The failed solutions are correct near t = 0, then the wave fades and becomes almost
  constant: **propagation failure** (a partial version of the trivial solution,
  Krishnapriyan 2021). std(u) ≈ 0.35–0.42 instead of 0.65.
- The most violated term is **periodicity L_per**, not the initial condition: a wave
  that dies out cannot match itself at x = 0 and x = 2π.
- L_pde is 10× higher than in the successful run → not another solution of the PDE,
  a **local minimum**.

### Why (optimization concepts)
- Damping the wave is a "cheap" way to reduce L_pde → wide wrong basin of attraction.
- **L-BFGS** is local, deterministic and monotone (the line search only accepts
  decreases): it converges fast to the NEAREST minimum. On heat: a strength. Here the
  nearest basin is the wrong one.
- **Adam** is not monotone (its spikes can increase the loss) and its lr was larger at
  β = 20: it can leave flat regions instead of committing to the first basin. Price:
  variability (1 seed out of 3 fails).

### Sensitivity test: noise ε added to the initial weights (L-BFGS, β = 20)
| ε       | seed 0 | seed 1 | seed 2 |
|---------|--------|--------|--------|
| 0       | 54%    | 52%    | 72%    |
| 1e-12   | 76%    | 10%    | 72%    |
| 1e-8    | 69%    | 8.7%   | 72%    |
| 1e-4    | 68%    | 53%    | 67%    |

- ε = 0 reproduces Part 3 exactly → the code is deterministic (control).
- A perturbation of 1e-12 (invisible) changes 52% into 10%; at 1e-8 seed 1 succeeds.
- → The outcome is **chaotic**: some initializations are near the boundary between the
  good and the bad basin, and L-BFGS's fast deterministic convergence amplifies a tiny
  difference instead of averaging it out.
- Lesson: 3 similar failures did NOT mean "L-BFGS can never succeed". A low variance
  over few seeds is not proof of reliability.

## Part 4: loss weighting
- L = L_pde + λ (L_ic + L_per), λ ∈ {1, 10, 100}, β = 20.
- Why: the failure violates the conditions (periodicity), while the PDE term dominates
  the gradient (factor β). Wang et al. (2021): imbalance between the gradients of the
  loss terms is a main cause of PINN failures.
- Hypothesis: larger λ anchors the wave → helps leave the wrong basin. Risk: too large
  λ → conditions satisfied but the PDE neglected inside the domain.
- Terms reported WITHOUT weights, so that they can be compared between λ.
- Warning: λ = 1 is not bit-for-bit the loss of Part 3 (L_pde + 1·(L_ic + L_per) adds in
  a different order → difference at the last digit). Given the chaos found above,
  L-BFGS at λ = 1 may give different errors from Part 3: compare λ = 1 with λ = 10 and
  100 of the same run, not with Part 3.
- Hybrid Adam (1000 evals) → L-BFGS (4000): Adam explores, L-BFGS refines
  (Rathore et al., 2024).
- ### Results (β = 20, median error over 3 seeds, 5000 evaluations)
| Method          | λ = 1 | λ = 10 | λ = 100 |
|-----------------|-------|--------|---------|
| Adam alone      | 9.2%  | ≈ 46%  | ≈ 82%   |
| L-BFGS alone    | ≈ 70% | ≈ 69%  | ≈ 77%   |
| Adam → L-BFGS   | 9.2%  | 0.58%  | –       |
(≈ = read on the figure; exact values to confirm)

- **Weighting alone does not help, it even hurts Adam.** Multiplying the conditions by λ
  multiplies their part of the gradient and of the Hessian by λ: it does not remove the
  ill-conditioning, it MOVES it to the conditions. Adam's lr (tuned for λ = 1) no longer
  fits, and L-BFGS still goes to the nearest basin.
  → Hypothesis refuted for single optimizers; the risk "too large λ" is confirmed
  (λ = 100: everything fails).
- **L-BFGS at λ = 1 gives ≈ 70% instead of 54% (Part 3)** although it is mathematically
  the same loss: only the order of the additions differs (last digit). Second,
  independent proof of the chaos found in the sensitivity test. Adam reproduces its
  results exactly.
- **Hybrid with λ = 10: 5.7%, 0.25%, 0.58% → median 0.58%**, all seeds succeed,
  16× better than the best single method at β = 20, close to the accuracy at β = 10.
- **Why the combination works** (plausible mechanism): neither ingredient works alone.
  Adam with a strong weight on the conditions anchors the wave (t = 0 and periodic
  boundaries) and puts the network in the RIGHT basin, even if its own final accuracy is
  poor. L-BFGS, started there, does what it does best: converge fast and precisely
  INSIDE the current basin.
  Weighting chooses WHICH basin, L-BFGS decides HOW PRECISELY it is reached.
- Limitations: Adam's lr not re-tuned for each λ; only one switch point (1000 evals);
  hybrid's L-BFGS phase uses step 1 instead of the tuned 0.1.

## Answers to the analysis questions
- **Which method is best, and for which metric?** It depends on the metric AND on the
  problem. Heat: L-BFGS on every accuracy metric (loss, residual, error, evaluations to
  1%); Momentum cheapest per evaluation; Adam most robust to its lr. Advection up to
  β = 10: L-BFGS. At β = 20: Adam among single methods, but the real winner is a
  strategy, Adam → L-BFGS with λ = 10 (0.58%).
- **How robust are the methods?** Two different things:
  - to hyperparameters: Adam and Armijo robust; GD and Momentum have their optimum just
    before divergence;
  - to the initialization: L-BFGS very reproducible on heat (std 6% of the mean), but
    chaotic at β = 20 (1e-12 of noise, or just the order of the additions, changes the
    result). Low variance over 3 seeds is not proof of reliability.
- **Does a low loss mean an accurate solution?** No, at three levels:
  - between methods: Momentum has a lower loss than Adam but a higher error;
  - between settings: L-BFGS m = 50 has the lowest loss but m = 10 the lowest error;
  - between problems: Adam at β = 1 (loss 2.8e-2, error 11%) vs L-BFGS at β = 20
    (loss 4.5e-2, error 52–72%, wrong local minimum).
  The loss only measures the residual at the collocation points: necessary, not
  sufficient.
- **How does PDE difficulty affect optimization?** Up to β = 10: gradual loss of
  accuracy (conditioning gets worse, β on the gradient, β² on the curvature). At β = 20:
  a wrong basin appears (propagation failure) → the difficulty becomes non-convexity,
  and the best method against ill-conditioning (L-BFGS) becomes the worst. The fix is to
  separate the two problems: first find the right basin (Adam + weighting), then
  converge precisely (L-BFGS).

## AI log: real cases from this project
- AI rewrote my collocation cell although mine was correct (and better: balanced 50/50
  boundaries). Caught by comparing with my version and asking why.
- AI estimated the tuning at ~50 min; it took 1h40.
- My hypothesis that Adam would fail before L-BFGS was refuted.
- AI hypothesis that weighting would prevent the failure: refuted for single
  optimizers; it only works combined with the hybrid.
- Where AI was unhelpful: interpreting results. It proposes plausible explanations
  easily, but my experiments contradicted them several times (L-BFGS fails first,
  weighting hurts alone); I had to look at the loss terms and the solutions seed by
  seed myself.


