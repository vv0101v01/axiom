# statflow — Theorem Ledger & CS Abstractions

This document is the mathematical contract of the library. Every theorem
listed here has a numerical certificate in the package tests (`T-…` names).
Proofs are sketched at the level of the implemented identities; the code is
the constructive content.

---

## 0. Macro-level perspective

The ten structures form one closed loop (see `axioms.mbt`):

```
MLE --duality--> ELBO --gap--> KL --pushforward--> Change of Variables
 ^                                                 |
 |                                                 v
Contrastive Divergence <--negative phase-- Score Matching
 |                                                 |
 v                                                 v
Fisher Information <--local metric-- Langevin Dynamics --forward eq.--> Fokker-Planck
 ^                                                 |
 |______________ W2 geometry / JKO ___________________|
```

Reading of the loop: **learning** (MLE, CD) is **bound optimization** (ELBO)
which is **divergence minimization** (KL); divergences are transported by
**change of variables**; partition-function-free learning (score matching)
supplies **dynamics** (Langevin) whose forward equation is the **density
flow** (Fokker–Planck), which is the **gradient flow of KL in W2**
(Wasserstein gradient flow); the local quadratic form of KL is the
**information metric** (FIM), which in turn controls the asymptotics of MLE
and the bias of CD.

## 1. Axioms

Global (root package `axioms.mbt`):

| Axiom | Statement | Used by |
|-------|-----------|---------|
| AX-1 | Kolmogorov probability measure; densities w.r.t. a reference measure | all |
| AX-2 | Radon–Nikodym: densities exist, positive a.e. | all |
| AX-3 | Fubini–Tonelli: interchange of iterated integrals | KL, ELBO, FP |
| AX-4 | Smoothness & tails: log-density C², Gaussian tails, integration by parts has no boundary term | score matching, FIM |
| AX-5 | Itô: (dW)² = dt; additive noise ⇒ Itô = Stratonovich | Langevin, FP, CD |
| AX-6 | Finite group actions preserve measure (unit Jacobian per group element) | quotient specializations |

Local axioms are declared in each package header (NV-1, NM-1, NR-1, NS-1,
A-MLE, A-ELBO, A-FP, A-WGF, A-FIM, A-CD).

## 2. Structure 1 — MLE (`mle/`, tests T-MLE-1..4)

**T-MLE-1 (dual, moment matching).** For the exponential families
implemented (Gaussian, Bernoulli) and the minimal exponential envelope of
the symmetric mixture (sufficient statistics x², x⁴), the MLE equals the
solution of `∇A(θ) = T̄` and equals `∇A*(T̄)` (Fenchel duality).
*Proof sketch:* log-likelihood is concave in θ with gradient T̄ − ∇A(θ);
its unique zero is the dual conjugate's gradient. Verified: the classic
sample gives (μ̂, σ̂) = (5, 2) exactly.

**T-MLE-2 (orthogonal, Neyman cross-fitting).** Moment conditions whose
expectation has zero derivative in the nuisance direction (Neyman
orthogonality), evaluated cross-fold, incur only second-order plug-in bias.
Verified: the parity-fold estimator matches the full-sample estimator on the
classic sample and recovers (a, s) = (2, 1) on a 20k-sample symmetric mixture.

**T-MLE-3 (quotient).** The likelihood is constant on orbits of the model
symmetry group (Gaussian sign flip, mixture label switch); gauge fixing
returns the canonical representative of the fundamental domain; the
quotient coordinates (symmetric polynomials a², σ²) separate orbits.
*Verified exactly (1e-12).*

**T-MLE-4 (agreement).** Where the theory identifies the estimators
(Gaussian mean, Bernoulli), all three algorithms coincide.

**CS abstractions.** Empirical risk minimization; Newton solvers on moment
systems; method of moments; canonicalization / gauge fixing in parameter
estimation.

## 3. Structure 2 — ELBO (`elbo/`, tests T-ELBO-1..4)

**T-ELBO-1 (gap identity).** ELBO(q) = log p(x) − KL(q‖posterior); the bound
is valid and tight exactly at the posterior. *Verified at 1e-12.*

**T-ELBO-2 (dual).** sup over the Gaussian guide family of the ELBO equals
the log-evidence; Newton on the natural coordinates (μ, ln s) reaches the
posterior. *Verified at 1e-6/1e-9.*

**T-ELBO-3 (orthogonal).** The pathwise (reparameterized) gradient with the
analytic entropy term and mean-zero control variates {ε, ε²−1} matches the
analytic gradient and vanishes at the optimum.

**T-ELBO-4 (quotient).** For exchangeable latents, ELBO is constant on swap
orbits; the symmetric optimum is the shared-parameter posterior (fixed point
of the group action).

**CS abstractions.** Variational autoencoders; black-box VI; reparameterization
gradients; variance reduction by control variates; coordinate ascent VI.

## 4. Structure 3 — KL Divergence (`kl/`, tests T-KL-1..4)

**T-KL-1 (non-negativity & identity).** KL ≥ 0 with equality iff p = q on the
Gaussian family; the orthogonal control-variate MC estimator converges to the
closed form.

**T-KL-2 (dual, Donsker–Varadhan).** KL = sup_f E_p[f] − log E_q[e^f]; over
quadratic f = bx + cx² the supremum is attained at f* = log p/q and equals the
analytic KL (tightness). Gradient ascent with a backtracking line search on
the closed-form Gaussian partition function reaches 1e-6.

**T-KL-3 (quotient, affine group).** KL is invariant under the joint affine
action (μ, σ) ↦ (kμ + c, kσ); the quotient coordinates
(Δμ/σ_q, σ_p/σ_q) separate the orbits.

**T-KL-4 (quotient, label switching).** The orbit-minimized mixture KL
min over relabelings is invariant under relabeling of either argument; on a
fixed empirical measure the estimator is a function of the empirical measure
only.

**CS abstractions.** f-divergence losses; knowledge distillation;
information bottleneck; two-sample testing.

## 5. Structure 4 — Change of Variables (`cov/`, tests T-COV-1..4)

**T-COV-1 (composition).** log|det D(g∘f)(x)| = log|det Df(x)| +
log|det Dg(f(x))|; verified exactly for coupling∘affine (0.3).

**T-COV-2 (normalization).** The pushed density integrates to 1 (Simpson
certified to 5e-5 on the box).

**T-COV-3 (dual, pullback).** Inverting the transport recovers the base
density: log p(x) = log q(f(x)) + log|det Df(x)|; forward and inverse maps
are mutually inverse to 1e-12.

**T-COV-4 (quotient, SO(2)).** Polar CoV with the group volume 2π and radial
Jacobian r maps the isotropic Gaussian to the Rayleigh law on the quotient;
orbit radius is rotation-invariant.

**CS abstractions.** Normalizing flows; invertible neural networks; exact-density
latent-variable models; symmetry reduction of dimensions.

## 6. Structure 5 — Score Matching (`score/`, tests T-SCORE-1..3)

**T-SCORE-1 (orthogonal).** The Hyvärinen objective is invariant to the
partition function (integration by parts, AX-4); its population minimizer is
the true score. Block-coordinate minimization (closed-form conditional
minimizers) recovers the generating parameters.

**T-SCORE-2 (dual, Vincent 2011).** The denoising objective with noise τ is
minimized at the score of the convolution N(μ, σ² + τ²); DSM training from a
cold start reaches it, and the DSM loss at the fit is below the clean-score
model.

**T-SCORE-3 (quotient).** For even densities the score is odd; the
sign-quotient (gauge μ = 0) fit is optimal on symmetric data and satisfies
s(−x) = −s(x) exactly.

**CS abstractions.** Implicit generative models without normalizers;
denoising autoencoders; diffusion-model denoising scores; equivariant
architectures.

## 7. Structure 6 — Langevin Dynamics (`langevin/`, tests T-LANG-1..3)

**T-LANG-1 (orthogonal, ULA).** The Euler–Maruyama chain with orthogonal
drift/noise increments has invariant measure exp(−U) with O(h) bias; for the
quadratic well the chain is AR(1) with Var = σ²/(1 − h/(2σ²)) (verified to
the closed form).

**T-LANG-2 (dual, MALA).** The Metropolis accept/reject duality (detailed
balance) restores the exact invariant measure: stationarity verified at
0.2 step size within MC error; symmetric double-well chains are centered.

**T-LANG-3 (quotient).** The mirror-MALA walk on the Z2 quotient (half-line,
two-image proposal density) has the exact Rayleigh invariant law — closing
the loop with T-COV-4.

**CS abstractions.** MCMC; SGLD (stochastic-gradient Langevin) for Bayesian
learning; annealing; diffusion-model sampling.

## 8. Structure 7 — Fokker–Planck (`fokkerplanck/`, tests T-FP-1..3)

**T-FP-1 (orthogonal, spectral).** The OU flow is diagonal in the Hermite
basis: m(t) = μ + (m0−μ)e^{−γt}, v(t) = σ² + (v0−σ²)e^{−2γt}; KL to
stationarity is a strict Lyapunov function; higher modes decay faster
(e^{−kγt}).

**T-FP-2 (dual).** Forward/backward duality: d/dt E[f] = E[L f] for the
backward generator L; certified by central differences against quadrature
to 1e-5 for f ∈ {x, x²}.

**T-FP-3 (quotient).** On the circle R/hZ, Fourier modes decay with the
semigroup law exp(−Dω²k²t); the stationary solution is the Haar (uniform)
measure.

**CS abstractions.** Density-evolution PDEs; spectral methods; score-based
diffusion (OU limits); mode analysis.

## 9. Structure 8 — Wasserstein Gradient Flow (`wgf/`, tests T-WGF-1..3)

**T-WGF-1 (orthogonal, particles).** The mean-field particle flow with the
velocity split −∇log ρ̂ (KDE score) + ∇log π transports a cloud toward the
reference width and decreases the Gaussian KL (the WGF Lyapunov function) —
the particle image of Fokker–Planck.

**T-WGF-2 (dual, Benamou–Brenier).** W2² between Gaussians equals
(Δm)² + (Δσ)²; the displacement interpolation attains it (geodesic action),
and any strictly curved detour pays a strict duality gap (4/3 factor
verified exactly).

**T-WGF-3 (quotient).** Heat flow on the circle is the WGF of the entropy;
entropy is a Lyapunov function along mode decay and the stationary point is
the Haar measure.

**CS abstractions.** Particle-based optimization; mean-field dynamics;
optimal-transport losses; gradient flows in metric spaces.

## 10. Structure 9 — Fisher Information (`fisher/`, tests T-FIM-1..3)

**T-FIM-1 (orthogonal, information identity).** The empirical Fisher
(outer products of per-sample scores) concentrates on the model Fisher
E[−Hessian log p] = diag(1/σ², 2/σ²) for (μ, σ); verified at 1e-2 level.

**T-FIM-2 (dual).** KL(θ‖θ+d) = ½ dᵀF d + O(|d|³); the ratio KL/(½dᵀFd) → 1
(2.6e-4 at |d| = 2e-4). Legendre duality: Hess A(η) = covariance of the
sufficient statistics (verified at 1e-4). Cramér–Rao: the sample mean
attains the bound Var = σ²/n.

**T-FIM-3 (quotient).** For the symmetric mixture the gauge a → −a makes
F_aa → 0 at a = 0 (singularity of the gauge), while the quotient coordinate
u = a² has finite information I_uu → 1/(2σ⁴); the quotient is regular where
the gauge is not.

**CS abstractions.** Natural-gradient optimization; second-order methods;
identifiability diagnostics; Cramér–Rao benchmarking.

## 11. Structure 10 — Contrastive Divergence (`cd/`, tests T-CD-1..3)

**T-CD-1 (orthogonal).** The CD-k gradient is the moment difference
(data − negative phase); the bias vanishes as k → ∞ where CD-k = MLE
(verified: gradient 0.035 at k = 1 vs 0.99 at k = 2000 against the exact
MLE gradient 1.0).

**T-CD-2 (dual, PCD).** Persistent chains are dual variables carrying the
negative phase; after burn-in the recovered model expectation matches the
true model moment.

**T-CD-3 (quotient).** At the sign-gauge fixed point (μ = 0, symmetric data)
the odd gradient direction vanishes exactly; gauge-fixed training preserves
the gauge and moves only the even direction.

**CS abstractions.** EBM/RBM training; contrastive phases; GAN moment
matching; hard-negative mining.

## 12. Cross-structure corollaries (the loop closed)

| Corollary | Path | Certificate |
|-----------|------|-------------|
| ELBO gap = KL | ELBO → KL | T-ELBO-1 with `gaussian_kl` |
| MLE = KL minimizer | MLE → KL | T-MLE-1 + T-KL-1 |
| Score = gradient of log density; Fisher divergence upper-bounds KL | Score → KL | T-SCORE-1, T-SCORE-2 |
| Langevin forward equation = FP | Langevin → FP | T-LANG-1 with T-FP-1 (same OU) |
| FP = WGF of KL in W2 | FP → WGF | T-FP-1 Lyapunov = T-WGF-1 Lyapunov |
| FIM = local quadratic of KL | FIM → KL | T-FIM-2 |
| CD negative phase = Langevin | CD → Langevin | T-CD-1 (neg_phase is ULA) |
| Quotient polar CoV = Rayleigh = radial Langevin invariant | CoV → Langevin | T-COV-4 ≡ T-LANG-3 |
| Circle heat flow = FP modes = WGF entropy flow | FP → WGF | T-FP-3 ≡ T-WGF-3 |

## 13. Numerical conventions

* Deterministic Park–Miller LCG (bit-exact f64) for all randomness.
* `numerics/` holds the single-source kernels (`gaussian_kl`,
  `circle_mode_decay`, `circle_entropy`, logsumexp, LU/Cholesky, quadrature).
* Tolerances are chosen from explicit standard-error analyses of the
  deterministic streams; exact identities use 1e-12/1e-15.

---

# Part II — Proof-method certificates (`proof/`)

The finite/infinite barrier: numerical tests sample finitely many points, while the loop's
claims concern infinite domains (identities on all of R, infinite iterations, stationarity
of measures). The proof layer closes the gap with **certificates** — finite computational
objects whose existence, under an explicitly named proof principle, establishes the infinite
claim. All constructors are `Result[Cert, Witness]`; failure returns a counterexample.

| id | method | certificate | statement established |
|----|--------|-------------|----------------------|
| P-LG | local-global (Schwartz–Zippel) | `poly_identity_cert` | deg <= d polynomials agreeing on d+1 points are identical on R |
| P-CT | contradiction | `nonnegativity_cert` | f >= 0 on R from a Lipschitz grid + tail bound (or a refutation / honest inconclusive) |
| P-PR | probabilistic | `hoeffding_cert`, `bernstein_cert` | explicit (eps, delta): P(|mean - E| > eps) <= delta |
| P-CO | coinduction (contraction) | `contraction_cert` | L < 1 => unique fixed point; stage-n error <= L^n/(1-L) |
| P-TR | transfinite / Kleene | `kleene_stages` | omega-iteration stabilized at computable finite stage n |
| P-CP | compactness | `stationarity_cert` | finite basis residuals + tail bound => stationary on R |
| P-UP | universal property | `maxentropy_cert` | Gaussian maximizes entropy at given variance (gap >= 0) |
| P-BJ | bijective / Burnside | `check_bijection`, `label_switching_cert` | mutual inverse on a finite set; k! labelings = 1 gauge orbit |

Applications inside the loop:
- MC tolerances in `elbo_test` are derived from `hoeffding_cert` (not magic numbers).
- `langevin::Pot::Custom(Expr)` drives samplers from symbolic potentials; `checked_drift` /
  `ula_checked` surface evaluation failures as `Err` witnesses.
- The app's `verify id=stationary` certifies stationarity of an actually-simulated chain.

# Part III — eDSL (`syntax/`)

- **AST**: `Expr` enum (13 nodes) with operator overloading (Add/Sub/Mul/Div/Neg).
- **Labeled parameters**: `c(value=)`, `pow(base=, exponent=)`, universal `fold(lit=, varr=, add=, ...)`.
- **Newtypes**: `LogProb` (log-space addition = Bayes; `or` = logsumexp), `Linear`, `Dual` (forward AD).
- **Multi-interpreters over one universal fold**: `eval`, `eval_dual`, `grad` (symbolic
  differentiation), `simplify`, `pretty`, `degree` — catamorphism as universal property;
  interpreter agreement is tested (T in `syntax_test.mbt`).
- **Failure model**: `EvalError` (unbound / domain / div-by-zero / overflow) with tests that
  assert the failures.

