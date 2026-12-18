# statflow — axiomatic closed-loop statistical flow (MoonBit)

A strictly self-consistent, closed-loop probability-flow system: every module derives from a
small declared axiom set (AX-1..AX-6, see `axioms.mbt`), and every quantitative claim is
either a proven theorem with a recorded proof method, or a certificate with an explicit
failure witness. **Nothing here is decorative: every estimator, sampler, and certificate can
fail on bad input and reports a witness when it does.**

```
               ┌────────────────────────────────────────────────┐
               │ axioms (AX-1..AX-6)                            │
               └──────────────┬─────────────────────────────────┘
                              ▼
               ┌────────────────────────────────────────────────┐
               │ numerics (single-source kernels, RNG, Mat)     │
               └──────────────┬─────────────────────────────────┘
        ┌─────────────────────┼─────────────────────────┐
        ▼                     ▼                         ▼
┌──────────────┐   ┌──────────────────┐   ┌─────────────────────────┐
│ 10 structures│◄──┤ eDSL (syntax)    │   │ proof (certificates)    │
│ mle kl cov   │   │ enum AST + ops   │──►│ 8 proof methods, each   │
│ elbo score   │   │ + labeled args + │   │ Result[Cert, Witness]   │
│ fisher       │   │ newtypes + trait │   └──────────┬──────────────┘
│ langevin     │   │ interpreters     │              │
│ fp wgf cd    │   └──────────────────┘              │
└──────┬───────┘                                     │
       └──────────────────┬──────────────────────────┘
                          ▼
               ┌────────────────────────────────────────────────┐
               │ app: cmd/main — fit / verify / gauge / report  │
               └────────────────────────────────────────────────┘
```

## Layers

### 1. Axioms (`axioms.mbt`)
AX-1 Kolmogorov probability space · AX-2 measure-theoretic expectation ·
AX-3 chain rule of calculus · AX-4 Gaussian structure · AX-5 information-geometric
Fisher metric · AX-6 stochastic differential calculus (Itô). `axioms()` emits the
handshake and the diagram above.

### 2. Numerics (`numerics/`)
Single-source kernels (`gaussian_kl`, `circle_mode_decay`, `circle_entropy`, …),
Park–Miller RNG, `Mat`, Gauss–Hermite quadrature. Duplicated formulas are a bug.

### 3. Ten structures
Each: **orthogonal / dual / quotient** specializations from a spec type (eDSL-like
data layer), theorem-gated correctness, tests that can fail:

| structure | orthogonal | dual | quotient | example theorem |
|---|---|---|---|---|
| `mle` | score Newton | dual-number AD | exponential-family gauge | T-MLE-1 consistency |
| `kl` | MC (orthogonal basis) | Donsker–Varadhan | Gaussian quotient | T-KL-1 three estimators agree |
| `cov` | streaming moments | Wishart dual | correlation gauge | T-COV-1 PSD |
| `elbo` | pathwise | BlackBox/quotient | label-switching VI | T-ELBO-2 gap = 0 at posterior |
| `score` | DSM | dual-ODE | noise-scale gauge | T-SCR-1 recovered score |
| `fisher` | outer product | Louis identity | parameter gauge | T-FSH-1 FIM = diag(1/σ², 2/σ²) |
| `langevin` | ULA | MALA | mirror-MALA (Z₂ quotient) | T-LNG-1 AR(1) variance |
| `fokkerplanck` | Fokker–Planck pde | OU spectral | KL-Wasserstein gauge | T-FPK-1 OU spectral law |
| `wgf` | velocity field | BB action | free-energy gauge | T-WGF-1 W2² = BB action |
| `cd` | score matching | Stein kernel | diffusion-kernel gauge | T-CD-3 gradient rule |

### 4. eDSL (`syntax/`) — the language layer
Exactly the mandated machinery, each used where it is the *right* tool:

- **enum AST** — `Expr` with 13 nodes (Lit/Var/Add/Sub/Mul/Div/Neg/Pow/Exp/Ln/Sin/Cos/Tanh);
- **built-in operator overloading** — `impl Add/Sub/Mul/Div/Neg for Expr`: expressions are
  written with ordinary arithmetic syntax;
- **`label~` parameters** — `c(value=)`, `pow(base=, exponent=)`, `fold(lit=, varr=, add=, …)`;
- **newtypes** — `LogProb` (adds in log space = Bayes, `or` = logsumexp marginalization),
  `Linear`, `Dual` (forward AD) — each with its own algebra;
- **trait-based multi-interpreters** — one universal `fold` (catamorphism = the universal
  property) factors *every* interpretation: `eval`, `eval_dual` (forward AD), `grad`
  (symbolic), `simplify`, `pretty`, `degree`. Interpreter agreement is tested.

Smart constructors `c/v/pow/exp/ln/sin/cos/tanh` double as validation gateways.
Evaluation is fallible (`EvalError`: unbound, domain, div-by-zero, overflow).

### 5. Proof layer (`proof/`) — breaking the finite/infinite barrier
Numerical tests are finite; the loop's claims live on infinite domains. The proof layer
supplies **certificates**: finite computational objects that, under an explicitly named
proof principle, establish an infinite claim. Every constructor returns
`Result[Cert, Witness]` — a refutation carries the counterexample:

| method | certificate | infinite claim established |
|---|---|---|
| local-global (Schwartz–Zippel) | `poly_identity_cert` | polynomial identity on all of ℝ from d+1 probes |
| contradiction | `nonnegativity_cert` | f ≥ 0 on ℝ (grid + Lipschitz margin + tail), honest "inconclusive" |
| probabilistic | `hoeffding_cert` / `bernstein_cert` | explicit (ε, δ) for MC claims — tolerances are *derived* |
| coinduction (contraction) | `contraction_cert` | unique fixed point & infinite-horizon error from L < 1 |
| transfinite/Kleene | `kleene_stages` | ω-iteration stabilized at a computable finite stage |
| compactness | `stationarity_cert` | stationarity on ℝ from a finite basis + tail bound |
| universal property | `maxentropy_cert` | Gaussian maximizes entropy (verified entropy gap) |
| bijective (Burnside) | `check_bijection` / `label_switching_cert` | k! labelings collapse to 1 gauge orbit (traversed, k ≤ 8) |

`perm_count` refuses k > 12 with an explicit explosion message: the combinatorics is
*felt*, never hand-waved.

### 6. App (`cmd/main`) — input in, verdict out
```sh
moon run cmd/main                                  # full verification report
moon run cmd/main -- fit model=gaussian algo=pathwise data=8.2,9.1,10.4,9.7 n=20000 seed=17 delta=0.01
moon run cmd/main -- fit algo=meanfield data=1,2,1.5        # algos: mle|pathwise|meanfield|ula|mala
moon run cmd/main -- verify id=poly                 # local-global identity certificate
moon run cmd/main -- verify id=stationary           # compactness cert on a real Langevin chain
moon run cmd/main -- verify id=gauge k=6            # traverses all 6! = 720 labelings
moon run cmd/main -- gauge k=9                      # honest refusal: 9! explosion beyond cap
```
Every number in the output is computed from the arguments; bad input (unknown algo,
malformed data, k beyond cap, invalid δ) exits non-zero with a precise error.

## Build & test

```sh
export PATH="$HOME/.moon/bin:$PATH"
moon check && moon test        # 57 tests
moon run cmd/main              # verification report
```

## Design rules

1. **Axioms first** — every module declares what it assumes globally or locally.
2. **Single source of truth** — duplicated formulas are bugs.
3. **Fail, don't flatter** — estimators, samplers, and certificates return `Result` with
   witnesses; tests include genuine failure cases; tolerances are derived (Hoeffding/
   Bernstein) or proven (contraction bounds), never magic numbers.
4. **Orthogonal / dual / quotient** — three algorithm families per structure.
5. **Audit relentlessly** — no dead code, no unused imports, no hidden magic constants.

The theorem ledger lives in [`docs/PROOFS.md`](docs/PROOFS.md).

## License

Apache-2.0.
