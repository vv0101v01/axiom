///|
/// ===================================================================
/// Fokker-Planck Equation (structure 7 / 10 of the loop).
/// ===================================================================
/// Macro view: the FP equation is the forward Kolmogorov equation of
/// Langevin dynamics (structure 6) and is *identical* to the Wasserstein
/// gradient flow of KL (structure 8) — the loop's central identification.
/// For drift b = -U' and diffusion D:
///   d_t rho = d_x( U' rho ) + D d_xx rho.
///
/// eDSL: `FPESpec` describes the Ornstein-Uhlenbeck instance (quadratic
/// U) with Gaussian states carried as [mean, variance].  High-level
/// syntax:
///
///     fpe(mu=1.0, sigma=2.0, d=1.0).evolve([0.0, 9.0], 0.5)
///     fpe(...).circle_mode(0.3, t)
///
/// Local axioms: AX-1, AX-3, AX-5; A-FP: solutions are carried in the
/// Gaussian family (closed under OU flow).
///
/// The three specializations (docs/PROOFS.md, T-FP-1..3):
///   [orthogonal] Hermite/spectral solution: the OU flow is diagonal in
///                the Hermite basis (orthogonal polynomials of the
///                stationary Gaussian); closed-form mean/variance decay
///   [dual]       forward/backward duality: d/dt E[f] = E[L f] for the
///                backward generator L (verified against quadrature)
///   [quotient]   FP on the circle (quotient of R by the lattice hZ):
///                Fourier modes decay as exp(-D k^2 t); the stationary
///                solution is the quotient Haar (uniform) measure
///
/// CS abstractions derived: PDE solvers for densities, OU processes in
/// score-based diffusion models, spectral methods, mode analysis.

///|
/// OU Fokker-Planck specification: drift -gamma (x - mu), diffusion D,
/// stationary N(mu, sigma^2) with sigma^2 = D / gamma.
pub struct FPESpec {
  mu : Double
  gamma : Double
  d : Double
}

///|
/// Build the spec; stationary sigma = sqrt(d / gamma).
pub fn fpe(mu : Double, gamma : Double, d : Double) -> FPESpec {
  FPESpec::{ mu, gamma, d, }
}

///|
/// Stationary variance sigma^2 = D / gamma.
pub fn FPESpec::stationary_var(self : FPESpec) -> Double {
  self.d / self.gamma
}

///|
/// -------- [orthogonal] spectral/Hermite solution --------
/// A Gaussian state stays Gaussian: m(t) = mu + (m0 - mu) e^{-gamma t},
/// v(t) = s2 + (v0 - s2) e^{-2 gamma t}.  (Diagonal decay of the first
/// two Hermite modes; higher modes decay as e^{-k gamma t}.)
pub fn FPESpec::evolve(
  self : FPESpec,
  state : Array[Double],
  t : Double,
) -> Array[Double] {
  let s2 = self.stationary_var()
  let e1 = @math.exp(-self.gamma * t)
  let e2 = e1 * e1
  [self.mu + (state[0] - self.mu) * e1, s2 + (state[1] - s2) * e2]
}

///|
/// Hermite mode k of a centered Gaussian decays as e^{-k gamma t}.
pub fn FPESpec::hermite_mode(self : FPESpec, k : Int32, t : Double) -> Double {
  @math.exp(-k.to_double() * self.gamma * t)
}

///|
/// KL of the current Gaussian state to the stationary law (the loop's
/// Lyapunov function; T-FP-1: strictly decreasing in t).
pub fn FPESpec::kl_to_stationary(
  self : FPESpec,
  state : Array[Double],
) -> Double {
  let s2 = self.stationary_var()
  let v = Double::max(state[1], 1.0e-12)
  let sigma = Double::sqrt(s2)
  let sp = Double::sqrt(v)
  let dm = state[0] - self.mu
  @math.ln(sigma / sp) + (v + dm * dm) / (2.0 * s2) - 0.5
}

///|
/// -------- [dual] forward/backward duality --------
/// Backward generator L f = -gamma (x - mu) f' + D f''.  Duality:
///   d/dt E_rho[f] = E_rho[L f].
/// Verified in tests for f in {x, x^2} using 3-point Gauss-Hermite.
pub fn FPESpec::backward(
  self : FPESpec,
  df : (Double) -> Double,
  d2f : (Double) -> Double,
  state : Array[Double],
) -> Double {
  let m = state[0]
  let s = Double::sqrt(Double::max(state[1], 1.0e-12))
  @num.gauss_hermite3_shifted(
    z => -self.gamma * (z - self.mu) * df(z) + self.d * d2f(z),
    m,
    s,
  )
}

///|
/// Time derivative of E[f] along the flow, from the closed-form state.
pub fn FPESpec::expectation(
  _self : FPESpec,
  f : (Double) -> Double,
  state : Array[Double],
) -> Double {
  let m = state[0]
  let s = Double::sqrt(Double::max(state[1], 1.0e-12))
  @num.gauss_hermite3_shifted(f, m, s)
}

///|
/// -------- [quotient] FP on the circle R / hZ --------
/// Fourier mode k of a density on the circle decays as exp(-D k^2 t)
/// under the heat flow; the stationary solution is uniform (Haar
/// measure of the quotient group).  Mode frequency omega = 2 pi / h.

///|
/// Mode decay (delegates to the shared numerics kernel).
pub fn circle_mode_decay(
  k : Int32,
  d : Double,
  t : Double,
  h : Double,
) -> Double {
  @num.circle_mode_decay(k, d, t, h)
}

///|
/// Entropy of the perturbed uniform density (delegates to `numerics`).
/// WGF descent => F decreases monotonically in t.
pub fn circle_entropy(a : Double, h : Double) -> Double {
  @num.circle_entropy(a, h)
}
