///|
/// ===================================================================
/// MLE — Maximum Likelihood Estimation (structure 1 / 10 of the loop).
/// ===================================================================
/// Macro view: MLE is the loop's anchor: it feeds ELBO (variational
/// lower bound of the same likelihood), FIM (its curvature), and CD
/// (its negative-phase gradient).  Everything else in the loop is a
/// change of coordinates on the same likelihood surface.
///
/// eDSL: `MLESpec` is a fluent spec of an estimation problem.  High-level
/// syntax it encapsulates (write once, run any algorithm):
///
///     mle_spec(Family::Gaussian, data).with_init([0.0, 1.0]).fit(.Dual)
///
/// Local axioms: AX-1, AX-2 (densities), AX-4 (smoothness), plus
/// A-MLE: SymMixture2 data are centered (the family has mean 0 by
/// construction).
///
/// The three specializations (docs/PROOFS.md, T-MLE-1..4):
///   [orthogonal] cross-fitted Neyman-orthogonal moment estimator
///   [dual]       Legendre/Fenchel duality: MLE = moment matching =
///                argmax of the dual log-partition conjugate A*
///   [quotient]   estimation on the quotient of parameter space by the
///                finite model-symmetry group (label switching, sign),
///                with gauge fixing and quotient coordinates
///
/// CS abstractions derived: empirical risk minimization, Newton
/// solvers, method of moments, symmetric-function canonicalization.

///|
/// Parametric family for the eDSL.
pub(all) enum Family {
  Gaussian // params [mu, sigma]
  Bernoulli // params [p]
  SymMixture2 // params [a, s]: 1/2 N(-a, s^2) + 1/2 N(a, s^2)
}

///|
/// The estimation problem: family + sample + optional initial params.
pub struct MLESpec {
  family : Family
  data : Array[Double]
  init : Array[Double]
}

///|
/// Algorithm selector for `fit`.
pub(all) enum Algo {
  Orthogonal
  Dual
  Quotient
}

///|
/// Smart constructor: build a spec with a data-driven default init.
pub fn mle_spec(family : Family, data : Array[Double]) -> MLESpec {
  let init = match family {
    Gaussian =>
      [@num.mean(data), Double::max(Double::sqrt(@num.variance_mle(data)), 0.1)]
    Bernoulli => [@num.clamp01(@num.mean(data))]
    SymMixture2 => {
      let m2 = @num.mean_of2(data)
      let a0 = Double::max(Double::sqrt(m2 / 2.0), 0.1)
      [a0, a0]
    }
  }
  MLESpec::{ family, data, init, }
}

///|
/// Fluent override of the initial parameters.
pub fn MLESpec::with_init(self : MLESpec, init : Array[Double]) -> MLESpec {
  MLESpec::{ family: self.family, data: self.data, init, }
}

///|
/// Dispatch: run one of the three specializations.
pub fn MLESpec::fit(self : MLESpec, algo : Algo) -> Array[Double] {
  match algo {
    Orthogonal => self.mle_orthogonal()
    Dual => self.mle_dual()
    Quotient => self.mle_quotient()
  }
}

///|
/// Log-likelihood of `params` on the spec's data.
pub fn MLESpec::log_likelihood(
  self : MLESpec,
  params : Array[Double],
) -> Double {
  let mut s = 0.0
  let mut i = 0
  while i < self.data.length() {
    s += self.log_density(self.data[i], params)
    i += 1
  }
  s
}

///|
/// Pointwise log-density of the family at `x`.
pub fn MLESpec::log_density(
  self : MLESpec,
  x : Double,
  params : Array[Double],
) -> Double {
  match self.family {
    // |sigma|, |s| make the model symmetry sigma -> -sigma explicit: the
    // density is constant on sign orbits (this is the group action of AX-6).
    Gaussian => @num.log_normal_pdf(x, params[0], Double::abs(params[1]))
    Bernoulli => @num.log_bernoulli_pmf(x, params[0])
    SymMixture2 => {
      let s = Double::abs(params[1])
      let l1 = @num.log_normal_pdf(x, -params[0], s) - 0.6931471805599453
      let l2 = @num.log_normal_pdf(x, params[0], s) - 0.6931471805599453
      @num.logsumexp([l1, l2])
    }
  }
}

///|
/// -------- [orthogonal] cross-fitted Neyman-orthogonal estimator --------
/// Split the sample by index parity into folds A/B; each fold's moment is
/// evaluated at nuisance estimates computed on the *other* fold, so the
/// plug-in bias enters only at second order (Neyman orthogonality:
/// d/dnuisance E[moment] = 0 at the truth).  Symmetric in the folds.
pub fn MLESpec::mle_orthogonal(self : MLESpec) -> Array[Double] {
  let xs = self.data
  let n = xs.length()
  let even = (n + 1) / 2
  let odd = n / 2
  let a = Array::make(even, 0.0)
  let b = Array::make(odd, 0.0)
  let mut ea = 0
  let mut ob = 0
  let mut i = 0
  while i < n {
    if i % 2 == 0 {
      a[ea] = xs[i]
      ea += 1
    } else {
      b[ob] = xs[i]
      ob += 1
    }
    i += 1
  }
  match self.family {
    Gaussian => {
      let mu_a = @num.mean(a)
      let mu_b = @num.mean(b)
      let s2_b = @num.variance_about(b, mu_a)
      let s2_a = @num.variance_about(a, mu_b)
      [0.5 * (mu_a + mu_b), Double::sqrt(0.5 * (s2_a + s2_b))]
    }
    Bernoulli => [@num.clamp01(@num.mean(xs))]
    SymMixture2 => {
      // cross-fit centering: fold moments about the *other* fold's mean
      let ca = @num.mean(a) - @num.mean(b)
      let cb = @num.mean(b) - @num.mean(a)
      let m2 = 0.5 * (@num.variance_about(a, cb) + @num.variance_about(b, ca))
      let m4 = 0.5 * (@num.moment_about4(a, cb) + @num.moment_about4(b, ca))
      solve_moments(m2, m4)
    }
  }
}

///|
/// -------- [dual] Legendre/Fenchel duality: MLE = moment matching --------
/// For an exponential family p_theta = exp(theta.T(x) - A(theta)),
///   theta_hat = grad A*(T_bar),  equivalently  grad A(theta_hat) = T_bar.
/// We therefore solve the dual moment system grad A(theta) = T_bar by
/// Newton (finite-difference Jacobian, numerics Mat::solve).  Gaussian and
/// Bernoulli additionally expose the closed-form conjugate.
pub fn MLESpec::mle_dual(self : MLESpec) -> Array[Double] {
  match self.family {
    Gaussian => {
      // moment matching = grad A* of the natural parameter (mu/s^2, -1/2s^2)
      let m1 = @num.mean(self.data)
      let m2 = @num.mean_of2(self.data)
      [m1, Double::sqrt(Double::max(m2 - m1 * m1, 1.0e-12))]
    }
    Bernoulli => {
      let m1 = @num.clamp01(@num.mean(self.data))
      [m1]
    }
    SymMixture2 => {
      let m2 = @num.mean_of2(self.data)
      let m4 = @num.mean_of4(self.data)
      solve_moments(m2, m4)
    }
  }
}

///|
/// Natural parameter of the Bernoulli dual: theta = grad A*(p) = logit(p).
pub fn bernoulli_natural(p : Double) -> Double {
  @math.ln(p / (1.0 - p))
}

///|
/// Newton solve of the dual moment system for SymMixture2:
///   m2 = a^2 + s^2,  m4 = a^4 + 6 a^2 s^2 + 3 s^4.
/// Optimization: 2x2 finite-difference Jacobian solved with the LU kernel;
/// warm start from the quadratic-formula guess (usually 1-2 iterations).
pub fn solve_moments(m2 : Double, m4 : Double) -> Array[Double] {
  // closed-form guess from 2 v^2 - 4 m2 v + (m4 - m2^2) = 0, v = s^2
  let disc = 2.0 * (3.0 * m2 * m2 - m4)
  let v0 = if disc > 0.0 { m2 - Double::sqrt(disc) / 2.0 } else { m2 / 2.0 }
  let s0 = Double::sqrt(Double::max(v0, 1.0e-9))
  let a0 = Double::sqrt(Double::max(m2 - v0, 1.0e-9))
  let mut p = [a0, s0]
  let mut iter = 0
  let mut done = false
  while !done && iter < 50 {
    let r = moment_residual(m2, m4, p)
    if @num.norm2(r) < 1.0e-13 {
      done = true
    } else {
      let j = moment_jacobian(m2, m4, p)
      match j.solve(@num.scale(-1.0, r)) {
        Some(delta) => {
          p = @num.add(p, delta)
          p[0] = Double::abs(p[0])
          p[1] = Double::max(Double::abs(p[1]), 1.0e-9)
        }
        None => done = true
      }
    }
    iter += 1
  }
  p
}

///|
fn moment_residual(
  m2 : Double,
  m4 : Double,
  p : Array[Double],
) -> Array[Double] {
  let u = p[0] * p[0]
  let v = p[1] * p[1]
  [m2 - (u + v), m4 - (u * u + 6.0 * u * v + 3.0 * v * v)]
}

///|
fn moment_jacobian(m2 : Double, m4 : Double, p : Array[Double]) -> @num.Mat {
  let h = 1.0e-6
  let r0 = moment_residual(m2, m4, p)
  let pa = [p[0] + h, p[1]]
  let ps = [p[0], p[1] + h]
  let ra = moment_residual(m2, m4, pa)
  let rs = moment_residual(m2, m4, ps)
  let j = @num.Mat::new(2, 2)
  j.set(0, 0, (ra[0] - r0[0]) / h)
  j.set(1, 0, (ra[1] - r0[1]) / h)
  j.set(0, 1, (rs[0] - r0[0]) / h)
  j.set(1, 1, (rs[1] - r0[1]) / h)
  j
}

///|
/// -------- [quotient] estimation on the quotient by model symmetries --------
/// The likelihood is constant on orbits of the finite model-symmetry group
/// G (AX-6): Gaussian sign flip s -> -s; SymMixture2 label switch a -> -a;
/// Bernoulli has no nontrivial model symmetry (its Z2 acts jointly on data
/// and parameter).  The estimator returns the canonical representative
/// (gauge fixed fundamental domain); `quotient_coords` are the invariant
/// symmetric polynomials that identify the quotient point itself.
pub fn MLESpec::mle_quotient(self : MLESpec) -> Array[Double] {
  let raw = self.mle_dual()
  self.gauge_fix(raw)
}

///|
/// Gauge fixing: canonical representative of the orbit.
pub fn MLESpec::gauge_fix(
  self : MLESpec,
  params : Array[Double],
) -> Array[Double] {
  match self.family {
    Gaussian => [params[0], Double::max(Double::abs(params[1]), 1.0e-9)]
    Bernoulli => [@num.clamp01(params[0])]
    SymMixture2 =>
      [Double::abs(params[0]), Double::max(Double::abs(params[1]), 1.0e-9)]
  }
}

///|
/// Nontrivial group element of the model symmetry group.
pub fn MLESpec::orbit_relabel(
  self : MLESpec,
  params : Array[Double],
) -> Array[Double] {
  match self.family {
    Gaussian => [params[0], -params[1]]
    Bernoulli => [params[0]]
    SymMixture2 => [-params[0], params[1]]
  }
}

///|
/// Quotient coordinates: invariant polynomials of the orbit.
pub fn MLESpec::quotient_coords(
  self : MLESpec,
  params : Array[Double],
) -> Array[Double] {
  match self.family {
    Gaussian => [params[0], params[1] * params[1]]
    Bernoulli => [params[0]]
    SymMixture2 => [params[0] * params[0], params[1] * params[1]]
  }
}
