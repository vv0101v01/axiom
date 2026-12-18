///|
/// ===================================================================
/// KL — Kullback-Leibler divergence (structure 3 / 10 of the loop).
/// ===================================================================
/// Macro view: KL is the loop's currency.  ELBO = -KL - entropy gap;
/// MLE minimizes empirical KL; score matching minimizes a Fisher
/// divergence that upper-bounds KL; Langevin/Fokker-Planck flow KL to
/// zero; the Fisher metric is its local quadratic form (T-FIM-2).
///
/// eDSL: `KLSpec` pairs two reference measures and exposes one method per
/// specialization — high-level syntax:
///
///     kl_spec(g1(0.0, 1.0), g1(1.0, 2.0)).analytic()
///     kl_spec(p, q).mc_orthogonal(10000, 1.0)
///
/// Local axioms: AX-1..AX-3 (measure, densities, Fubini).
///
/// The three specializations (docs/PROOFS.md, T-KL-1..4):
///   [orthogonal] cross-fitted control-variate Monte-Carlo estimator
///                (L2-orthogonal projection of the integrand on the
///                mean-zero basis {x-mu, (x-mu)^2 - sigma^2})
///   [dual]       Donsker-Varadhan variational formula
///                KL = sup_f E_p[f] - log E_q[e^f] over quadratic f
///   [quotient]   divergence on the quotient by label switching (mixture
///                orbits) and by the affine group (scale-location
///                canonical form of Gaussian KL)
///
/// CS abstractions derived: f-divergence losses, knowledge distillation
/// objectives, information bottleneck, distribution regression tests.

///|
/// 1-D Gaussian reference measure N(mu, sigma^2), sigma > 0.
pub(all) struct G1 {
  mu : Double
  sigma : Double
}

///|
/// Smart constructor with sigma clamp.
pub fn g1(mu : Double, sigma : Double) -> G1 {
  G1::{ mu, sigma: Double::max(sigma, 1.0e-9), }
}

///|
/// 2-component Gaussian mixture w N(m1,s1^2) + (1-w) N(m2,s2^2).
pub(all) struct Mix2 {
  m1 : Double
  m2 : Double
  s1 : Double
  s2 : Double
  w : Double
}

///|
/// The divergence problem: D(p || q).
pub(all) struct KLSpec {
  p : G1
  q : G1
}

///|
/// Build the spec (high-level entry of the eDSL).
pub fn kl_spec(p : G1, q : G1) -> KLSpec {
  KLSpec::{ p, q, }
}

///|
/// Log-density of a Gaussian.
pub fn G1::log_pdf(self : G1, x : Double) -> Double {
  @num.log_normal_pdf(x, self.mu, self.sigma)
}

///|
/// -------- analytic reference formula --------
/// KL(p||q) = ln(sq/sp) + (sp^2 + (mp-mq)^2) / (2 sq^2) - 1/2.
pub fn KLSpec::analytic(self : KLSpec) -> Double {
  @num.gaussian_kl(self.p.mu, self.p.sigma, self.q.mu, self.q.sigma)
}

///|
/// -------- [orthogonal] cross-fitted control-variate MC estimator --------
/// h(x) = log p(x) - log q(x); the basis g = [x-mp, (x-mp)^2 - sp^2] has
/// E_p g = 0 (orthogonal to constants), so h - beta.g is unbiased for any
/// beta; beta is fitted on the opposite fold (cross-fitting keeps the
/// estimator unbiased) and chosen by least squares = L2 projection.
pub fn KLSpec::mc_orthogonal(self : KLSpec, n : Int32, seed : Double) -> Double {
  let rng = @num.Rng::new(seed)
  let half = n / 2
  let xs = rng.normals(n, self.p.mu, self.p.sigma)
  let hs = Array::make(n, 0.0)
  let g1s = Array::make(n, 0.0)
  let g2s = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    let x = xs[i]
    hs[i] = self.p.log_pdf(x) - self.q.log_pdf(x)
    let d = x - self.p.mu
    g1s[i] = d
    g2s[i] = d * d - self.p.sigma * self.p.sigma
    i += 1
  }
  // direction A -> B and B -> A, averaged
  let beta_ab = fit_beta(hs, g1s, g2s, 0, half)
  let beta_ba = fit_beta(hs, g1s, g2s, half, n)
  let mut est_ab = 0.0
  let mut est_ba = 0.0
  let mut j = half
  while j < n {
    est_ab += hs[j] - beta_ab[0] * g1s[j] - beta_ab[1] * g2s[j]
    j += 1
  }
  let mut k = 0
  while k < half {
    est_ba += hs[k] - beta_ba[0] * g1s[k] - beta_ba[1] * g2s[k]
    k += 1
  }
  let m = half.to_double()
  0.5 * (est_ab / m + est_ba / m)
}

///|
/// Least-squares projection coefficients of h on [g1, g2] over [lo, hi).
fn fit_beta(
  hs : Array[Double],
  g1s : Array[Double],
  g2s : Array[Double],
  lo : Int32,
  hi : Int32,
) -> Array[Double] {
  let m = (hi - lo).to_double()
  let mut hh1 = 0.0
  let mut hh2 = 0.0
  let mut c11 = 0.0
  let mut c12 = 0.0
  let mut c22 = 0.0
  let mut i = lo
  while i < hi {
    hh1 += hs[i] * g1s[i]
    hh2 += hs[i] * g2s[i]
    c11 += g1s[i] * g1s[i]
    c12 += g1s[i] * g2s[i]
    c22 += g2s[i] * g2s[i]
    i += 1
  }
  hh1 /= m
  hh2 /= m
  c11 /= m
  c12 /= m
  c22 /= m
  // solve the 2x2 normal equations (explicit inverse; well-conditioned here)
  let det = c11 * c22 - c12 * c12
  if Double::abs(det) < 1.0e-15 {
    [0.0, 0.0]
  } else {
    [(hh1 * c22 - hh2 * c12) / det, (hh2 * c11 - hh1 * c12) / det]
  }
}

///|
/// -------- [dual] Donsker-Varadhan variational formula --------
/// KL(p||q) = sup_f  E_p[f] - log E_q[exp f].
/// Optimizing over f(x) = a + b x + c x^2 (a drops out: J is invariant),
/// the supremum is attained at f* = log p/q and equals the analytic KL.
/// Optimization: closed-form Gaussian partition function
/// E_q exp(bx + cx^2) with pole guard alpha = 1/(2 sq^2) - c > 0, and a
/// backtracking line search (the objective is concave but not uniformly
/// smooth near the pole, so a fixed step can diverge).
pub fn KLSpec::dual_dv(self : KLSpec, iters : Int32) -> Double {
  let mut b = 0.0
  let mut c = 0.0
  let mut step = 0.2
  let mut it = 0
  while it < iters {
    let gb = self.dv_grad_b(b, c)
    let gc = self.dv_grad_c(b, c)
    let j0 = self.dv_value(b, c)
    let mut accepted = false
    let mut tries = 0
    let mut s = step
    while !accepted && tries < 30 {
      let b1 = b + s * gb
      let c1 = c + s * gc
      let alpha1 = 1.0 / (2.0 * self.q.sigma * self.q.sigma) - c1
      if alpha1 < 1.0e-9 {
        s *= 0.5
      } else if self.dv_value(b1, c1) >= j0 {
        b = b1
        c = c1
        accepted = true
        step = Double::min(s * 1.5, 2.0)
      } else {
        s *= 0.5
      }
      tries += 1
    }
    if !accepted {
      it = iters // stalled at machine precision
    }
    it += 1
  }
  self.dv_value(b, c)
}

///|
/// DV objective at (b, c) with a = 0.
pub fn KLSpec::dv_value(self : KLSpec, b : Double, c : Double) -> Double {
  let e_p_f = b * self.p.mu +
    c * (self.p.sigma * self.p.sigma + self.p.mu * self.p.mu)
  e_p_f - self.dv_log_part(b, c)
}

///|
/// log E_q[exp(b x + c x^2)] in closed form.
fn KLSpec::dv_log_part(self : KLSpec, b : Double, c : Double) -> Double {
  let sq = self.q.sigma
  let alpha = 1.0 / (2.0 * sq * sq) - c
  let t = b + self.q.mu / (sq * sq)
  0.5 * @math.ln(@math.PI / alpha) -
  @math.ln(2.5066282746310002 * sq) +
  t * t / (4.0 * alpha) -
  self.q.mu * self.q.mu / (2.0 * sq * sq)
}

///|
/// d/db of the DV objective = mu_p - E_f[x].
fn KLSpec::dv_grad_b(self : KLSpec, b : Double, c : Double) -> Double {
  let sq = self.q.sigma
  let alpha = 1.0 / (2.0 * sq * sq) - c
  self.p.mu - (b + self.q.mu / (sq * sq)) / (2.0 * alpha)
}

///|
/// d/dc of the DV objective = E_p[x^2] - E_f[x^2].
/// Under the tilted measure the law is Gaussian with mean t/(2 alpha) and
/// variance 1/(2 alpha), hence E_f[x^2] = 1/(2 alpha) + t^2/(4 alpha^2).
fn KLSpec::dv_grad_c(self : KLSpec, b : Double, c : Double) -> Double {
  let sq = self.q.sigma
  let alpha = 1.0 / (2.0 * sq * sq) - c
  let t = b + self.q.mu / (sq * sq)
  let ef_x2 = 0.5 / alpha + t * t / (4.0 * alpha * alpha)
  self.p.sigma * self.p.sigma + self.p.mu * self.p.mu - ef_x2
}

///|
/// The exact DV optimizer f* = log p / q as (b*, c*) — used in tests to
/// certify tightness of the dual bound.
pub fn KLSpec::dv_optimum(self : KLSpec) -> Array[Double] {
  let sp = self.p.sigma
  let sq = self.q.sigma
  [
    self.p.mu / (sp * sp) - self.q.mu / (sq * sq),
    1.0 / (2.0 * sq * sq) - 1.0 / (2.0 * sp * sp),
  ]
}

///|
/// -------- [quotient] divergence on quotient spaces --------
/// (a) Affine canonicalization: under the joint action
/// (mu, sigma) -> (k mu + c, k sigma) of the affine group on both
/// arguments, KL is invariant; the quotient coordinates are
/// (delta_mu / sigma_q, sigma_p / sigma_q).
pub fn KLSpec::quotient_invariants(self : KLSpec) -> Array[Double] {
  [(self.p.mu - self.q.mu) / self.q.sigma, self.p.sigma / self.q.sigma]
}

///|
/// (b) Label-switching orbit for mixtures: quotient KL is the minimum
/// over the relabeling orbit of q.  Common random numbers make the
/// comparison of the two orbit points deterministic.
pub fn orbit_kl_mix(p : Mix2, q : Mix2, n : Int32, seed : Double) -> Double {
  let rng = @num.Rng::new(seed)
  let xs = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    xs[i] = mix2_sample(p, rng)
    i += 1
  }
  orbit_kl_mix_from(xs, p, q)
}

///|
/// Quotient KL on a fixed empirical sample: the estimator is a function
/// of the empirical measure only, so relabeling p or q can change it only
/// through the pointwise densities (which are label-invariant up to fp
/// reordering).  This is the constructive content of T-KL-4.
pub fn orbit_kl_mix_from(xs : Array[Double], p : Mix2, q : Mix2) -> Double {
  let mut s_direct = 0.0
  let mut s_swap = 0.0
  let mut i = 0
  while i < xs.length() {
    let x = xs[i]
    let lp = mix2_log_pdf(p, x)
    s_direct += lp - mix2_log_pdf(q, x)
    s_swap += lp - mix2_log_pdf(mix2_swap(q), x)
    i += 1
  }
  let m = xs.length().to_double()
  Double::min(s_direct / m, s_swap / m)
}

///|
/// Swap the labels of a mixture (the Z2 quotient action).
pub fn mix2_swap(q : Mix2) -> Mix2 {
  Mix2::{ m1: q.m2, m2: q.m1, s1: q.s2, s2: q.s1, w: 1.0 - q.w, }
}

///|
/// Mixture log-density.
pub fn mix2_log_pdf(q : Mix2, x : Double) -> Double {
  let l1 = @num.log_normal_pdf(x, q.m1, q.s1) + @math.ln(q.w)
  let l2 = @num.log_normal_pdf(x, q.m2, q.s2) + @math.ln(1.0 - q.w)
  @num.logsumexp([l1, l2])
}

///|
/// Deterministic mixture sampler.
fn mix2_sample(q : Mix2, rng : @num.Rng) -> Double {
  if rng.next_uniform() < q.w {
    q.m1 + q.s1 * rng.next_normal()
  } else {
    q.m2 + q.s2 * rng.next_normal()
  }
}
