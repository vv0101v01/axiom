///|
/// ===================================================================
/// Score Matching (structure 5 / 10 of the loop).
/// ===================================================================
/// Macro view: score matching is the loop's partition-function-free
/// learning node: it estimates the score field s = grad log p without
/// ever evaluating Z, feeding Langevin dynamics (which needs only the
/// score) and Fisher information (the score covariance).
///
/// eDSL: `ScoreModel` is a score-field model with a fluent fit pipeline:
///
///     score_model(0.0, 1.0).fit(.Orthogonal, data, 200)
///     score_model(0.0, 1.0).score(x)
///
/// Model family: Gaussian score s(x) = -(x - mu) / sigma^2.
///
/// Local axioms: AX-4 (integration by parts without boundary term — this
/// is what makes the Hyvarinen objective normalizer-free).
///
/// The three specializations (docs/PROOFS.md, T-SCORE-1..3):
///   [orthogonal] Hyvarinen objective: the normalizer direction of the
///                density is annihilated by integration by parts, so the
///                loss is orthogonal to log Z; gradient descent on
///                (mu, ln sigma)
///   [dual]       denoising score matching: the score of the noise-
///                perturbed manifold (Gaussian noise tau) equals the
///                clean score of the convolution N(mu, sigma^2 + tau^2)
///                (Vincent duality)
///   [quotient]   constrained fit on the fixed-point family of the sign
///                group (even densities -> odd scores): mu = 0 gauge
///
/// CS abstractions derived: implicit generative models without
/// normalizers, denoising autoencoders, diffusion-model denoising
/// scores, equivariant networks.

///|
/// Gaussian score model.
pub struct ScoreModel {
  mu : Double
  sigma : Double
}

///|
/// Smart constructor (the eDSL entry).
pub fn score_model(mu : Double, sigma : Double) -> ScoreModel {
  ScoreModel::{ mu, sigma: Double::max(sigma, 1.0e-9), }
}

///|
/// Algorithm selector.
pub(all) enum Fit {
  Orthogonal
  Dual
  Quotient
}

///|
/// The score s(x) = d/dx log p(x) = -(x - mu) / sigma^2.
pub fn ScoreModel::score(self : ScoreModel, x : Double) -> Double {
  -(x - self.mu) / (self.sigma * self.sigma)
}

///|
/// d/dx s(x) = -1 / sigma^2.
pub fn ScoreModel::score_div(self : ScoreModel) -> Double {
  -1.0 / (self.sigma * self.sigma)
}

///|
/// Hyvarinen loss of one point: 1/2 |s|^2 + div s (up to the constant
/// that integration by parts removes).
pub fn ScoreModel::hyvarinen_point(self : ScoreModel, x : Double) -> Double {
  let s = self.score(x)
  0.5 * s * s + self.score_div()
}

///|
/// Empirical Hyvarinen loss.
pub fn ScoreModel::hyvarinen_loss(
  self : ScoreModel,
  data : Array[Double],
) -> Double {
  let mut acc = 0.0
  let mut i = 0
  while i < data.length() {
    acc += self.hyvarinen_point(data[i])
    i += 1
  }
  acc / data.length().to_double()
}

///|
/// Dispatch.
pub fn ScoreModel::fit(
  _self : ScoreModel,
  how : Fit,
  data : Array[Double],
  iters : Int32,
) -> ScoreModel {
  match how {
    Orthogonal => fit_hyvarinen(data, iters)
    Dual => fit_dsm(data, 0.5, data.length(), 1.0, iters, 0.05)
    Quotient => fit_quotient(data, iters)
  }
}

///|
/// -------- [orthogonal] Hyvarinen block coordinate minimization --------
/// J(mu, sigma) = E[(x-mu)^2] / (2 sigma^4) - 1/sigma^2.  Conditional on
/// sigma^2 the objective is quadratic in mu (minimizer xbar); conditional
/// on mu it is quadratic in the precision 1/sigma^2 (minimizer
/// sigma^2 = E[(x-mu)^2]).  Alternating the two closed-form steps is
/// monotone and reaches the population minimizer: the true score
/// (T-SCORE-1).  J never mentions Z.
pub fn fit_hyvarinen(data : Array[Double], iters : Int32) -> ScoreModel {
  let mut mu = 0.0
  let mut sigma = 1.0
  let mut it = 0
  let n = if iters < 1 { 1 } else { iters }
  while it < n {
    // exact conditional minimizer in mu
    mu = @num.mean(data)
    // exact conditional minimizer in sigma (precision form)
    sigma = Double::sqrt(Double::max(@num.variance_about(data, mu), 1.0e-12))
    it += 1
  }
  score_model(mu, sigma)
}

///|
/// -------- [dual] denoising score matching --------
/// Noise-convolved target: x~ = x + tau z.  The population optimum of
///   E[( s(x~) + (x~ - x)/tau^2 )^2]
/// over the Gaussian family is the score of N(mu, sigma_data^2 + tau^2)
/// (Vincent 2011 duality: DSM = Fisher divergence to the smoothed
/// density + const).  Optimized on (mu, lambda) with analytic gradients
/// of the sampled objective.
pub fn fit_dsm(
  data : Array[Double],
  tau : Double,
  n : Int32,
  seed : Double,
  iters : Int32,
  step : Double,
) -> ScoreModel {
  let rng = @num.Rng::new(seed)
  // fixed common-random-number noise draws: deterministic objective
  let eps = rng.next_normals(n)
  // non-trivial start: the optimization must find the smoothed score
  let mut mu = 0.0
  let mut lam = 0.0
  let mut it = 0
  while it < iters {
    let sigma = @math.exp(lam)
    let s2 = sigma * sigma
    let mut g_mu = 0.0
    let mut g_lam = 0.0
    let mut i = 0
    while i < n {
      let xi = data[i % data.length()]
      let e = eps[i]
      let xt = xi + tau * e
      // residual r = (xt - mu)/sigma^2 - e/tau
      let r = (xt - mu) / s2 - e / tau
      g_mu += r * (-1.0 / s2)
      // dr/dlambda = -2 (xt - mu)/sigma^2
      g_lam += r * (-2.0 * (xt - mu) / s2)
      i += 1
    }
    g_mu *= 2.0 / n.to_double()
    g_lam *= 2.0 / n.to_double()
    mu -= step * g_mu
    lam -= step * g_lam
    it += 1
  }
  score_model(mu, @math.exp(lam))
}

///|
/// Sampled DSM objective (for tests/inspection).
pub fn ScoreModel::dsm_loss(
  self : ScoreModel,
  data : Array[Double],
  tau : Double,
  n : Int32,
  seed : Double,
) -> Double {
  let rng = @num.Rng::new(seed)
  let mut acc = 0.0
  let mut i = 0
  while i < n {
    let xi = data[i % data.length()]
    let xt = xi + tau * rng.next_normal()
    let r = self.score(xt) + (xt - xi) / (tau * tau)
    acc += r * r
    i += 1
  }
  acc / n.to_double()
}

///|
/// -------- [quotient] constrained fit on the sign quotient --------
/// For even densities the score is odd; the quotient by the sign group
/// (AX-6) is the fixed-point family mu = 0.  Restricting the fit to it
/// costs nothing at symmetric data and enforces s(-x) = -s(x) exactly.
pub fn fit_quotient(data : Array[Double], _iters : Int32) -> ScoreModel {
  // closed form on the gauge slice mu = 0: sigma^2 = E[x^2]
  let sigma = Double::sqrt(Double::max(@num.mean_of2(data), 1.0e-12))
  score_model(0.0, sigma)
}
