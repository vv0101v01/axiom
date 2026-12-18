///|
/// ===================================================================
/// Fisher Information Matrix (structure 9 / 10 of the loop).
/// ===================================================================
/// Macro view: the FIM is the loop's metric.  It is the local quadratic
/// form of KL (T-FIM-2), the curvature of MLE's likelihood, the natural
/// gradient metric of Langevin/CD optimization, and Cramer-Rao's dual
/// certificate of estimator quality.
///
/// eDSL: `FisherSpec` selects family + parameters and exposes one method
/// per specialization:
///
///     fisher_spec(.Gaussian1, [0.0, 1.0]).model()
///     fisher_spec(.Gaussian1, [0.0, 1.0]).kl_quadratic([0.01, 0.0])
///
/// Local axioms: AX-2, AX-4 (score covariance exists), plus A-FIM:
/// expectations defining the FIM are absolutely convergent (Gaussian
/// tails).
///
/// The three specializations (docs/PROOFS.md, T-FIM-1..3):
///   [orthogonal] empirical Fisher: outer products of per-sample scores
///                (orthogonal estimating equations) vs the model Fisher
///                (expected Hessian); the information identity
///   [dual]       Legendre duality: F = Hessian of the log-partition in
///                natural coordinates, and Cramer-Rao as the dual bound
///   [quotient]   Fisher metric on the quotient of the symmetric mixture
///                by label switching: the gauge singularity F_aa -> 0 at
///                a = 0 is removed by the quotient coordinate u = a^2
///
/// CS abstractions derived: natural gradient optimization, second-order
/// optimization, model identifiability diagnostics, Cramer-Rao lower
/// bounds for benchmarks.
pub(all) enum FisherFamily {
  Gaussian1 // params [mu, sigma]
  SymMixture2 // params [a, s]: 1/2 N(-a,s^2) + 1/2 N(a,s^2), quotient coord u = a^2
}

///|
/// Fisher information problem.
pub struct FisherSpec {
  family : FisherFamily
  params : Array[Double]
}

///|
/// Build the spec.
pub fn fisher_spec(family : FisherFamily, params : Array[Double]) -> FisherSpec {
  FisherSpec::{ family, params, }
}

///|
/// Monte-Carlo model Fisher for the symmetric mixture (deterministic
/// stream; the integrand is a polynomial-times-Gaussian, so the plain
/// sample average converges fast).
fn FisherSpec::mixture_fisher_numeric(self : FisherSpec) -> @num.Mat {
  let a = self.params[0]
  let s = self.params[1]
  let n = 40000
  let rng = @num.Rng::new(1.0)
  let f = @num.Mat::new(2, 2)
  let mut i = 0
  while i < n {
    let x = if rng.next_uniform() < 0.5 {
      -a + s * rng.next_normal()
    } else {
      a + s * rng.next_normal()
    }
    let ga = mixture_score_a(a, s, x)
    let gs = mixture_score_s(a, s, x)
    f.outer_update(1.0, [ga, gs], [ga, gs])
    i += 1
  }
  let out = @num.Mat::new(2, 2)
  let m = n.to_double()
  let mut r = 0
  while r < 2 {
    let mut c = 0
    while c < 2 {
      out.set(r, c, f.get(r, c) / m)
      c += 1
    }
    r += 1
  }
  out
}

///|
/// -------- [orthogonal] model vs empirical Fisher --------
/// Gaussian score: s_mu = (x-mu)/sigma^2, s_sigma = ((x-mu)^2 - sigma^2)/sigma^3.
/// Model Fisher (information identity): E[s s^T] = -E[Hessian log p]
/// = diag(1/sigma^2, 2/sigma^2) (for (mu, sigma)).  The empirical Fisher averages the
/// outer products over data (or fresh samples).
pub fn FisherSpec::model_fisher(self : FisherSpec) -> @num.Mat {
  match self.family {
    Gaussian1 => {
      let sigma = self.params[1]
      let f = @num.Mat::new(2, 2)
      f.set(0, 0, 1.0 / (sigma * sigma))
      f.set(1, 1, 2.0 / (sigma * sigma))
      f
    }
    SymMixture2 => self.mixture_fisher_numeric()
  }
}

///|
/// Empirical Fisher from data (outer products of per-sample scores).
pub fn FisherSpec::empirical_fisher(
  self : FisherSpec,
  data : Array[Double],
) -> @num.Mat {
  match self.family {
    Gaussian1 => {
      let mu = self.params[0]
      let sigma = self.params[1]
      let s2 = sigma * sigma
      let f = @num.Mat::new(2, 2)
      let mut i = 0
      while i < data.length() {
        let d = data[i] - mu
        let sm = d / s2
        let ss = (d * d - s2) / (s2 * sigma)
        f.set(0, 0, f.get(0, 0) + sm * sm)
        f.set(0, 1, f.get(0, 1) + sm * ss)
        f.set(1, 0, f.get(1, 0) + ss * sm)
        f.set(1, 1, f.get(1, 1) + ss * ss)
        i += 1
      }
      let n = data.length().to_double()
      let out = @num.Mat::new(2, 2)
      let mut r = 0
      while r < 2 {
        let mut c = 0
        while c < 2 {
          out.set(r, c, f.get(r, c) / n)
          c += 1
        }
        r += 1
      }
      out
    }
    SymMixture2 => {
      // empirical Fisher for (a, s) via per-sample mixture scores
      let a = self.params[0]
      let s = self.params[1]
      let f = @num.Mat::new(2, 2)
      let mut i = 0
      while i < data.length() {
        let x = data[i]
        let ga = mixture_score_a(a, s, x)
        let gs = mixture_score_s(a, s, x)
        f.outer_update(1.0, [ga, gs], [ga, gs])
        i += 1
      }
      let n = data.length().to_double()
      let out = @num.Mat::new(2, 2)
      let mut r = 0
      while r < 2 {
        let mut c = 0
        while c < 2 {
          out.set(r, c, f.get(r, c) / n)
          c += 1
        }
        r += 1
      }
      out
    }
  }
}

///|
/// -------- [dual] Legendre duality and Cramer-Rao --------
/// In natural coordinates eta = (mu/sigma^2, -1/(2 sigma^2)) the
/// log-partition A(eta) = -eta1^2/(4 eta2) + 1/2 ln(pi/(-eta2)) has
/// Hessian equal to the FIM in eta; Cramer-Rao: Var(estimator) >= F^{-1}.

///|
/// log-partition of the Gaussian in natural coordinates:
/// A(eta) = log integral exp(eta1 t + eta2 t^2) dt = -eta1^2/(4 eta2)
///          + 1/2 ln(pi / (-eta2)),  eta2 < 0.
pub fn gaussian_log_partition(eta1 : Double, eta2 : Double) -> Double {
  -(eta1 * eta1) / (4.0 * eta2) + 0.5 * @math.ln(@math.PI / -eta2)
}

///|
/// Natural coordinates of N(mu, sigma^2).
pub fn gaussian_natural(mu : Double, sigma : Double) -> Array[Double] {
  [mu / (sigma * sigma), -1.0 / (2.0 * sigma * sigma)]
}

///|
/// Numerical Hessian of A at eta (2x2, central differences).
pub fn partition_hessian(eta1 : Double, eta2 : Double) -> @num.Mat {
  let h = 1.0e-5
  let a0 = gaussian_log_partition(eta1, eta2)
  let a1 = gaussian_log_partition(eta1 + h, eta2)
  let a2 = gaussian_log_partition(eta1 - h, eta2)
  let a3 = gaussian_log_partition(eta1, eta2 + h)
  let a4 = gaussian_log_partition(eta1, eta2 - h)
  let a5 = gaussian_log_partition(eta1 + h, eta2 + h)
  let a6 = gaussian_log_partition(eta1 + h, eta2 - h)
  let a7 = gaussian_log_partition(eta1 - h, eta2 + h)
  let a8 = gaussian_log_partition(eta1 - h, eta2 - h)
  let hess = @num.Mat::new(2, 2)
  hess.set(0, 0, (a1 - 2.0 * a0 + a2) / (h * h))
  hess.set(1, 1, (a3 - 2.0 * a0 + a4) / (h * h))
  hess.set(0, 1, (a5 - a6 - a7 + a8) / (4.0 * h * h))
  hess.set(1, 0, hess.get(0, 1))
  hess
}

///|
/// Cramer-Rao check helper: variance of the sample mean of `data`
/// (unbiased) vs the bound 1 / F_mumu = sigma^2.
pub fn sample_mean_variance(data : Array[Double]) -> Double {
  let m = @num.mean(data)
  let n = data.length().to_double()
  let mut acc = 0.0
  let mut i = 0
  while i < data.length() {
    let d = data[i] - m
    acc += d * d
    i += 1
  }
  acc / (n * (n - 1.0))
}

///|
/// -------- [quotient] Fisher metric on the quotient of the mixture --------
/// Symmetric mixture p_a = phi_s(x-a)/2 + phi_s(x+a)/2 has score
///   d_a log p = -a/s^2 + (x/s^2) tanh(a x / s^2).
/// At a = 0 the model is invariant under a -> -a and F_aa degenerates to
/// 0 (the gauge singularity).  The quotient coordinate u = a^2 has score
///   d_u log p = (d_a log p) / (2 a) -> (x^2 - s^2) / (2 s^4)  (a -> 0),
/// whose information stays finite: the quotient is regular where the
/// gauge is not.

///|
/// Mixture score wrt a.
pub fn mixture_score_a(a : Double, s : Double, x : Double) -> Double {
  -a / (s * s) + x / (s * s) * @math.tanh(a * x / (s * s))
}

///|
/// Mixture score wrt s.
pub fn mixture_score_s(a : Double, s : Double, x : Double) -> Double {
  // d/ds log p with p = phi_s(x-a)/2 + phi_s(x+a)/2
  let w1 = @num.log_normal_pdf(x, -a, s)
  let w2 = @num.log_normal_pdf(x, a, s)
  let lse = @num.logsumexp([w1 - 0.6931471805599453, w2 - 0.6931471805599453])
  // d/ds log phi_s(x-m) = ((x-m)^2 - s^2) / s^3
  let d1 = ((x + a) * (x + a) - s * s) / (s * s * s)
  let d2 = ((x - a) * (x - a) - s * s) / (s * s * s)
  let q1 = @math.exp(w1 - 0.6931471805599453 - lse)
  let q2 = @math.exp(w2 - 0.6931471805599453 - lse)
  // note: component means are -a and +a
  q1 * d1 + q2 * d2
}

///|
/// Sample from the symmetric mixture (deterministic).
fn mixture_sample(a : Double, s : Double, rng : @num.Rng) -> Double {
  if rng.next_uniform() < 0.5 {
    -a + s * rng.next_normal()
  } else {
    a + s * rng.next_normal()
  }
}

///|
/// Monte-Carlo Fisher information I_aa(a) = E[(d_a log p)^2].
pub fn fisher_aa(a : Double, s : Double, n : Int32, seed : Double) -> Double {
  let rng = @num.Rng::new(seed)
  let mut acc = 0.0
  let mut i = 0
  while i < n {
    let x = mixture_sample(a, s, rng)
    let g = mixture_score_a(a, s, x)
    acc += g * g
    i += 1
  }
  acc / n.to_double()
}

///|
/// Monte-Carlo Fisher information in the quotient coordinate u = a^2:
/// I_uu = E[(d_a log p / (2a))^2]  (well-defined limit a -> 0).
pub fn fisher_uu(a : Double, s : Double, n : Int32, seed : Double) -> Double {
  let rng = @num.Rng::new(seed)
  let mut acc = 0.0
  let mut i = 0
  while i < n {
    let x = mixture_sample(a, s, rng)
    let g = mixture_score_a(a, s, x) / (2.0 * a)
    acc += g * g
    i += 1
  }
  acc / n.to_double()
}

///|
/// -------- T-FIM-2: KL as local quadratic form --------
/// KL(N(mu,s^2) || N(mu+dm, (s+ds)^2)) vs 1/2 d^T F d for tiny d.
pub fn FisherSpec::kl_quadratic(
  self : FisherSpec,
  delta : Array[Double],
) -> Double {
  let mu = self.params[0]
  let sigma = self.params[1]
  let kl = @num.gaussian_kl(mu, sigma, mu + delta[0], sigma + delta[1])
  let f = self.model_fisher()
  let q = 0.5 * f.quadratic(delta)
  kl / q
}

///|
/// Cramer-Rao dual certificate: for the Gaussian location family the
/// sample mean has variance sigma^2/n = 1/(n F_mumu) (attains the bound).
pub fn cramer_ratio(data : Array[Double], sigma : Double) -> Double {
  let n = data.length().to_double()
  let var_mean = sample_mean_variance(data)
  let bound = sigma * sigma / n
  var_mean / bound
}
