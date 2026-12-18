///|
/// ===================================================================
/// ELBO — Evidence Lower Bound (structure 2 / 10 of the loop).
/// ===================================================================
/// Macro view: ELBO is the loop's bridge from likelihood (MLE) to
/// divergence geometry: ELBO(q) = log p(x) - KL(q || posterior), so
/// variational inference is KL minimization in disguise (the loop's
/// first duality theorem, T-ELBO-1).
///
/// eDSL: `VIProblem` (1-D conjugate Gaussian model) and `VIProblem2`
/// (exchangeable 2-latent model for the quotient specialization).
/// High-level syntax:
///
///     vi_problem(x=2.0, tau=1.0, sigma=0.8).guide(mu, s).elbo()
///     vi_problem(...).optimize(.Dual)
///
/// Model:  z ~ N(0, tau^2),  x | z ~ N(z, sigma^2).
/// Posterior: z | x ~ N(m*, s*^2),  1/s*^2 = 1/tau^2 + 1/sigma^2.
///
/// Local axioms: AX-1..AX-3; A-ELBO: the guide family is the full
/// Gaussian family in the 1-D case and the *shared-parameter* Gaussian
/// family in the symmetric 2-D case (the quotient family).
///
/// The three specializations (docs/PROOFS.md, T-ELBO-1..4):
///   [orthogonal] reparameterized (pathwise) gradients with mean-zero
///                Gaussian control variates (L2-orthogonal projection)
///   [dual]       Fenchel/Lagrange duality: sup over the guide family of
///                the ELBO equals the log-evidence (tightness of the bound)
///   [quotient]   ELBO on the quotient by the swap group of exchangeable
///                latents: orbit-invariance and the symmetric optimum
///
/// CS abstractions derived: variational autoencoders, black-box VI,
/// reparameterization gradients, variance-reduced stochastic optimization.

///|
/// 1-D conjugate VI problem.
pub struct VIProblem {
  x : Double
  tau : Double
  sigma : Double
}

///|
/// Build the problem.
pub fn vi_problem(x : Double, tau : Double, sigma : Double) -> VIProblem {
  VIProblem::{ x, tau, sigma, }
}

///|
/// Exact posterior parameters [m*, s*] (analytic reference).
pub fn VIProblem::posterior(self : VIProblem) -> Array[Double] {
  let prec = 1.0 / (self.tau * self.tau) + 1.0 / (self.sigma * self.sigma)
  let s2 = 1.0 / prec
  [s2 * self.x / (self.sigma * self.sigma), Double::sqrt(s2)]
}

///|
/// log p(x) = log N(x | 0, tau^2 + sigma^2) — the evidence.
pub fn VIProblem::log_evidence(self : VIProblem) -> Double {
  @num.log_normal_pdf(
    self.x,
    0.0,
    Double::sqrt(self.tau * self.tau + self.sigma * self.sigma),
  )
}

///|
/// Closed-form ELBO of guide q = N(mu, s^2):
///   E_q[log p(x|z)] + E_q[log p(z)] + H(q).
pub fn VIProblem::elbo(self : VIProblem, mu : Double, s : Double) -> Double {
  let e_lik = -0.918938533204672742 -
    @math.ln(self.sigma) -
    ((self.x - mu) * (self.x - mu) + s * s) / (2.0 * self.sigma * self.sigma)
  let e_pri = -0.918938533204672742 -
    @math.ln(self.tau) -
    (mu * mu + s * s) / (2.0 * self.tau * self.tau)
  let entropy = 0.918938533204672742 + @math.ln(s) + 0.5
  e_lik + e_pri + entropy
}

///|
/// T-ELBO-1 identity: ELBO = log p(x) - KL(q || posterior).
pub fn VIProblem::elbo_gap(self : VIProblem, mu : Double, s : Double) -> Double {
  let post = self.posterior()
  @num.gaussian_kl(mu, s, post[0], post[1])
}

///|
/// Analytic gradient of the ELBO wrt (mu, s).
pub fn VIProblem::elbo_grad(
  self : VIProblem,
  mu : Double,
  s : Double,
) -> Array[Double] {
  let d_mu = (self.x - mu) / (self.sigma * self.sigma) -
    mu / (self.tau * self.tau)
  let d_s = -s / (self.sigma * self.sigma) - s / (self.tau * self.tau) + 1.0 / s
  [d_mu, d_s]
}

///|
/// -------- [orthogonal] reparameterized gradient with control variates --------
/// Pathwise: z = mu + s eps, eps ~ N(0,1); the gradient estimator is
///   g_mu = (x - z)/sigma^2 - z/tau^2,
///   g_s  = g_mu * eps + 1/s          (the entropy term H(q) = ln s + 1/2
///                                      differentiates analytically)
/// The basis {eps, eps^2 - 1} is mean-zero under N(0,1) (orthogonal to
/// constants), and the least-squares projection coefficients are known in
/// closed form for Gaussian targets; subtracting them leaves the estimate
/// unbiased with strictly lower variance.
pub fn VIProblem::grad_orthogonal(
  self : VIProblem,
  mu : Double,
  s : Double,
  n : Int32,
  seed : Double,
) -> Array[Double] {
  let rng = @num.Rng::new(seed)
  let mut gm = 0.0
  let mut gs = 0.0
  // projection moments of g_s against {eps, eps^2-1} computed on the fly
  let mut c1 = 0.0
  let mut c2 = 0.0
  let mut v1 = 0.0
  let mut v2 = 0.0
  let mut v12 = 0.0
  let mut eh1 = 0.0
  let mut eh2 = 0.0
  let mut i = 0
  while i < n {
    let e = rng.next_normal()
    let z = mu + s * e
    let g_mu = (self.x - z) / (self.sigma * self.sigma) -
      z / (self.tau * self.tau)
    let g_s = g_mu * e + 1.0 / s
    gm += g_mu
    gs += g_s
    let h1 = e
    let h2 = e * e - 1.0
    c1 += g_s * h1
    c2 += g_s * h2
    v1 += h1 * h1
    v2 += h2 * h2
    v12 += h1 * h2
    eh1 += h1
    eh2 += h2
    i += 1
  }
  let m = n.to_double()
  gm /= m
  gs /= m
  c1 /= m
  c2 /= m
  v1 /= m
  v2 /= m
  v12 /= m
  // 2x2 normal equations for the control-variate coefficients of g_s
  let det = v1 * v2 - v12 * v12
  if Double::abs(det) > 1.0e-15 {
    let b1 = (c1 * v2 - c2 * v12) / det
    let b2 = (c2 * v1 - c1 * v12) / det
    gs -= b1 * eh1 / m + b2 * eh2 / m
  }
  [gm, gs]
}

///|
/// -------- [dual] Fenchel duality: sup_q ELBO = log p(x) --------
/// The supremum of the bound over the guide family is the log-evidence
/// (the bound is tight exactly at q = posterior).  Newton's method on the
/// natural coordinates (mu, lambda = ln s) of the dual problem; the
/// Hessian is evaluated by central differences and solved with the LU
/// kernel of `numerics` (2x2).
pub fn VIProblem::optimize_dual(
  self : VIProblem,
  iters : Int32,
) -> Array[Double] {
  let mut mu = 0.0
  let mut lam = 0.0
  let mut it = 0
  while it < iters {
    let s = @math.exp(lam)
    let g = self.elbo_grad(mu, s)
    // gradient wrt (mu, lam): chain rule d lam -> s
    let gl = [g[0], g[1] * s]
    let h = 1.0e-6
    let g_mu = self.elbo_grad(mu + h, s)
    let g_lam = self.elbo_grad(mu, @math.exp(lam + h))
    let j = @num.Mat::new(2, 2)
    j.set(0, 0, (g_mu[0] - g[0]) / h)
    j.set(1, 0, (g_mu[1] * s - g[1] * s) / h)
    j.set(0, 1, (g_lam[0] - g[0]) / h)
    j.set(1, 1, (g_lam[1] * @math.exp(lam + h) - g[1] * s) / h)
    match j.solve(@num.scale(-1.0, gl)) {
      Some(delta) => {
        mu += delta[0]
        lam += delta[1]
      }
      None => it = iters
    }
    it += 1
  }
  [mu, @math.exp(lam)]
}

///|
/// -------- [quotient] ELBO on the quotient by the swap group --------
/// Two exchangeable latents z1, z2 with identical priors and identical
/// observations: the posterior is swap-invariant.  The quotient guide
/// family shares (mu, s) across latents; ELBO is constant on orbits and
/// the symmetric optimum is the quotient optimum.
pub struct VIProblem2 {
  x1 : Double
  x2 : Double
  tau : Double
  sigma : Double
}

///|
/// Build the 2-latent problem.
pub fn vi_problem2(
  x1 : Double,
  x2 : Double,
  tau : Double,
  sigma : Double,
) -> VIProblem2 {
  VIProblem2::{ x1, x2, tau, sigma, }
}

///|
/// ELBO of the mean-field guide N(mu1,s1^2) x N(mu2,s2^2).
pub fn VIProblem2::elbo(
  self : VIProblem2,
  mu1 : Double,
  s1 : Double,
  mu2 : Double,
  s2 : Double,
) -> Double {
  let e1 = vi_problem(self.x1, self.tau, self.sigma).elbo(mu1, s1)
  let e2 = vi_problem(self.x2, self.tau, self.sigma).elbo(mu2, s2)
  e1 + e2
}

///|
/// Orbit under the swap group (AX-6).
pub fn swap_guide(
  mu1 : Double,
  s1 : Double,
  mu2 : Double,
  s2 : Double,
) -> Array[Double] {
  [mu2, s2, mu1, s1]
}

///|
/// Quotient ELBO: restrict the guide to the fixed-point family
/// (mu1 = mu2, s1 = s2) and optimize; returns [mu, s, elbo].
pub fn VIProblem2::optimize_quotient(
  self : VIProblem2,
  iters : Int32,
  step : Double,
) -> Array[Double] {
  // gradient ascent on the shared parameters (average of the two gradients)
  let mut mu = 0.5 * (self.x1 + self.x2) / 2.0
  let mut s = 1.0
  let mut it = 0
  while it < iters {
    let p1 = vi_problem(self.x1, self.tau, self.sigma)
    let p2 = vi_problem(self.x2, self.tau, self.sigma)
    let g1 = p1.elbo_grad(mu, s)
    let g2 = p2.elbo_grad(mu, s)
    let gm = 0.5 * (g1[0] + g2[0])
    let gs = 0.5 * (g1[1] + g2[1])
    mu += step * gm
    s += step * gs
    if s < 1.0e-6 {
      s = 1.0e-6
    }
    it += 1
  }
  [mu, s, self.elbo(mu, s, mu, s)]
}
