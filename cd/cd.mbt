///|
/// ===================================================================
/// Contrastive Divergence (structure 10 / 10 of the loop).
/// ===================================================================
/// Macro view: CD closes the loop.  Its gradient is the difference of
/// data moments and *model* moments (the MLE dual of structure 1); the
/// model moment is estimated by a short Langevin run (structure 6) —
/// exactly the loop's negative phase.  As k -> infinity the CD gradient
/// converges to the MLE gradient (T-CD-1).
///
/// eDSL: `CDModel` is a Gaussian energy-based model
///   E(x) = (x - mu)^2 / (2 sigma^2),  p(x) proportional to exp(-E(x)),
/// with a fluent training loop:
///
///     cd_model(0.0, 1.0).train(.PCD, data, 20, 50)
///
/// Local axioms: AX-1, AX-5; A-CD: the negative-phase chain is run from
/// data initializations (CD) or from persistent state (PCD).
///
/// The three specializations (docs/PROOFS.md, T-CD-1..3):
///   [orthogonal] CD-k: k-step negative phase from the data (positive
///                vs negative phase = orthogonal moment equations of MLE)
///   [dual]       PCD: persistent chains as dual variables that carry
///                the negative phase across updates (dual averaging of
///                the model expectation)
///   [quotient]   gauge-fixed training on the sign quotient (mu = 0
///                fixed point for symmetric data; sigma^2 coordinate)
///
/// CS abstractions derived: energy-based model training, RBM/EBM
/// contrastive phases, GAN discriminator moments, hard-negative mining.

///|
/// Gaussian EBM.
pub struct CDModel {
  mu : Double
  sigma : Double
}

///|
/// Build the model.
pub fn cd_model(mu : Double, sigma : Double) -> CDModel {
  CDModel::{ mu, sigma: Double::max(sigma, 1.0e-9), }
}

///|
/// Training-mode selector.
pub(all) enum Mode {
  Orthogonal
  Dual
  Quotient
}

///|
/// Energy E(x) = (x - mu)^2 / (2 sigma^2).
pub fn CDModel::energy(self : CDModel, x : Double) -> Double {
  let d = x - self.mu
  d * d / (2.0 * self.sigma * self.sigma)
}

///|
/// One k-step unadjusted Langevin negative-phase sample (from x0).
pub fn CDModel::neg_phase(
  self : CDModel,
  x0 : Double,
  k : Int32,
  h : Double,
  rng : @num.Rng,
) -> Double {
  let sq = Double::sqrt(2.0 * h)
  let mut x = x0
  let mut i = 0
  while i < k {
    x = x +
      h * (-(x - self.mu) / (self.sigma * self.sigma)) +
      sq * rng.next_normal()
    i += 1
  }
  x
}

///|
/// -------- [orthogonal] CD-k gradient --------
/// Moment-difference gradient (the MLE dual equations with the model
/// moment replaced by a k-step negative phase):
///   g_mu = (xbar_data - xbar_model) / sigma^2,
///   g_sigma follows from the second moments.
/// As k -> infinity the model moment converges to the true model moment.
pub fn CDModel::cd_grad(
  self : CDModel,
  data : Array[Double],
  k : Int32,
  h : Double,
  seed : Double,
) -> Array[Double] {
  let rng = @num.Rng::new(seed)
  let n = data.length()
  let mut md = 0.0
  let mut mm = 0.0
  let mut v2d = 0.0
  let mut v2m = 0.0
  let mut i = 0
  while i < n {
    let x = data[i]
    let y = self.neg_phase(x, k, h, rng)
    md += x
    mm += y
    let ddx = x - self.mu
    let ddy = y - self.mu
    v2d += ddx * ddx
    v2m += ddy * ddy
    i += 1
  }
  let m = n.to_double()
  md /= m
  mm /= m
  v2d /= m
  v2m /= m
  let s2 = self.sigma * self.sigma
  // gradient of (E_data E - log Z): moment differences
  [(md - mm) / s2, (v2d - v2m) / (s2 * self.sigma)]
}

///|
/// -------- [dual] PCD: persistent negative phase --------
/// The chain state is a persistent dual variable; each update uses the
/// same chain advanced k further steps.  Over updates the chain forgets
/// its initialization and the negative phase converges to the model
/// expectation (ergodic theorem).
pub fn CDModel::pcd_grad(
  self : CDModel,
  data : Array[Double],
  chain : Array[Double],
  k : Int32,
  h : Double,
  seed : Double,
) -> Array[Double] {
  let rng = @num.Rng::new(seed)
  let n = data.length()
  let mut md = 0.0
  let mut mm = 0.0
  let mut v2d = 0.0
  let mut v2m = 0.0
  let mut i = 0
  while i < n {
    let x = data[i]
    md += x
    let ddx = x - self.mu
    v2d += ddx * ddx
    // advance the persistent chain in place
    let y = self.neg_phase(chain[i % chain.length()], k, h, rng)
    chain[i % chain.length()] = y
    mm += y
    let ddy = y - self.mu
    v2m += ddy * ddy
    i += 1
  }
  let m = n.to_double()
  md /= m
  mm /= m
  v2d /= m
  v2m /= m
  let s2 = self.sigma * self.sigma
  [(md - mm) / s2, (v2d - v2m) / (s2 * self.sigma)]
}

///|
/// -------- [quotient] gauge-fixed training --------
/// For symmetric data the sign group acts on the parameters
/// (mu -> -mu); the gauge mu = 0 is the quotient's fixed-point family
/// and the CD gradient in the odd direction vanishes there (T-CD-3).
/// Training on the quotient optimizes sigma^2 only.
pub fn CDModel::cd_grad_quotient(
  self : CDModel,
  data : Array[Double],
  k : Int32,
  h : Double,
  seed : Double,
) -> Array[Double] {
  let g = self.cd_grad(data, k, h, seed)
  [0.0, g[1]]
}

///|
/// Full training loop dispatch (the eDSL's driver).
pub fn CDModel::train(
  self : CDModel,
  mode : Mode,
  data : Array[Double],
  rounds : Int32,
  k : Int32,
) -> CDModel {
  let mut mu = self.mu
  let mut sigma = self.sigma
  let mut r = 0
  while r < rounds {
    let m = cd_model(mu, sigma)
    let g = match mode {
      Orthogonal => m.cd_grad(data, k, 0.05, 3.0 + r.to_double())
      Dual => {
        let chain = @num.copy(data)
        m.pcd_grad(data, chain, k, 0.05, 3.0 + r.to_double())
      }
      Quotient => m.cd_grad_quotient(data, k, 0.05, 3.0 + r.to_double())
    }
    mu += 0.1 * g[0]
    sigma += 0.1 * g[1]
    if sigma < 1.0e-6 {
      sigma = 1.0e-6
    }
    r += 1
  }
  cd_model(mu, sigma)
}
