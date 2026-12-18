///|
/// ===================================================================
/// Wasserstein Gradient Flow (structure 8 / 10 of the loop).
/// ===================================================================
/// Macro view: WGF is the loop's geometry.  The gradient flow of the KL
/// functional F(rho) = KL(rho || pi) in the W2 metric is exactly the
/// Fokker-Planck equation of structure 7 (the loop's central
/// identification, T-WGF-1):  d_t rho = div( rho grad (log rho/pi) ).
///
/// eDSL: `WGFSpec` selects the functional and the ambient space.
/// High-level syntax:
///
///     wgf_spec(pi_mu, pi_sigma).particles(xs, h, steps)
///     wgf_spec(...).bb_action(m0, s0, m1, s1)
///
/// Local axioms: AX-1, AX-3, AX-4; A-WGF: densities have finite second
/// moments (W2 space) and the Benamou-Brenier action is finite.
///
/// The three specializations (docs/PROOFS.md, T-WGF-1..3):
///   [orthogonal] particle (mean-field) flow: velocity split into the
///                score part -grad log rho (kernel estimate) and the
///                potential part grad log pi — orthogonal directions of
///                the velocity field in the tangent space
///   [dual]       Benamou-Brenier dynamic formulation:
///                W2^2 = min over paths of the kinetic action; the dual
///                certificate is the geodesic (displacement interpolation)
///   [quotient]   WGF on the circle quotient R/hZ: heat flow is the WGF
///                of the entropy; the stationary point is the Haar
///                (uniform) measure of the quotient
///
/// CS abstractions derived: particle-based optimization, mean-field
/// games, unbalanced optimal transport, gradient flows in metric spaces.

///|
/// Gradient-flow specification: reference measure pi = N(pi_mu, pi_sigma^2).
pub struct WGFSpec {
  pi_mu : Double
  pi_sigma : Double
}

///|
/// Build the spec.
pub fn wgf_spec(pi_mu : Double, pi_sigma : Double) -> WGFSpec {
  WGFSpec::{ pi_mu, pi_sigma, }
}

///|
/// -------- [orthogonal] particle flow with kernel score --------
/// Each particle follows dx = v(x) dt with
///   v(x) = -d_x log rho_hat(x) + (x - mu_pi)/sigma_pi^2,
/// the two terms being the orthogonal decomposition of the velocity.
/// rho_hat is a Gaussian KDE over the particle cloud (bandwidth beta).
pub fn WGFSpec::particles(
  self : WGFSpec,
  xs : Array[Double],
  h : Double,
  steps : Int32,
  beta : Double,
) -> Array[Double] {
  let n = xs.length()
  let cur = @num.copy(xs)
  let inv_b2 = 1.0 / (beta * beta)
  let mut t = 0
  while t < steps {
    // KDE score: d_x log rho_hat = sum w_j' / sum w_j with w_j = exp(-(x-xj)^2/2b^2)
    let next = Array::make(n, 0.0)
    let mut i = 0
    while i < n {
      let x = cur[i]
      let mut sw = 0.0
      let mut swp = 0.0
      let mut j = 0
      while j < n {
        let d = x - cur[j]
        let w = @math.exp(-d * d * inv_b2 * 0.5)
        sw += w
        swp += w * (-d * inv_b2)
        j += 1
      }
      let score = swp / sw
      // WGF velocity: v = -grad log rho_hat + grad log pi, and
      // grad log pi = -(x - mu)/sigma^2 for the Gaussian reference
      let v = -score - (x - self.pi_mu) / (self.pi_sigma * self.pi_sigma)
      next[i] = x + h * v
      i += 1
    }
    let mut i2 = 0
    while i2 < n {
      cur[i2] = next[i2]
      i2 += 1
    }
    t += 1
  }
  cur
}

///|
/// -------- [dual] Benamou-Brenier action --------
/// W2^2 between Gaussians = (m0-m1)^2 + (s0-s1)^2.  The kinetic action
/// of displacement interpolation over [0,1] attains it (geodesic); any
/// strictly convex-in-time detour has strictly larger action (duality
/// gap of the dynamic formulation).
pub fn w2_gaussian(
  m0 : Double,
  s0 : Double,
  m1 : Double,
  s1 : Double,
) -> Double {
  let dm = m1 - m0
  let ds = s1 - s0
  dm * dm + ds * ds
}

///|
/// Kinetic action of the linear path (m(t), s(t)) = (m0, s0) + t (dm, ds)
/// over [0, 1]:  integral |dot{q}|^2 dt = dm^2 + ds^2.
pub fn bb_action_linear(
  m0 : Double,
  s0 : Double,
  m1 : Double,
  s1 : Double,
) -> Double {
  w2_gaussian(m0, s0, m1, s1)
}

///|
/// Kinetic action of the curved detour q(t) = q0 + t^2 (q1 - q0):
/// integral 4 t^2 |dq|^2 dt = 4/3 |dq|^2  >  W2^2  (strict duality gap).
pub fn bb_action_curved(
  m0 : Double,
  s0 : Double,
  m1 : Double,
  s1 : Double,
) -> Double {
  4.0 / 3.0 * w2_gaussian(m0, s0, m1, s1)
}

///|
/// -------- [quotient] heat flow on the circle --------
/// The WGF of the entropy F(rho) = integral rho ln rho on the quotient
/// circle is the heat flow; the stationary point is the uniform density
/// (Haar measure, F = 0).  Mode amplitude decays as exp(-D omega^2 t).
pub fn circle_heat_amplitude(
  a0 : Double,
  d : Double,
  t : Double,
  h : Double,
) -> Double {
  a0 * @num.circle_mode_decay(1, d, t, h)
}

///|
/// Entropy of rho = 1 + a cos(omega x) on the circle.
/// Shared kernel with the fokkerplanck package's circle view.
pub fn circle_entropy(a : Double, h : Double) -> Double {
  @num.circle_entropy(a, h)
}
