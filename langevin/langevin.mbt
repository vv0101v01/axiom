///|
/// ===================================================================
/// Langevin Dynamics (structure 6 / 10 of the loop).
/// ===================================================================
/// Macro view: Langevin is the loop's sampler.  Its forward equation is
/// the Fokker-Planck equation (structure 7), its invariant measure is
/// exp(-U) (linking back to MLE densities), and its negative phase is
/// exactly the model expectation that Contrastive Divergence (structure
/// 10) estimates.
///
/// SDE (overdamped, additive noise, AX-5):  dx = -U'(x) dt + sqrt(2) dW;
/// invariant density rho* = exp(-U) / Z.
///
/// eDSL: `Pot` (energy landscapes) + `SDESpec` (integrator spec).
/// High-level syntax:
///
///     sde(Pot::Quadratic(0.0, 1.0), 0.02, 20000).ula(0.0, 5.0)
///
/// Local axioms: AX-1, AX-4 (smooth U), AX-5 (Ito).
///
/// The three specializations (docs/PROOFS.md, T-LANG-1..3):
///   [orthogonal] ULA: Euler-Maruyama with the increment split into
///                drift and noise (L^2-orthogonal components); O(h)
///                stationary bias
///   [dual]       MALA: Metropolis-adjusted duality between proposal and
///                acceptance (detailed balance) => exact invariant measure
///   [quotient]   radial Langevin on the Z2 quotient of the Gaussian
///                (half-line, mirror-MALA): stationary Rayleigh law
///                (closes the loop with T-COV-4)
///
/// CS abstractions derived: MCMC sampling, SGLD for Bayesian learning,
/// simulated annealing, score-based diffusion sampling.

///|
/// Energy landscape U(x).
pub(all) enum Pot {
  /// U = (x - mu)^2 / (2 sigma^2); invariant N(mu, sigma^2).
  Quadratic(Double, Double)
  /// U = w (x^2 - 1)^2; double well (MALA stress test).
  DoubleWell(Double)
  /// Quotient radial energy U_q = x^2/(2 sigma^2) - ln x on x > 0
  /// (Rayleigh invariant; the Z2 quotient of the isotropic Gaussian).
  Radial(Double)
  /// User-supplied symbolic potential via the eDSL; its gradient is taken
  /// by the multi-interpreter (`@syntax.grad`), so arbitrary expressions
  /// drive samplers and can genuinely fail at evaluation time.
  Custom(@syntax.Expr)
}

///|
/// Integrator specification (the eDSL's scheduling layer).
pub struct SDESpec {
  pot : Pot
  h : Double
  n : Int32
}

///|
/// Build the spec.
pub fn sde(pot : Pot, h : Double, n : Int32) -> SDESpec {
  SDESpec::{ pot, h, n, }
}

///|
/// Drift b(x) = -U'(x).
pub fn Pot::drift(self : Pot, x : Double) -> Double {
  match self {
    Quadratic(mu, sigma) => -(x - mu) / (sigma * sigma)
    DoubleWell(w) => -4.0 * w * x * (x * x - 1.0)
    Radial(sigma) => -x / (sigma * sigma) + 1.0 / x
    Custom(expr) =>
      match @syntax.eval(@syntax.grad(expr, 0), [x]) {
        Ok(g) => -g
        Err(er) =>
          abort(
            "custom potential evaluation failed: " +
            @syntax.EvalError::to_text(er),
          )
      }
  }
}

///|
/// Checked drift: user-supplied potentials report evaluation failures as
/// `Err` (domain errors, unbound indices) instead of aborting.
pub fn Pot::checked_drift(self : Pot, x : Double) -> Result[Double, String] {
  match self {
    Custom(expr) =>
      match @syntax.eval(@syntax.grad(expr, 0), [x]) {
        Ok(g) => Ok(-g)
        Err(er) =>
          Err(
            "custom potential evaluation failed: " +
            @syntax.EvalError::to_text(er),
          )
      }
    other => Ok(other.drift(x))
  }
}

///|
/// Energy U(x) (up to additive constants; MALA needs only differences).
pub fn Pot::energy(self : Pot, x : Double) -> Double {
  match self {
    Quadratic(mu, sigma) => (x - mu) * (x - mu) / (2.0 * sigma * sigma)
    DoubleWell(w) => w * (x * x - 1.0) * (x * x - 1.0)
    Radial(sigma) => x * x / (2.0 * sigma * sigma) - @math.ln(x)
    Custom(expr) =>
      match @syntax.eval(expr, [x]) {
        Ok(v) => v
        Err(er) =>
          abort(
            "custom potential evaluation failed: " +
            @syntax.EvalError::to_text(er),
          )
      }
  }
}

///|
/// Checked ULA: the whole trajectory is `Err` if a custom potential fails
/// to evaluate at any visited point.
pub fn SDESpec::ula_checked(
  self : SDESpec,
  x0 : Double,
  seed : Double,
) -> Result[Array[Double], String] {
  let rng = @num.Rng::new(seed)
  let out = Array::make(self.n, 0.0)
  let sq = Double::sqrt(2.0 * self.h)
  let mut x = x0
  let mut i = 0
  let mut err = ""
  let mut ok = true
  while ok && i < self.n {
    match self.pot.checked_drift(x) {
      Ok(b) => {
        x = x + self.h * b + sq * rng.next_normal()
        out[i] = x
      }
      Err(e) => {
        ok = false
        err = e
      }
    }
    i += 1
  }
  if ok {
    Ok(out)
  } else {
    Err(err)
  }
}

///|
/// -------- [orthogonal] ULA: Euler-Maruyama --------
/// x_{k+1} = x_k + h b(x_k) + sqrt(2 h) xi_k.  The two increment pieces
/// are uncorrelated in L^2 (orthogonal decomposition of the Ito
/// increment).  Stationary bias O(h): for the quadratic well the chain is
/// AR(1) with Var = sigma^2 / (1 - h/(2 sigma^2)).
pub fn SDESpec::ula(
  self : SDESpec,
  x0 : Double,
  seed : Double,
) -> Array[Double] {
  let rng = @num.Rng::new(seed)
  let out = Array::make(self.n, 0.0)
  let sq = Double::sqrt(2.0 * self.h)
  let mut x = x0
  let mut i = 0
  while i < self.n {
    x = x + self.h * self.pot.drift(x) + sq * rng.next_normal()
    out[i] = x
    i += 1
  }
  out
}

///|
/// -------- [dual] MALA: Metropolis-adjusted Langevin --------
/// Proposal y = x + h b(x) + sqrt(2h) xi, accepted with the detailed
/// balance probability min(1, exp(-U(y)+U(x)) q(x|y)/q(y|x)).  The
/// acceptance/rejection duality makes exp(-U) the *exact* invariant
/// measure (no O(h) bias).
pub fn SDESpec::mala(
  self : SDESpec,
  x0 : Double,
  seed : Double,
) -> Array[Double] {
  let rng = @num.Rng::new(seed)
  let out = Array::make(self.n, 0.0)
  let sq = Double::sqrt(2.0 * self.h)
  let four_h = 4.0 * self.h
  let mut x = x0
  let mut i = 0
  while i < self.n {
    let b = self.pot.drift(x)
    let y = x + self.h * b + sq * rng.next_normal()
    let by = self.pot.drift(y)
    let log_q_yx = -(y - x - self.h * b) * (y - x - self.h * b) / four_h
    let log_q_xy = -(x - y - self.h * by) * (x - y - self.h * by) / four_h
    let log_acc = -self.pot.energy(y) + self.pot.energy(x) + log_q_xy - log_q_yx
    if @math.ln(Double::max(rng.next_uniform(), 1.0e-300)) < log_acc {
      x = y
    }
    out[i] = x
    i += 1
  }
  out
}

///|
/// -------- [quotient] radial Langevin on the Z2 quotient --------
/// The quotient of N(0, sigma^2) by x ~ -x is the half-line r > 0 with
/// Rayleigh invariant exp(-U_q).  The mirror-MALA walk combines the
/// quotient projection (|step|) with a Metropolis correction using the
/// two-image proposal density q(y|x) = phi_{2h}(y - m) + phi_{2h}(-y - m),
/// m = x + h b(x): the discrete chain has the *exact* Rayleigh invariant
/// law (closes the loop with T-COV-4 and T-LANG-2).
pub fn SDESpec::radial_mala(
  self : SDESpec,
  x0 : Double,
  seed : Double,
) -> Array[Double] {
  let rng = @num.Rng::new(seed)
  let out = Array::make(self.n, 0.0)
  let sq = Double::sqrt(2.0 * self.h)
  let mut x = Double::max(x0, 1.0e-9)
  let mut i = 0
  while i < self.n {
    let m0 = x + self.h * self.pot.drift(x)
    let mut y = Double::abs(m0 + sq * rng.next_normal())
    if y < 1.0e-9 {
      y = 1.0e-9
    }
    let m1 = y + self.h * self.pot.drift(y)
    let log_acc = -self.pot.energy(y) +
      self.pot.energy(x) +
      mirror_log_q(x, m1, self.h) -
      mirror_log_q(y, m0, self.h)
    if @math.ln(Double::max(rng.next_uniform(), 1.0e-300)) < log_acc {
      x = y
    }
    out[i] = x
    i += 1
  }
  out
}

///|
/// log of the two-image mirror proposal density, overflow-safe.
fn mirror_log_q(y : Double, m : Double, h : Double) -> Double {
  let four_h = 4.0 * h
  let e1 = -(y - m) * (y - m) / four_h
  let e2 = -(y + m) * (y + m) / four_h
  let mx = Double::max(e1, e2)
  let s = @math.exp(e1 - mx) + @math.exp(e2 - mx)
  mx + @math.ln(s) - 0.5 * @math.ln(12.566370614359172954 * h)
}

///|
/// Empirical mean of a chain (burn-in discarded).
pub fn chain_mean(xs : Array[Double], burn : Int32) -> Double {
  let mut s = 0.0
  let mut i = burn
  while i < xs.length() {
    s += xs[i]
    i += 1
  }
  s / (xs.length() - burn).to_double()
}

///|
/// Empirical second central moment about `center`.
pub fn chain_var(xs : Array[Double], burn : Int32, center : Double) -> Double {
  let mut s = 0.0
  let mut i = burn
  while i < xs.length() {
    let d = xs[i] - center
    s += d * d
    i += 1
  }
  s / (xs.length() - burn).to_double()
}
