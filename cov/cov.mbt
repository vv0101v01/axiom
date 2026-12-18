///|
/// ===================================================================
/// Change of Variables Theorem (structure 4 / 10 of the loop).
/// ===================================================================
/// Macro view: CoV is the loop's transport: it pushes densities through
/// maps (variational families for ELBO, score reparametrization, the
/// radial quotient of Langevin).  The theorem: for a diffeomorphism f,
///   q(y) = p(x) / |det Df(x)|,  x = f^{-1}(y).
///
/// eDSL: `FlowMap` is a tiny normalizing-flow language (identity, full
/// affine, affine coupling, composition).  High-level syntax:
///
///     compose(coupling(true, 0.3, 1.0), affine(2.0, 0.0, 0.5, 0.0))
///       .pushforward_logpdf(base, y)
///
/// Local axioms: AX-1, AX-2 (densities), AX-4 (smooth diffeomorphisms),
/// AX-6 (group volume factors on quotients).
///
/// The three specializations (docs/PROOFS.md, T-COV-1..4):
///   [orthogonal] triangular affine-coupling maps: the coordinate split
///                makes the Jacobian triangular, so log|det| is an O(d)
///                sum over the transformed half (no matrix determinant)
///   [dual]       inverse transport: exact f^{-1} and the pullback form
///                p(x) = q(y) |det Df(x)| (the theorem read backwards)
///   [quotient]   change of variables on the quotient R^2 / SO(2):
///                fibers contribute the group volume 2*pi and the radial
///                Jacobian r (polar CoV -> Rayleigh density)
///
/// CS abstractions derived: normalizing flows, invertible neural
/// networks, exact-density variational autoencoders, dimension reduction
/// by symmetry.

///|
/// Flow map eDSL (2-D for clarity; the laws are dimension-free).
pub(all) enum FlowMap {
  Id2
  /// y = (sx x + bx, sy y + by), scales must be nonzero.
  /// Payload: (sx, bx, sy, by).
  Affine2(Double, Double, Double, Double)
  /// Affine coupling with constant conditioner: one coordinate is
  /// carried through unchanged (the orthogonal split), the other is
  /// scaled/shifted: y1 = exp(ls) x1 + sh (or the mirrored variant).
  /// Payload: (first_fixed, log_scale, shift).
  Coupling2(Bool, Double, Double)
  /// f then g.
  Compose2(FlowMap, FlowMap)
}

///|
/// Smart constructors (the eDSL's high-level syntax).
pub fn id2() -> FlowMap {
  FlowMap::Id2
}

///|
pub fn affine(sx : Double, bx : Double, sy : Double, by : Double) -> FlowMap {
  FlowMap::Affine2(sx, bx, sy, by)
}

///|
pub fn coupling(
  first_fixed : Bool,
  log_scale : Double,
  shift : Double,
) -> FlowMap {
  FlowMap::Coupling2(first_fixed, log_scale, shift)
}

///|
pub fn compose(f : FlowMap, g : FlowMap) -> FlowMap {
  FlowMap::Compose2(f, g)
}

///|
/// Forward map y = f(x).
pub fn FlowMap::forward(self : FlowMap, x : Array[Double]) -> Array[Double] {
  match self {
    Id2 => [x[0], x[1]]
    Affine2(sx, bx, sy, by) => [sx * x[0] + bx, sy * x[1] + by]
    Coupling2(first_fixed, ls, sh) => {
      let e = @math.exp(ls)
      if first_fixed {
        [x[0], e * x[1] + sh]
      } else {
        [e * x[0] + sh, x[1]]
      }
    }
    Compose2(f, g) => g.forward(f.forward(x))
  }
}

///|
/// Inverse map x = f^{-1}(y) — the dual specialization made constructive.
pub fn FlowMap::inverse(self : FlowMap, y : Array[Double]) -> Array[Double] {
  match self {
    Id2 => [y[0], y[1]]
    Affine2(sx, bx, sy, by) => [(y[0] - bx) / sx, (y[1] - by) / sy]
    Coupling2(first_fixed, ls, sh) => {
      let e = @math.exp(ls)
      if first_fixed {
        [y[0], (y[1] - sh) / e]
      } else {
        [(y[0] - sh) / e, y[1]]
      }
    }
    Compose2(f, g) => f.inverse(g.inverse(y))
  }
}

///|
/// log |det Df(x)|.  Triangular/coupling structure keeps this O(d):
/// only the scaled coordinates contribute a log-scale each.
pub fn FlowMap::log_det(self : FlowMap, x : Array[Double]) -> Double {
  match self {
    Id2 => 0.0
    Affine2(sx, _bx, sy, _by) =>
      @math.ln(Double::abs(sx)) + @math.ln(Double::abs(sy))
    Coupling2(_first_fixed, ls, _sh) => ls
    Compose2(f, g) => f.log_det(x) + g.log_det(f.forward(x))
  }
}

///|
/// Change of variables: log-density of y = f(x) when x has log-density
/// `base_logpdf`:  log q(y) = log p(x) - log |det Df(x)|.
pub fn FlowMap::pushforward_logpdf(
  self : FlowMap,
  base_logpdf : (Double, Double) -> Double,
  y : Array[Double],
) -> Double {
  let x = self.inverse(y)
  base_logpdf(x[0], x[1]) - self.log_det(x)
}

///|
/// Pullback form (dual direction): log p(x) recovered from the density
/// of y = f(x):  log p(x) = log q(f(x)) + log |det Df(x)|.
pub fn FlowMap::pullback_logpdf(
  self : FlowMap,
  target_logpdf : (Double, Double) -> Double,
  x : Array[Double],
) -> Double {
  let y = self.forward(x)
  target_logpdf(y[0], y[1]) + self.log_det(x)
}

///|
/// -------- [quotient] polar change of variables on R^2 / SO(2) --------
/// Quotient CoV (AX-6): the fiber {x : |x| = r} is an orbit of SO(2) with
/// volume 2*pi; polar Jacobian contributes r.  For an isotropic Gaussian
/// base this yields the Rayleigh density on the quotient:
///   log p_R(r) = log N2((r,0)) + ln(2 pi) + ln r = ln r - 2 ln sigma - r^2/(2 sigma^2).
pub fn radial_quotient_logpdf(r : Double, sigma : Double) -> Double {
  if r <= 0.0 {
    -1.0 / 0.0
  } else {
    @math.ln(r) - 2.0 * @math.ln(sigma) - r * r / (2.0 * sigma * sigma)
  }
}

///|
/// Radius of the SO(2) orbit through x (quotient projection).
pub fn orbit_radius(x : Array[Double]) -> Double {
  @num.norm2(x)
}

///|
/// Rotating a point stays on the same orbit (group action preserves the
/// radius): the quotient representative is invariant.
pub fn rotate(angle : Double, x : Array[Double]) -> Array[Double] {
  let c = @math.cos(angle)
  let s = @math.sin(angle)
  [c * x[0] - s * x[1], s * x[0] + c * x[1]]
}
