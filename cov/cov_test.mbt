///|
/// Theorem tests T-COV-1 .. T-COV-4 (docs/PROOFS.md).
/// Base measure everywhere: standard isotropic Gaussian N2(0, I).
fn base_logpdf(x : Double, y : Double) -> Double {
  -1.8378770664093453 - 0.5 * (x * x + y * y)
}

///|
test "T-COV-1 composition multiplies Jacobians (log-dets add)" {
  let f = @cov.coupling(true, 0.3, 1.0)
  let g = @cov.affine(2.0, 1.0, 0.5, -1.0)
  let h = @cov.compose(f, g)
  let x = [0.7, -1.3]
  assert_true(
    @num.approx(h.log_det(x), f.log_det(x) + g.log_det(f.forward(x)), 1.0e-12),
  )
  // explicit check: det = e^{0.3} * (2 * 0.5) = e^{0.3} * 1
  assert_true(@num.approx(h.log_det(x), 0.3, 1.0e-12))
  // identity map has unit Jacobian
  assert_true(@num.approx(@cov.id2().log_det(x), 0.0, 1.0e-15))
}

///|
test "T-COV-2 pushed density is normalized (Simpson on the box)" {
  let f = @cov.compose(
    @cov.coupling(false, 0.4, -0.5),
    @cov.affine(1.5, 0.3, 0.8, -0.2),
  )
  // integrate q over R^2 by iterated Simpson (separable quadrature)
  let inner = (y : Double) => {
    @num.simpson(
      (x : Double) => @math.exp(f.pushforward_logpdf(base_logpdf, [x, y])),
      -14.0,
      14.0,
      512,
    )
  }
  let mass = @num.simpson(inner, -14.0, 14.0, 512)
  assert_true(@num.approx(mass, 1.0, 5.0e-5))
}

///|
test "T-COV-3 dual: inverse transport and the two-sided density identity" {
  let f = @cov.compose(
    @cov.coupling(true, -0.2, 0.9),
    @cov.affine(1.2, -0.4, 0.7, 0.5),
  )
  let x = [0.6, -0.8]
  let y = f.forward(x)
  let x2 = f.inverse(y)
  assert_true(@num.approx(x2[0], x[0], 1.0e-12))
  assert_true(@num.approx(x2[1], x[1], 1.0e-12))
  // dual direction: pulling q back through f recovers the base density
  let log_q_at_y = f.pushforward_logpdf(base_logpdf, y)
  let log_p_at_x = f.pullback_logpdf(
    (a, b) => f.pushforward_logpdf(base_logpdf, [a, b]),
    x,
  )
  assert_true(@num.approx(log_p_at_x, base_logpdf(x[0], x[1]), 1.0e-12))
  // forward form: log q(f(x)) = log p(x) - log |det Df(x)|
  assert_true(
    @num.approx(log_q_at_y, base_logpdf(x[0], x[1]) - f.log_det(x), 1.0e-12),
  )
}

///|
test "T-COV-4 quotient: polar CoV gives Rayleigh; orbit invariance" {
  let sigma = 1.7
  // Rayleigh density from the quotient formula is normalized
  let mass = @num.simpson(
    (r : Double) => @math.exp(@cov.radial_quotient_logpdf(r, sigma)),
    0.0,
    60.0,
    4000,
  )
  assert_true(@num.approx(mass, 1.0, 1.0e-6))
  // E[r^2] = 2 sigma^2 on the quotient, verified by deterministic MC
  let rng = @num.Rng::new(9.0)
  let mut acc = 0.0
  let mut i = 0
  while i < 50000 {
    let x = [sigma * rng.next_normal(), sigma * rng.next_normal()]
    acc += @cov.orbit_radius(x) * @cov.orbit_radius(x)
    i += 1
  }
  assert_true(@num.approx(acc / 50000.0, 2.0 * sigma * sigma, 0.12))
  // rotation keeps the point on its orbit (radius is the quotient coordinate)
  let x = [1.1, -0.4]
  let xr = @cov.rotate(1.234, x)
  assert_true(@num.approx(@cov.orbit_radius(x), @cov.orbit_radius(xr), 1.0e-12))
}
