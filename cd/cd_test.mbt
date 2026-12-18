///|
/// Theorem tests T-CD-1 .. T-CD-3 (docs/PROOFS.md).
test "T-CD-1 CD-k bias vanishes as k grows (CD-infinity = MLE)" {
  let rng = @num.Rng::new(71.0)
  let data = rng.normals(200, 1.0, 1.0)
  let m = @cd.cd_model(0.0, 1.0)
  // long negative phase: model moments converge -> gradient = MLE gradient
  let g_inf = m.cd_grad(data, 2000, 0.05, 3.0)
  // MLE gradient of the moment equations at (mu=0, sigma=1) is xbar = 1
  assert_true(@num.approx(g_inf[0], 1.0, 0.15))
  // k = 1 is strongly biased toward the data (negative phase too short)
  let g_1 = m.cd_grad(data, 1, 0.05, 3.0)
  assert_true(Double::abs(g_1[0]) < 0.2)
  // the bias shrinks monotonically in the coarse scale k = 1 < 50 < 2000
  let g_50 = m.cd_grad(data, 50, 0.05, 3.0)
  assert_true(Double::abs(g_50[0] - 1.0) < Double::abs(g_1[0] - 1.0))
  assert_true(Double::abs(g_inf[0] - 1.0) < Double::abs(g_50[0] - 1.0) + 0.15)
}

///|
test "T-CD-2 PCD: persistent chains recover the model expectation" {
  let rng = @num.Rng::new(73.0)
  let data = rng.normals(200, 1.0, 1.0)
  let m = @cd.cd_model(0.0, 1.0)
  let chain = @num.copy(data)
  let mut g = [0.0, 0.0]
  let mut r = 0
  while r < 40 {
    g = m.pcd_grad(data, chain, 8, 0.05, 5.0 + r.to_double())
    r += 1
  }
  // after burn-in the persistent negative phase matches the model
  assert_true(@num.approx(g[0], 1.0, 0.15))
  let cm = chain_avg(chain)
  assert_true(@num.approx(cm, 0.0, 0.15))
}

///|
test "T-CD-3 quotient: gauge-fixed training at the symmetric fixed point" {
  let rng = @num.Rng::new(79.0)
  let half = rng.normals(100, 0.0, 1.5)
  // symmetric data (sign orbits)
  let data = Array::make(200, 0.0)
  let mut i = 0
  while i < 100 {
    data[i] = half[i]
    data[i + 100] = -half[i]
    i += 1
  }
  let m = @cd.cd_model(0.0, 1.0)
  // the odd gradient direction vanishes at the gauge mu = 0
  let gq = m.cd_grad_quotient(data, 20, 0.05, 5.0)
  assert_true(gq[0] == 0.0)
  // training on the quotient keeps mu = 0 exactly and moves sigma up
  let trained = m.train(@cd.Mode::Quotient, data, 20, 20)
  assert_true(trained.mu == 0.0)
  assert_true(trained.sigma > 1.05)
}

///|
/// local helper: mean of the persistent chain
fn chain_avg(xs : Array[Double]) -> Double {
  let mut s = 0.0
  let mut i = 0
  while i < xs.length() {
    s += xs[i]
    i += 1
  }
  s / xs.length().to_double()
}
