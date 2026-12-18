///|
/// Theorem tests T-KL-1 .. T-KL-4 (docs/PROOFS.md).
test "T-KL-1 non-negativity, identity of indiscernibles, MC = analytic" {
  let p = @kl.g1(0.0, 1.0)
  let q = @kl.g1(1.0, 2.0)
  let spec = @kl.kl_spec(p, q)
  let k = spec.analytic()
  assert_true(k > 0.0)
  assert_true(@kl.kl_spec(p, p).analytic() < 1.0e-15)
  // independent closed-form cross-check: ln(sq/sp) + (sp^2 + d^2)/(2 sq^2) - 1/2
  let expected = 0.6931471805599453 + 2.0 / 8.0 - 0.5
  assert_true(@num.approx(k, expected, 1.0e-12))
  // orthogonal control-variate MC converges to the analytic value
  let mc = spec.mc_orthogonal(20000, 3.0)
  assert_true(@num.approx(mc, k, 0.01))
}

///|
test "T-KL-2 Donsker-Varadhan dual is a lower bound and is tight" {
  let p = @kl.g1(0.5, 1.3)
  let q = @kl.g1(-0.2, 0.9)
  let spec = @kl.kl_spec(p, q)
  let k = spec.analytic()
  // every dual value is a lower bound
  assert_true(spec.dv_value(0.0, 0.0) <= k + 1.0e-9)
  assert_true(spec.dv_value(1.0, -0.1) <= k + 1.0e-9)
  assert_true(spec.dv_value(-0.7, 0.2) <= k + 1.0e-9)
  // the exact optimizer f* = log p/q attains the bound
  let opt = spec.dv_optimum()
  assert_true(@num.approx(spec.dv_value(opt[0], opt[1]), k, 1.0e-9))
  // gradient ascent finds it
  let dv = spec.dual_dv(300)
  assert_true(@num.approx(dv, k, 1.0e-6))
}

///|
test "T-KL-3 quotient: affine invariance and canonical invariants" {
  let p = @kl.g1(2.0, 3.0)
  let q = @kl.g1(-1.0, 1.5)
  let spec = @kl.kl_spec(p, q)
  // joint affine action (mu, sigma) -> (k mu + c, k sigma) leaves KL fixed
  let k = 2.5
  let c = 7.0
  let p2 = @kl.g1(k * 2.0 + c, k * 3.0)
  let q2 = @kl.g1(k * -1.0 + c, k * 1.5)
  let spec2 = @kl.kl_spec(p2, q2)
  assert_true(@num.approx(spec.analytic(), spec2.analytic(), 1.0e-12))
  // quotient coordinates are complete for the orbit
  let inv = spec.quotient_invariants()
  let inv2 = spec2.quotient_invariants()
  assert_true(@num.approx(inv[0], inv2[0], 1.0e-12))
  assert_true(@num.approx(inv[1], inv2[1], 1.0e-12))
  // different orbits give different invariants
  let inv3 = @kl.kl_spec(@kl.g1(0.0, 1.0), @kl.g1(0.0, 1.0)).quotient_invariants()
  assert_true(@num.approx(inv3[1], 1.0, 1.0e-12))
  assert_true(!(inv[1] == inv3[1]))
}

///|
test "T-KL-4 mixture quotient KL is orbit-invariant" {
  let p = @kl.Mix2::{ m1: -2.0, m2: 2.0, s1: 1.0, s2: 1.0, w: 0.5, }
  let q = @kl.Mix2::{ m1: -1.5, m2: 1.0, s1: 1.2, s2: 0.7, w: 0.4, }
  let d1 = @kl.orbit_kl_mix(p, q, 8000, 5.0)
  // relabeling q leaves the quotient divergence unchanged (exact: the
  // two orbit points are the same pair of estimators)
  let d2 = @kl.orbit_kl_mix(p, @kl.mix2_swap(q), 8000, 5.0)
  assert_true(@num.approx(d1, d2, 1.0e-12))
  // relabeling p: on a fixed empirical measure the estimator depends on p
  // only through its pointwise density, which is label-invariant
  let rng = @num.Rng::new(6.0)
  let xs = rng.normals(4000, 0.0, 2.2)
  let d3 = @kl.orbit_kl_mix_from(xs, p, q)
  let d4 = @kl.orbit_kl_mix_from(xs, @kl.mix2_swap(p), q)
  assert_true(@num.approx(d3, d4, 1.0e-12))
  // quotient KL is non-negative
  assert_true(d1 > -0.01)
}
