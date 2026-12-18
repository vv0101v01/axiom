///|
/// Theorem tests T-WGF-1 .. T-WGF-3 (docs/PROOFS.md).
test "T-WGF-1 particle flow: KL to the reference decreases (WGF = FP)" {
  let w = @wgf.wgf_spec(0.0, 1.0)
  // deterministic particle cloud, wide initial spread
  let n = 100
  let xs = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    xs[i] = -3.5 + 7.0 * i.to_double() / (n - 1).to_double()
    i += 1
  }
  let v0 = @num.variance_mle(xs)
  let out = w.particles(xs, 0.02, 150, 0.45)
  let v1 = @num.variance_mle(out)
  // the flow transports the cloud toward the reference width
  assert_true(v1 < v0)
  assert_true(v1 > 0.4)
  assert_true(v1 < 3.0)
  // Lyapunov function: gaussian KL of the cloud to pi decreased
  let m0 = @num.mean(xs)
  let m1 = @num.mean(out)
  let kl0 = @num.gaussian_kl(m0, Double::sqrt(v0), 0.0, 1.0)
  let kl1 = @num.gaussian_kl(m1, Double::sqrt(v1), 0.0, 1.0)
  assert_true(kl1 < kl0)
}

///|
test "T-WGF-2 dual: Benamou-Brenier geodesic attains W2, detours gap" {
  let w2 = @wgf.w2_gaussian(1.0, 2.0, -3.0, 0.5)
  // W2^2 = (dm)^2 + (ds)^2
  assert_true(@num.approx(w2, 16.0 + 2.25, 1.0e-12))
  // the displacement interpolation is a geodesic: action = W2^2
  assert_true(
    @num.approx(@wgf.bb_action_linear(1.0, 2.0, -3.0, 0.5), w2, 1.0e-15),
  )
  // any detour pays a strict duality gap
  assert_true(@wgf.bb_action_curved(1.0, 2.0, -3.0, 0.5) > w2)
  assert_true(
    @num.approx(
      @wgf.bb_action_curved(1.0, 2.0, -3.0, 0.5),
      4.0 / 3.0 * w2,
      1.0e-12,
    ),
  )
}

///|
test "T-WGF-3 quotient: heat flow on the circle is the entropy flow" {
  // entropy is a Lyapunov function along the mode decay
  let a0 = 0.3
  let a1 = @wgf.circle_heat_amplitude(a0, 0.05, 0.2, 1.0)
  let a2 = @wgf.circle_heat_amplitude(a0, 0.05, 1.0, 1.0)
  let f0 = @wgf.circle_entropy(a0, 1.0)
  let f1 = @wgf.circle_entropy(a1, 1.0)
  let f2 = @wgf.circle_entropy(a2, 1.0)
  assert_true(f0 > f1)
  assert_true(f1 > f2)
  assert_true(f2 > 0.0)
  // the stationary point of the quotient flow is the Haar measure
  assert_true(@num.approx(@wgf.circle_entropy(0.0, 1.0), 0.0, 1.0e-12))
}
