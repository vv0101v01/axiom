///|
/// Theorem tests T-FP-1 .. T-FP-3 (docs/PROOFS.md).
test "T-FP-1 spectral solution: OU decay and KL Lyapunov function" {
  let p = @fokkerplanck.fpe(1.0, 1.0, 1.0)
  let s0 = [0.0, 9.0]
  let s1 = p.evolve(s0, 1.0)
  let s2 = p.evolve(s0, 2.0)
  // closed-form Hermite decay: m(t) = 1 - e^{-t}, v(t) = 1 + 8 e^{-2t}
  assert_true(@num.approx(s1[0], 1.0 - 0.36787944117144233, 1.0e-12))
  assert_true(@num.approx(s1[1], 1.0 + 8.0 * 0.1353352832366127, 1.0e-12))
  // KL to stationarity is a Lyapunov function: strictly decreasing
  let k0 = p.kl_to_stationary(s0)
  let k1 = p.kl_to_stationary(s1)
  let k2 = p.kl_to_stationary(s2)
  assert_true(k0 > k1)
  assert_true(k1 > k2)
  assert_true(k2 > 0.0)
  // higher Hermite modes decay faster
  assert_true(p.hermite_mode(2, 1.0) < p.hermite_mode(1, 1.0))
}

///|
test "T-FP-2 forward/backward duality: d/dt E[f] = E[L f]" {
  let p = @fokkerplanck.fpe(0.5, 1.3, 0.9)
  let s = p.evolve([2.0, 4.0], 0.7)
  let dt = 1.0e-3
  let s_next = p.evolve([2.0, 4.0], 0.7 + dt)
  let s_prev = p.evolve([2.0, 4.0], 0.7 - dt)
  let f_sq = (z : Double) => z * z
  let f_id = (z : Double) => z
  let df_sq = (z : Double) => 2.0 * z
  let d2f_sq = (_z : Double) => 2.0
  let df_id = (_z : Double) => 1.0
  let d2f_id = (_z : Double) => 0.0
  // f = x^2
  let e_now = p.expectation(f_sq, s)
  let e_next = p.expectation(f_sq, s_next)
  let e_prev = p.expectation(f_sq, s_prev)
  let lhs = (e_next - e_prev) / (2.0 * dt)
  let rhs = p.backward(df_sq, d2f_sq, s)
  assert_true(@num.approx(lhs, rhs, 1.0e-5))
  assert_true(@num.approx(e_now, p.expectation(f_sq, s), 1.0e-12))
  // f = x
  let e_next1 = p.expectation(f_id, s_next)
  let e_prev1 = p.expectation(f_id, s_prev)
  let lhs1 = (e_next1 - e_prev1) / (2.0 * dt)
  let rhs1 = p.backward(df_id, d2f_id, s)
  assert_true(@num.approx(lhs1, rhs1, 1.0e-5))
}

///|
test "T-FP-3 quotient: circle Fourier modes and Haar stationarity" {
  // semigroup law of the mode decay
  let d1 = @fokkerplanck.circle_mode_decay(1, 0.3, 0.4, 1.0)
  let d2 = @fokkerplanck.circle_mode_decay(1, 0.3, 0.6, 1.0)
  let d12 = @fokkerplanck.circle_mode_decay(1, 0.3, 1.0, 1.0)
  assert_true(@num.approx(d1 * d2, d12, 1.0e-12))
  // higher modes decay strictly faster
  assert_true(@fokkerplanck.circle_mode_decay(2, 0.3, 0.4, 1.0) < d1)
  // uniform density is stationary: entropy of Haar measure is 0
  assert_true(@num.approx(@fokkerplanck.circle_entropy(0.0, 1.0), 0.0, 1.0e-12))
  // an amplitude decays toward stationarity
  let a = 0.25 * d12
  assert_true(
    @fokkerplanck.circle_entropy(a, 1.0) <
    @fokkerplanck.circle_entropy(0.25, 1.0),
  )
}
