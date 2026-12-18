///|
/// Theorem tests T-LANG-1 .. T-LANG-3 (docs/PROOFS.md).
test "T-LANG-1 ULA: invariant measure exp(-U) with O(h) bias" {
  let s = @langevin.sde(@langevin.Pot::Quadratic(0.0, 1.0), 0.02, 20000)
  let xs = s.ula(0.0, 13.0)
  let m = @langevin.chain_mean(xs, 2000)
  let v = @langevin.chain_var(xs, 2000, m)
  // stationary mean is exact; variance carries the O(h) Euler bias
  assert_true(@num.approx(m, 0.0, 0.05))
  assert_true(@num.approx(v, 1.0, 0.06))
  // explicit AR(1) theory: Var = 1 / (1 - h/2) for sigma = 1
  assert_true(@num.approx(v, 1.0 / (1.0 - 0.02 / 2.0), 0.05))
}

///|
test "T-LANG-2 MALA: detailed balance gives the exact invariant law" {
  let s = @langevin.sde(@langevin.Pot::Quadratic(1.0, 1.4), 0.2, 20000)
  let xs = s.mala(0.0, 23.0)
  let m = @langevin.chain_mean(xs, 2000)
  let v = @langevin.chain_var(xs, 2000, m)
  assert_true(@num.approx(m, 1.0, 0.1))
  // no discretization bias: tighter tolerance than ULA at 20x the step
  assert_true(@num.approx(v, 1.4 * 1.4, 0.1))
  // double-well sanity: symmetric landscape -> symmetric chain
  let dw = @langevin.sde(@langevin.Pot::DoubleWell(1.0), 0.05, 20000)
  let ys = dw.mala(1.0, 29.0)
  let my = @langevin.chain_mean(ys, 2000)
  assert_true(@num.approx(my, 0.0, 0.12))
}

///|
test "T-LANG-3 quotient: radial Langevin is Rayleigh (links T-COV-4)" {
  let s = @langevin.sde(@langevin.Pot::Radial(1.7), 0.01, 30000)
  let rs = s.radial_mala(1.0, 31.0)
  // quotient coordinate stays on the half-line
  let mut positive = true
  let mut i = 0
  while i < rs.length() {
    if rs[i] <= 0.0 {
      positive = false
    }
    i += 1
  }
  assert_true(positive)
  // Rayleigh(1.7): E[r^2] = 2 sigma^2 (chain_var about 0 is E[r^2])
  let m2 = @langevin.chain_var(rs, 5000, 0.0)
  assert_true(@num.approx(m2, 2.0 * 1.7 * 1.7, 0.2))
}
