///|
/// Theorem tests T-ELBO-1 .. T-ELBO-4 (docs/PROOFS.md).
test "T-ELBO-1 ELBO = log p(x) - KL(q || posterior), bound is valid" {
  let p = @elbo.vi_problem(2.0, 1.0, 0.8)
  let post = p.posterior()
  let le = p.log_evidence()
  // exact identity at several guides
  let guides = [[0.0, 1.0], [1.0, 0.5], [2.5, 1.7]]
  let mut i = 0
  while i < guides.length() {
    let mu = guides[i][0]
    let s = guides[i][1]
    let e = p.elbo(mu, s)
    assert_true(@num.approx(e, le - p.elbo_gap(mu, s), 1.0e-12))
    // the bound
    assert_true(e <= le + 1.0e-12)
    i += 1
  }
  // tightness exactly at the posterior
  assert_true(@num.approx(p.elbo(post[0], post[1]), le, 1.0e-12))
  assert_true(p.elbo_gap(post[0], post[1]) < 1.0e-12)
}

///|
test "T-ELBO-2 dual: Newton reaches the tight guide (sup = evidence)" {
  let p = @elbo.vi_problem(1.3, 1.1, 0.6)
  let post = p.posterior()
  let q = p.optimize_dual(50)
  assert_true(@num.approx(q[0], post[0], 1.0e-6))
  assert_true(@num.approx(q[1], post[1], 1.0e-6))
  assert_true(@num.approx(p.elbo(q[0], q[1]), p.log_evidence(), 1.0e-9))
}

///|
test "T-ELBO-3 orthogonal: reparameterized CV gradients match analytic" {
  let p = @elbo.vi_problem(2.0, 1.0, 0.8)
  let g = p.grad_orthogonal(1.2, 0.9, 40000, 17.0)
  let ga = p.elbo_grad(1.2, 0.9)
  assert_true(@num.approx(g[0], ga[0], 0.05))
  assert_true(@num.approx(g[1], ga[1], 0.05))
  // at the optimum the expected gradient vanishes
  let post = p.posterior()
  let g0 = p.grad_orthogonal(post[0], post[1], 40000, 19.0)
  assert_true(@num.approx(g0[0], 0.0, 0.05))
  assert_true(@num.approx(g0[1], 0.0, 0.05))
}

///|
test "T-ELBO-4 quotient: swap invariance and symmetric optimum" {
  let p2 = @elbo.vi_problem2(1.0, 1.0, 1.0, 0.7)
  // ELBO is constant on the swap orbit (exact: additive decomposition)
  let e1 = p2.elbo(0.4, 0.9, 1.3, 1.4)
  let sw = @elbo.swap_guide(0.4, 0.9, 1.3, 1.4)
  let e2 = p2.elbo(sw[0], sw[1], sw[2], sw[3])
  assert_true(@num.approx(e1, e2, 1.0e-15))
  // symmetric data -> quotient optimum is the shared-parameter posterior
  let q = p2.optimize_quotient(400, 0.15)
  let p1 = @elbo.vi_problem(1.0, 1.0, 0.7)
  let post = p1.posterior()
  assert_true(@num.approx(q[0], post[0], 1.0e-3))
  assert_true(@num.approx(q[1], post[1], 1.0e-3))
  // quotient optimum is a fixed point of the group action
  let sw2 = @elbo.swap_guide(q[0], q[1], q[0], q[1])
  assert_true(@num.approx(sw2[0], q[0], 1.0e-15))
}
