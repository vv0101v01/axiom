///|
/// Theorem tests T-FIM-1 .. T-FIM-3 (docs/PROOFS.md).
test "T-FIM-1 information identity: empirical Fisher = model Fisher" {
  let rng = @num.Rng::new(61.0)
  let data = rng.normals(20000, 0.3, 1.4)
  let spec = @fisher.fisher_spec(@fisher.FisherFamily::Gaussian1, [0.3, 1.4])
  let emp = spec.empirical_fisher(data)
  let mod = spec.model_fisher()
  assert_true(@num.approx(emp.get(0, 0), mod.get(0, 0), 0.05))
  assert_true(@num.approx(emp.get(1, 1), mod.get(1, 1), 0.06))
  assert_true(@num.approx(emp.get(0, 1), 0.0, 0.05))
  // closed form: diag(1/sigma^2, 2/sigma^2) (Fisher for (mu, sigma))
  assert_true(@num.approx(mod.get(0, 0), 1.0 / (1.4 * 1.4), 1.0e-12))
  assert_true(@num.approx(mod.get(1, 1), 2.0 / (1.4 * 1.4), 1.0e-12))
}

///|
test "T-FIM-2 dual: KL is the local quadratic form; Hessian of A = F" {
  let spec = @fisher.fisher_spec(@fisher.FisherFamily::Gaussian1, [0.0, 1.3])
  // KL(p_theta || p_{theta+d}) / (1/2 d^T F d) -> 1 as d -> 0
  let r1 = spec.kl_quadratic([0.001, 0.001])
  assert_true(@num.approx(r1, 1.0, 0.002))
  let r2 = spec.kl_quadratic([0.0001, -0.0002])
  assert_true(@num.approx(r2, 1.0, 0.0005))
  // Legendre duality: Hess A(eta) = covariance of sufficient statistics
  let eta = @fisher.gaussian_natural(0.0, 1.3)
  let h = @fisher.partition_hessian(eta[0], eta[1])
  let s2 = 1.3 * 1.3
  assert_true(@num.approx(h.get(0, 0), s2, 1.0e-4))
  assert_true(@num.approx(h.get(1, 1), 2.0 * s2 * s2, 1.0e-3))
  assert_true(@num.approx(h.get(0, 1), 0.0, 1.0e-4))
  // Cramer-Rao: the sample mean attains the dual bound
  let rng = @num.Rng::new(67.0)
  let data = rng.normals(20000, 0.0, 1.3)
  assert_true(@num.approx(@fisher.cramer_ratio(data, 1.3), 1.0, 0.05))
}

///|
test "T-FIM-3 quotient: gauge singularity removed by u = a^2" {
  // at a = 0 the model is sign-symmetric: information in a vanishes
  assert_true(@fisher.fisher_aa(0.0, 1.0, 100, 1.0) == 0.0)
  let small = @fisher.fisher_aa(0.05, 1.0, 40000, 2.0)
  assert_true(small < 0.01)
  // the quotient coordinate u = a^2 has finite information at a -> 0
  let iuu = @fisher.fisher_uu(0.05, 1.0, 40000, 2.0)
  assert_true(@num.approx(iuu, 0.5, 0.06))
  // quotient score limit check: d_u log p -> (x^2 - s^2)/(2 s^4)
  let a = 1.0e-4
  let x = 1.7
  let g_a = @fisher.mixture_score_a(a, 1.0, x)
  let g_u = g_a / (2.0 * a)
  let limit = (x * x - 1.0) / 2.0
  assert_true(@num.approx(g_u, limit, 1.0e-3))
}
