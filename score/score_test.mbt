///|
/// Theorem tests T-SCORE-1 .. T-SCORE-3 (docs/PROOFS.md).
test "T-SCORE-1 Hyvarinen fit recovers the true score; Z never enters" {
  let rng = @num.Rng::new(31.0)
  let data = rng.normals(20000, 1.5, 1.2)
  let fit = @score.fit_hyvarinen(data, 600)
  assert_true(@num.approx(fit.mu, 1.5, 0.05))
  assert_true(@num.approx(fit.sigma, 1.2, 0.05))
  // the fitted model minimizes the empirical Hyvarinen loss
  let best = fit.hyvarinen_loss(data)
  let worse = @score.score_model(1.2, 1.5).hyvarinen_loss(data)
  assert_true(best < worse)
  // score values match the analytic score of the true model
  assert_true(@num.approx(fit.score(2.0), -(2.0 - 1.5) / (1.2 * 1.2), 0.05))
}

///|
test "T-SCORE-2 denoising duality: DSM recovers the smoothed score" {
  let rng = @num.Rng::new(41.0)
  let data = rng.normals(8000, 0.5, 1.0)
  let tau = 0.4
  let fit = @score.fit_dsm(data, tau, 8000, 7.0, 1200, 0.05)
  // population optimum: score of N(mu, sigma^2 + tau^2)
  let target_sigma = Double::sqrt(@num.variance_mle(data) + tau * tau)
  assert_true(@num.approx(fit.mu, @num.mean(data), 0.05))
  assert_true(@num.approx(fit.sigma, target_sigma, 0.05))
  // the DSM loss at the fit is below the loss at the clean-score model
  let clean = @score.score_model(0.5, 1.0)
  assert_true(
    fit.dsm_loss(data, tau, 4000, 3.0) <=
    clean.dsm_loss(data, tau, 4000, 3.0) + 1.0e-6,
  )
}

///|
test "T-SCORE-3 quotient: sign-fixed fit is optimal on symmetric data" {
  let rng = @num.Rng::new(53.0)
  let half = rng.normals(5000, 0.0, 1.3)
  // symmetrize: even empirical measure
  let data = Array::make(10000, 0.0)
  let mut i = 0
  while i < 5000 {
    data[i] = half[i]
    data[i + 5000] = -half[i]
    i += 1
  }
  let unconstrained = @score.fit_hyvarinen(data, 600)
  let quotient = @score.fit_quotient(data, 600)
  // the gauge mu = 0 is the unconstrained optimum at symmetric data
  assert_true(@num.approx(unconstrained.mu, 0.0, 1.0e-6))
  assert_true(@num.approx(quotient.mu, 0.0, 1.0e-15))
  assert_true(@num.approx(quotient.sigma, unconstrained.sigma, 1.0e-6))
  // oddness of the quotient score: s(-x) = -s(x) exactly
  let x = 0.83
  assert_true(@num.approx(quotient.score(-x), -quotient.score(x), 1.0e-15))
}
