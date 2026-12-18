///|
/// Theorem tests T-MLE-1 .. T-MLE-4 (docs/PROOFS.md).
test "T-MLE-1 dual MLE = moment matching on the classic sample" {
  let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
  let spec = @mle.mle_spec(@mle.Family::Gaussian, data)
  let p = spec.fit(@mle.Algo::Dual)
  assert_true(@num.approx(p[0], 5.0, 1.0e-12))
  assert_true(@num.approx(p[1], 2.0, 1.0e-12))
  // Bernoulli moment matching
  let bdata = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]
  let bspec = @mle.mle_spec(@mle.Family::Bernoulli, bdata)
  let bp = bspec.fit(@mle.Algo::Dual)
  assert_true(@num.approx(bp[0], 0.7, 1.0e-12))
  // duality: theta = grad A*(p) satisfies grad A(theta) = p
  assert_true(
    @num.approx(@num.sigmoid(@mle.bernoulli_natural(0.7)), 0.7, 1.0e-12),
  )
}

///|
test "T-MLE-2 orthogonal cross-fit estimator is Fisher-consistent" {
  let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
  let spec = @mle.mle_spec(@mle.Family::Gaussian, data)
  let p = spec.fit(@mle.Algo::Orthogonal)
  assert_true(@num.approx(p[0], 5.0, 1.0e-12))
  // cross-fit variance matches the MLE variance on symmetric folds
  assert_true(@num.approx(p[1], 2.0, 0.75))
  // mixture: moments recover (a, s) = (2, 1) from a deterministic sample
  let rng = @num.Rng::new(11.0)
  let mix = Array::make(20000, 0.0)
  let mut i = 0
  while i < 20000 {
    let sgn = if rng.next_uniform() < 0.5 { -1.0 } else { 1.0 }
    mix[i] = sgn * 2.0 + rng.next_normal()
    i += 1
  }
  let mspec = @mle.mle_spec(@mle.Family::SymMixture2, mix)
  let mp = mspec.fit(@mle.Algo::Orthogonal)
  assert_true(@num.approx(mp[0], 2.0, 0.15))
  assert_true(@num.approx(mp[1], 1.0, 0.15))
}

///|
test "T-MLE-3 quotient: likelihood is orbit-invariant, gauge is canonical" {
  let rng = @num.Rng::new(23.0)
  let mix = Array::make(4000, 0.0)
  let mut i = 0
  while i < 4000 {
    let sgn = if rng.next_uniform() < 0.5 { -1.0 } else { 1.0 }
    mix[i] = sgn * 1.5 + rng.next_normal() * 0.8
    i += 1
  }
  let spec = @mle.mle_spec(@mle.Family::SymMixture2, mix)
  let q = spec.fit(@mle.Algo::Quotient)
  // fundamental domain: a >= 0, s > 0
  assert_true(q[0] >= 0.0)
  assert_true(q[1] > 0.0)
  // likelihood constant on the orbit (label switching)
  let rel = spec.orbit_relabel(q)
  assert_true(
    @num.approx(spec.log_likelihood(q), spec.log_likelihood(rel), 1.0e-9),
  )
  // quotient coordinates are invariant polynomials
  let cq = spec.quotient_coords(q)
  let cr = spec.quotient_coords(rel)
  assert_true(@num.approx(cq[0], cr[0], 1.0e-12))
  assert_true(@num.approx(cq[1], cr[1], 1.0e-12))
  // Gaussian sign flip: same likelihood, |sigma| gauge
  let gdata = [1.0, 2.0, 3.0, 4.0]
  let gspec = @mle.mle_spec(@mle.Family::Gaussian, gdata)
  let gq = gspec.fit(@mle.Algo::Quotient)
  assert_true(gq[1] > 0.0)
  let grel = gspec.orbit_relabel(gq)
  assert_true(
    @num.approx(gspec.log_likelihood(gq), gspec.log_likelihood(grel), 1.0e-12),
  )
}

///|
test "T-MLE-4 algorithms agree where the theory says they must" {
  let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
  let spec = @mle.mle_spec(@mle.Family::Gaussian, data)
  let d = spec.fit(@mle.Algo::Dual)
  let q = spec.fit(@mle.Algo::Quotient)
  let o = spec.fit(@mle.Algo::Orthogonal)
  assert_true(@num.approx(d[0], q[0], 1.0e-12))
  assert_true(@num.approx(d[0], o[0], 1.0e-12))
  // Bernoulli: all three collapse to the sample mean
  let bdata = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
  let bspec = @mle.mle_spec(@mle.Family::Bernoulli, bdata)
  assert_true(
    @num.approx(
      bspec.fit(@mle.Algo::Orthogonal)[0],
      bspec.fit(@mle.Algo::Dual)[0],
      1.0e-12,
    ),
  )
  assert_true(
    @num.approx(
      bspec.fit(@mle.Algo::Dual)[0],
      bspec.fit(@mle.Algo::Quotient)[0],
      1.0e-12,
    ),
  )
}
