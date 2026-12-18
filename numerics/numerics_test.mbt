///|
test "dot is Euclidean pairing (axiom NV-1)" {
  let a = [1.0, 2.0, 3.0, 4.0, 5.0]
  let b = [5.0, 4.0, 3.0, 2.0, 1.0]
  assert_eq(@numerics.dot(a, b), 35.0)
  assert_eq(@numerics.norm2([3.0, 4.0]), 5.0)
  assert_eq(@numerics.mean([1.0, 2.0, 3.0]), 2.0)
  assert_eq(
    @numerics.variance_mle([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]),
    4.0,
  )
}

///|
test "in-place kernels agree with functional versions" {
  let dst = [1.0, 1.0, 1.0]
  @numerics.add_scaled_inplace(dst, 2.0, [1.0, 2.0, 3.0])
  assert_eq(@numerics.dot(dst, [1.0, 1.0, 1.0]), 15.0)
  @numerics.scale_inplace(dst, 0.5)
  assert_eq(@numerics.dot(dst, [1.0, 1.0, 1.0]), 7.5)
}

///|
test "linear algebra: solve, cholesky, inverse, quadratic form" {
  let a = @numerics.Mat::make(2, 2, [4.0, 1.0, 1.0, 3.0])
  match a.solve([1.0, 2.0]) {
    Some(x) => {
      assert_true(@numerics.approx(x[0], 1.0 / 11.0, 1.0e-12))
      assert_true(@numerics.approx(x[1], 7.0 / 11.0, 1.0e-12))
    }
    None => abort("solve must succeed")
  }
  match a.cholesky() {
    Some(l) => {
      let ll = l.matmul(l.transpose())
      assert_true(@numerics.approx(ll.get(0, 0), 4.0, 1.0e-12))
      assert_true(@numerics.approx(ll.get(0, 1), 1.0, 1.0e-12))
      assert_true(@numerics.approx(ll.get(1, 1), 3.0, 1.0e-12))
    }
    None => abort("cholesky must succeed on SPD")
  }
  match a.inverse() {
    Some(inv) => {
      let id = a.matmul(inv)
      assert_true(@numerics.approx(id.get(0, 0), 1.0, 1.0e-12))
      assert_true(@numerics.approx(id.get(1, 1), 1.0, 1.0e-12))
      assert_true(@numerics.approx(id.get(0, 1), 0.0, 1.0e-12))
    }
    None => abort("inverse must succeed")
  }
  assert_true(@numerics.approx(a.quadratic([1.0, 1.0]), 9.0, 1.0e-12))
  let bad = @numerics.Mat::make(2, 2, [1.0, 2.0, 2.0, 4.0])
  assert_true(bad.cholesky() is None)
  assert_true(bad.solve([1.0, 1.0]) is None)
}

///|
test "rank-1 outer update accumulates Fisher statistics" {
  let m = @numerics.Mat::eye(2)
  m.outer_update(1.0, [1.0, 2.0], [3.0, 4.0])
  assert_eq(m.get(0, 0), 4.0)
  assert_eq(m.get(0, 1), 4.0)
  assert_eq(m.get(1, 0), 6.0)
  assert_eq(m.get(1, 1), 9.0)
}

///|
test "RNG is deterministic and correctly normalized" {
  let r1 = @numerics.Rng::new(42.0)
  let r2 = @numerics.Rng::new(42.0)
  let mut same = true
  let mut in_unit = true
  let mut i = 0
  while i < 100 {
    let u1 = r1.next_uniform()
    let u2 = r2.next_uniform()
    if u1 != u2 {
      same = false
    }
    if !(u1 > 0.0 && u1 < 1.0) {
      in_unit = false
    }
    i += 1
  }
  assert_true(same)
  assert_true(in_unit)
  // moments of N(0,1): mean ~ 0, second moment ~ 1 (deterministic seed)
  let r = @numerics.Rng::new(7.0)
  let xs = r.normals(20000, 0.0, 1.0)
  assert_true(@numerics.approx(@numerics.mean(xs), 0.0, 0.03))
  let mut m2 = 0.0
  let mut j = 0
  while j < xs.length() {
    m2 += xs[j] * xs[j]
    j += 1
  }
  assert_true(@numerics.approx(m2 / xs.length().to_double(), 1.0, 0.05))
}

///|
test "special functions match known values" {
  assert_true(
    @numerics.approx(
      @numerics.logsumexp([0.0, 0.0]),
      0.6931471805599453,
      1.0e-12,
    ),
  )
  assert_true(
    @numerics.approx(
      @numerics.log_normal_pdf(0.0, 0.0, 1.0),
      -0.9189385332046727,
      1.0e-12,
    ),
  )
  assert_true(@numerics.approx(@numerics.sigmoid(0.0), 0.5, 1.0e-12))
  assert_true(
    @numerics.approx(@numerics.softplus(0.0), 0.6931471805599453, 1.0e-12),
  )
  // Gauss-Hermite 3-point is exact on degree <= 5: E[Z^4] = 3
  let m4 = @numerics.gauss_hermite3(z => z * z * z * z)
  assert_true(@numerics.approx(m4, 3.0, 1.0e-12))
  let m0 = @numerics.gauss_hermite3_shifted(x => x, 2.0, 3.0)
  assert_true(@numerics.approx(m0, 2.0, 1.0e-12))
}
