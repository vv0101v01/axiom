///|
fn approx(a : Double, b : Double, tol : Double) -> Bool {
  a >= b - tol && a <= b + tol
}

///|
test "local-global: polynomial identity certified on finite probes" {
  // (x+1)^2 == x^2 + 2x + 1 on all of R, from a 6-point grid
  let x = @syntax.v(index=0)
  let lhs = (x + @syntax.c(value=1.0)) * (x + @syntax.c(value=1.0))
  let rhs = x * x + @syntax.c(value=2.0) * x + @syntax.c(value=1.0)
  match
    @proof.poly_identity_cert(
      lhs~,
      rhs~,
      degree_bound=2,
      grid=[-2.0, -0.5, 0.0, 0.7, 1.3, 3.0],
      tol=1.0e-12,
    ) {
    Ok(cert) =>
      assert_true(
        @proof.Cert::to_text(cert).contains("identity holds on all of R"),
      )
    Err(_) => abort("must certify")
  }
  // a genuine non-identity is REFUTED with a witness point
  let wrong = x * x + @syntax.c(value=2.0)
  match
    @proof.poly_identity_cert(
      lhs~,
      rhs=wrong,
      degree_bound=2,
      grid=[-2.0, -0.5, 0.0, 0.7, 1.3, 3.0],
      tol=1.0e-12,
    ) {
    Ok(_) => abort("must refute")
    Err(w) => assert_true(w.message.contains("differ"))
  }
  // non-polynomial input refused
  match
    @proof.poly_identity_cert(
      lhs=@syntax.exp(arg=x),
      rhs~,
      degree_bound=2,
      grid=[0.0, 1.0, 2.0],
      tol=1.0e-12,
    ) {
    Ok(_) => abort("must refuse")
    Err(w) => assert_true(w.message.contains("not a polynomial"))
  }
}

///|
test "contradiction: non-negativity of (x^2 - 1)^2 certified and refuted cases" {
  let x = @syntax.v(index=0)
  let f = (x * x - @syntax.c(value=1.0)) * (x * x - @syntax.c(value=1.0))
  match
    @proof.nonnegativity_cert(
      f~,
      lo=-3.0,
      hi=3.0,
      grid=201,
      lipschitz=0.5,
      outside=4.0,
      tol=0.05,
    ) {
    Ok(cert) => assert_true(@proof.Cert::to_text(cert).contains("f >= 0 on R"))
    Err(w) => abort("must certify: " + w.message)
  }
  // g(x) = x - 2 is negative on part of the interval -> witness
  let g = x - @syntax.c(value=2.0)
  match
    @proof.nonnegativity_cert(
      f=g,
      lo=0.0,
      hi=4.0,
      grid=9,
      lipschitz=1.0,
      outside=1.0,
      tol=1.0e-12,
    ) {
    Ok(_) => abort("must refute")
    Err(w) => assert_true(w.message.contains("negation holds"))
  }
  // too-coarse grid + large Lipschitz -> honestly inconclusive
  match
    @proof.nonnegativity_cert(
      f~,
      lo=-3.0,
      hi=3.0,
      grid=3,
      lipschitz=100.0,
      outside=4.0,
      tol=1.0e-12,
    ) {
    Ok(_) => abort("must be inconclusive")
    Err(w) => assert_true(w.message.contains("inconclusive"))
  }
}

///|
test "probabilistic: Hoeffding/Bernstein give explicit tolerances, and refuse bad input" {
  match @proof.hoeffding_cert(n=10000, range=2.0, delta=0.01) {
    Ok(cert) => {
      // eps = 2 * sqrt(ln(200)/20000) ~ 0.02747
      assert_true(approx(cert.bound, 0.0325524, 1.0e-5))
      assert_true(cert.bound > 0.03 && cert.bound < 0.04)
    }
    Err(m) => abort("must certify: " + m)
  }
  match @proof.hoeffding_cert(n=0, range=2.0, delta=0.01) {
    Ok(_) => abort("must refuse n = 0")
    Err(m) => assert_true(m.contains("positive"))
  }
  match @proof.bernstein_cert(n=500, var_bound=1.5, bound=3.0, delta=0.05) {
    Ok(cert) => assert_true(cert.bound > 0.0 && cert.bound < 0.5)
    Err(m) => abort("must certify: " + m)
  }
  match @proof.bernstein_cert(n=500, var_bound=-1.0, bound=3.0, delta=0.05) {
    Ok(_) => abort("must refuse negative variance")
    Err(m) => assert_true(m.contains("non-negative"))
  }
}

///|
test "coinduction: contraction certificate over an infinite horizon" {
  match @proof.contraction_cert(lipschitz=0.5, steps=10, start_error=1.0) {
    Ok(cert) => assert_true(approx(cert.bound, 0.001953125, 1.0e-9)) // 0.5^10 / 0.5... = 1/512? 0.5^10/(1-0.5) = 2*0.5^10 = 0.001953125
    Err(m) => abort("must certify: " + m)
  }
  // L >= 1 is NOT a contraction: real refusal
  match @proof.contraction_cert(lipschitz=1.0, steps=10, start_error=1.0) {
    Ok(_) => abort("must refuse")
    Err(m) => assert_true(m.contains("not a contraction"))
  }
}

///|
test "transfinite: Kleene omega-limit captured at a computable stage" {
  match @proof.kleene_stages(lipschitz=0.5, eps=0.01) {
    Ok(cert) => assert_true(cert.bound >= 6.0 && cert.bound <= 12.0) // 0.5^n/0.5 <= 0.01 -> n >= 8
    Err(m) => abort("must certify: " + m)
  }
  match @proof.kleene_stages(lipschitz=1.2, eps=0.01) {
    Ok(_) => abort("must refuse divergent chain")
    Err(m) => assert_true(m.contains("contractive"))
  }
}

///|
test "compactness: finite-basis stationarity with tail bound" {
  // residuals from a nearly-stationary OU discretization
  match
    @proof.stationarity_cert(
      residuals=[0.001, -0.0005, 0.0002, 0.0],
      tail_bound=0.0005,
      tol=0.002,
    ) {
    Ok(cert) =>
      assert_true(@proof.Cert::to_text(cert).contains("stationary on R"))
    Err(w) => abort("must certify: " + w.message)
  }
  // one stubborn mode -> witness naming it
  match
    @proof.stationarity_cert(
      residuals=[0.001, 0.05, 0.0002],
      tail_bound=0.0005,
      tol=0.002,
    ) {
    Ok(_) => abort("must refute")
    Err(w) => assert_true(w.message.contains("basis element 1"))
  }
}

///|
test "universal property: Gaussian maximizes entropy — verified by the gap" {
  // two-point law, variance matched by the cert's own second moment
  match
    @proof.maxentropy_cert(
      atoms=[-1.0, 1.0],
      weights=[0.5, 0.5],
      variance=1.0,
      tol=1.0e-9,
    ) {
    Ok(cert) => assert_true(cert.bound > 0.0) // Gaussian gap positive for non-Gaussian law
    Err(w) => abort("must certify: " + w.message)
  }
  // claimed variance inconsistent with atoms -> witness
  match
    @proof.maxentropy_cert(
      atoms=[-1.0, 1.0],
      weights=[0.5, 0.5],
      variance=4.0,
      tol=1.0e-9,
    ) {
    Ok(_) => abort("must refute")
    Err(w) => assert_true(w.message.contains("claimed variance"))
  }
  // negative weight -> witness
  match
    @proof.maxentropy_cert(
      atoms=[-1.0, 1.0],
      weights=[1.5, -0.5],
      variance=1.0,
      tol=1.0e-9,
    ) {
    Ok(_) => abort("must refute")
    Err(w) => assert_true(w.message.contains("negative weight"))
  }
}

///|
test "bijective: mutual-inverse check, permutation explosion, Burnside" {
  // bijection on Z_n: x -> (3x + 1) mod 7 with inverse
  match
    @proof.check_bijection(
      fwd=i => (3 * i + 1) % 7,
      bwd=j => {
        5 *
        (
          (
          // inverse of 3x+1 mod 7: 3^{-1} = 5 (3*5=15=1 mod 7); x = 5(j-1) mod 7
            j + 6
          ) %
          7
        ) %
        7
      },
      size=7,
    ) {
    Ok(cert) =>
      assert_true(@proof.Cert::to_text(cert).contains("mutually inverse"))
    Err(w) => abort("must certify: " + w.message)
  }
  // broken inverse -> witness with the failing index
  match @proof.check_bijection(fwd=i => i, bwd=j => j + 1, size=5) {
    Ok(_) => abort("must refute")
    Err(w) => assert_true(w.message.contains("!="))
  }
  // explosion refusal
  match @proof.perm_count(k=20) {
    Ok(_) => abort("must refuse")
    Err(m) => assert_true(m.contains("explosion"))
  }
  match @proof.perm_count(k=8) {
    Ok(f) => assert_eq(f, 40320)
    Err(_) => abort("8! fits")
  }
  // Burnside: identity + flip on 4 points: fixes 4 and 2 -> |X/G| = 3
  match @proof.orbit_count_burnside(fixed_point_counts=[4, 2], group_order=2) {
    Ok(n) => assert_eq(n, 3)
    Err(m) => abort("must certify: " + m)
  }
  match @proof.orbit_count_burnside(fixed_point_counts=[4, 3], group_order=2) {
    Ok(_) => abort("must refuse inconsistent counts")
    Err(m) => assert_true(m.contains("divisible"))
  }
  // label switching: all 5! labellings collapse to one gauge orbit
  match @proof.label_switching_cert(k=5) {
    Ok(cert) => {
      assert_true(@proof.Cert::to_text(cert).contains("1 gauge orbit"))
      assert_true(cert.bound == 120.0)
    }
    Err(w) => abort("must certify: " + w.message)
  }
}
