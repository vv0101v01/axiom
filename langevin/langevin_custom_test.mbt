///|
fn approx(a : Double, b : Double, tol : Double) -> Bool {
  a >= b - tol && a <= b + tol
}

///|
test "T-LNG-5 custom eDSL potential: symbolic gradient drives the sampler; input decides output" {
  // U(x) = x^4/4 - x^2/2 (double well): drift b(x) = -(x^3 - x)
  let x = @syntax.v(index=0)
  let v_expr = @syntax.pow(base=x, exponent=4) / @syntax.c(value=4.0) -
    x * x / @syntax.c(value=2.0)
  let pot = @langevin.Pot::Custom(v_expr)
  match pot.checked_drift(1.0) {
    Ok(b) => assert_true(approx(b, 0.0, 1.0e-12)) // -(1 - 1) = 0
    Err(e) => abort("must evaluate: " + e)
  }
  match pot.checked_drift(2.0) {
    Ok(b) => assert_true(approx(b, -(8.0 - 2.0), 1.0e-12)) // -(8-2) = -6
    Err(e) => abort("must evaluate: " + e)
  }
  // different potential -> genuinely different trajectory under the same noise
  let s1 = @langevin.sde(pot, 0.02, 300).ula(1.5, 13.0)
  let s2 = @langevin.sde(@langevin.Pot::Quadratic(0.0, 1.0), 0.02, 300).ula(
    1.5, 13.0,
  )
  let mut diff = 0.0
  let mut i = 0
  while i < s1.length() {
    diff += Double::abs(s1[i] - s2[i])
    i += 1
  }
  assert_true(diff > 1.0)
  // energy interpreter agrees: U(1) = 1/4 - 1/2 = -0.25
  assert_true(@num.approx(pot.energy(1.0), -0.25, 1.0e-12))
}

///|
test "T-LNG-6 checked API fails loudly on a broken custom potential" {
  // U(x) = x^{-1} : grad = -x^{-2}, a domain error at x = 0
  let x = @syntax.v(index=0)
  let pot = @langevin.Pot::Custom(@syntax.pow(base=x, exponent=-1))
  match pot.checked_drift(0.0) {
    Ok(_) => abort("must fail: domain error in grad path")
    Err(msg) => assert_true(msg.contains("custom potential evaluation failed"))
  }
  match @langevin.sde(pot, 0.1, 10).ula_checked(0.0, 7.0) {
    Ok(_) => abort("must fail the trajectory")
    Err(msg) => assert_true(msg.contains("evaluation failed"))
  }
}
