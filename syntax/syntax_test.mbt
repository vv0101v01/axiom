///|
fn approx(a : Double, b : Double, tol : Double) -> Bool {
  a >= b - tol && a <= b + tol
}

///|
/// Theorem/feature tests for the eDSL: multi-interpreter consistency
/// (the universal property in action) and *real failure modes*.
test "operator overloading builds U(x) = (x - mu)^2 / (2 sigma^2)" {
  let x = @syntax.v(index=0)
  let mu = 1.5
  let s = 1.2
  let u = (x - @syntax.c(value=mu)) *
    (x - @syntax.c(value=mu)) /
    @syntax.c(value=2.0 * s * s)
  // numeric interpreter
  match @syntax.eval(u, [3.0]) {
    Ok(val) =>
      assert_true(
        approx(val, (3.0 - 1.5) * (3.0 - 1.5) / (2.0 * 1.44), 1.0e-12),
      )
    Err(_) => abort("eval must succeed")
  }
  // symbolic gradient: dU/dx = (x - mu)/sigma^2
  let du = @syntax.grad(u, 0)
  match @syntax.eval(du, [3.0]) {
    Ok(val) => assert_true(approx(val, (3.0 - 1.5) / 1.44, 1.0e-12))
    Err(_) => abort("eval must succeed")
  }
  // forward-AD interpreter agrees with the symbolic one (multi-interpreter)
  match @syntax.eval_dual(du, [3.0], [1.0]) {
    Ok(d) => assert_true(approx(d.dot, 1.0 / 1.44, 1.0e-12))
    Err(_) => abort("eval_dual must succeed")
  }
}

///|
test "symbolic grad and forward AD agree on a transcendental composite" {
  let x = @syntax.v(index=0)
  let e = @syntax.exp(arg=x) *
    @syntax.sin(arg=x) /
    (x * x + @syntax.c(value=1.0)) +
    @syntax.tanh(arg=@syntax.ln(arg=x * x))
  let g = @syntax.grad(e, 0)
  let mut i = 0
  let pts = [0.3, 0.7, 1.4, 2.2]
  while i < pts.length() {
    let env = [pts[i]]
    let symbolic = match @syntax.eval(g, env) {
      Ok(val) => val
      Err(_) => abort("grad eval must succeed")
    }
    let dual = match @syntax.eval_dual(e, env, [1.0]) {
      Ok(d) => d.dot
      Err(_) => abort("eval_dual must succeed")
    }
    assert_true(approx(symbolic, dual, 1.0e-9))
    i += 1
  }
}

///|
test "the universal fold factors pretty and a custom interpreter" {
  // custom interpreter via fold: count the AST nodes
  let x = @syntax.v(index=0)
  let e = x * x + @syntax.c(value=2.0) * x
  let nodes = @syntax.fold(
    e,
    lit=_ => 1,
    varr=_ => 1,
    add=(a, b) => a + b + 1,
    sub=(a, b) => a + b + 1,
    mul=(a, b) => a + b + 1,
    div=(a, b) => a + b + 1,
    neg=a => a + 1,
    powf=(a, _) => a + 1,
    expf=a => a + 1,
    lnf=a => a + 1,
    sinf=a => a + 1,
    cosf=a => a + 1,
    tanhf=a => a + 1,
  )
  // x*x + 2*x : nodes = (x,x,*) (2,x,*) (+) -> 7 leaves/ops... exact count:
  // Mul(x,x)=3, Mul(Lit2,x)=3, Add=1 => 7
  assert_eq(nodes, 7)
  inspect(@syntax.pretty(x * x), content="(x0 * x0)")
  inspect(@syntax.degree(e), content="2")
  inspect(@syntax.degree(@syntax.exp(arg=x)), content="-1")
}

///|
test "simplification: constant folding and identities" {
  let x = @syntax.v(index=0)
  let e = @syntax.simplify(x * @syntax.c(value=1.0) + @syntax.c(value=0.0))
  assert_true(@syntax.same_expr(e, x))
  let z = @syntax.simplify(x - x)
  assert_true(@syntax.same_expr(z, @syntax.c(value=0.0)))
  let cf = @syntax.simplify(
    @syntax.c(value=2.0) * @syntax.c(value=3.0) + @syntax.c(value=1.0),
  )
  assert_true(@syntax.same_expr(cf, @syntax.c(value=7.0)))
  // grad of x^3 is 3 x^2 after simplification
  let g = @syntax.grad(@syntax.pow(base=x, exponent=3), 0)
  match @syntax.eval(g, [2.0]) {
    Ok(val) => assert_true(approx(val, 12.0, 1.0e-12))
    Err(_) => abort("must eval")
  }
}

///|
test "failure is real: bad input is reported, not silently green" {
  let x = @syntax.v(index=0)
  // domain error
  match @syntax.eval(@syntax.ln(arg=x - @syntax.c(value=5.0)), [1.0]) {
    Ok(_) => abort("must fail: ln of negative")
    Err(e) =>
      assert_true(
        @syntax.EvalError::to_text(e) == "domain error: ln of non-positive",
      )
  }
  // unbound variable
  match @syntax.eval(@syntax.v(index=3), [1.0]) {
    Ok(_) => abort("must fail: unbound")
    Err(e) =>
      assert_true(@syntax.EvalError::to_text(e) == "unbound variable x3")
  }
  // division by zero
  match @syntax.eval(@syntax.c(value=1.0) / x, [0.0]) {
    Ok(_) => abort("must fail: div by zero")
    Err(_) => assert_true(true)
  }
  // overflow guard
  match @syntax.eval(@syntax.exp(arg=@syntax.c(value=800.0)), [0.0]) {
    Ok(_) => abort("must fail: overflow")
    Err(_) => assert_true(true)
  }
  // 0^(-1)
  match @syntax.eval(@syntax.pow(base=x, exponent=-1), [0.0]) {
    Ok(_) => abort("must fail: 0^-1")
    Err(_) => assert_true(true)
  }
}

///|
test "newtype algebras: LogProb adds in log space (Bayes), Linear does not" {
  let prior = @syntax.LogProb(-0.6931471805599453) // log 1/2
  let likelihood = @syntax.LogProb(-0.22314355131420976) // log 4/5
  let posterior = prior + likelihood
  assert_true(approx(posterior.val, -0.9162907318741551, 1.0e-12)) // log 2/5
  // marginalization: p(x) = p(x|A)p(A) + p(x|B)p(B)
  let a = @syntax.LogProb(-1.2)
  let b = @syntax.LogProb(-0.8)
  let mix = a.or(b)
  assert_true(mix.val > -0.3 && mix.val < -0.27)
  let lin = @syntax.Linear(2.0) * @syntax.Linear(3.0) + @syntax.Linear(1.0)
  assert_true(approx(lin.val, 7.0, 1.0e-15))
}
