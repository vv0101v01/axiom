///|
/// -------- interpreters over the AST --------
/// The universal `fold` is the catamorphism of `Expr`: by the universal
/// property of the initial algebra, *every* interpreter of the language
/// factors through `fold` uniquely.  The interpreters below are the
/// concrete factorizations; `eval_dual` shows two algebras (real numbers,
/// dual numbers) sharing one syntax.

///|
/// Universal fold (catamorphism).  Every total interpreter is uniquely
/// determined by the algebra it supplies here.
pub fn[A] fold(
  e : Expr,
  lit~ : (Double) -> A,
  varr~ : (Int32) -> A,
  add~ : (A, A) -> A,
  sub~ : (A, A) -> A,
  mul~ : (A, A) -> A,
  div~ : (A, A) -> A,
  neg~ : (A) -> A,
  powf~ : (A, Int32) -> A,
  expf~ : (A) -> A,
  lnf~ : (A) -> A,
  sinf~ : (A) -> A,
  cosf~ : (A) -> A,
  tanhf~ : (A) -> A,
) -> A {
  match e {
    Lit(x) => lit(x)
    Var(i) => varr(i)
    Add(a, b) =>
      add(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
        fold(
          b,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Sub(a, b) =>
      sub(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
        fold(
          b,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Mul(a, b) =>
      mul(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
        fold(
          b,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Div(a, b) =>
      div(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
        fold(
          b,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Neg(a) =>
      neg(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Pow(a, k) =>
      powf(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
        k,
      )
    Exp(a) =>
      expf(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Ln(a) =>
      lnf(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Sin(a) =>
      sinf(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Cos(a) =>
      cosf(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
    Tanh(a) =>
      tanhf(
        fold(
          a,
          lit~,
          varr~,
          add~,
          sub~,
          mul~,
          div~,
          neg~,
          powf~,
          expf~,
          lnf~,
          sinf~,
          cosf~,
          tanhf~,
        ),
      )
  }
}

///|
/// -------- interpreter 1: numeric evaluation (fallible) --------
pub fn eval(e : Expr, env : Array[Double]) -> Result[Double, EvalError] {
  match e {
    Lit(x) => Ok(x)
    Var(i) =>
      if i < 0 || i >= env.length() {
        Err(EvalError::Unbound(i))
      } else {
        Ok(env[i])
      }
    Add(a, b) =>
      match eval(a, env) {
        Ok(x) =>
          match eval(b, env) {
            Ok(y) => Ok(x + y)
            Err(e) => Err(e)
          }
        Err(e) => Err(e)
      }
    Sub(a, b) =>
      match eval(a, env) {
        Ok(x) =>
          match eval(b, env) {
            Ok(y) => Ok(x - y)
            Err(e) => Err(e)
          }
        Err(e) => Err(e)
      }
    Mul(a, b) =>
      match eval(a, env) {
        Ok(x) =>
          match eval(b, env) {
            Ok(y) => Ok(x * y)
            Err(e) => Err(e)
          }
        Err(e) => Err(e)
      }
    Div(a, b) =>
      match eval(a, env) {
        Ok(x) =>
          match eval(b, env) {
            Ok(y) =>
              if y == 0.0 {
                Err(EvalError::Domain("division by zero"))
              } else {
                Ok(x / y)
              }
            Err(e) => Err(e)
          }
        Err(e) => Err(e)
      }
    Neg(a) =>
      match eval(a, env) {
        Ok(x) => Ok(-x)
        Err(e) => Err(e)
      }
    Pow(a, k) =>
      match eval(a, env) {
        Ok(x) =>
          if x == 0.0 && k < 0 {
            Err(EvalError::Domain("0 raised to a negative power"))
          } else {
            Ok(ipow(x, k))
          }
        Err(e) => Err(e)
      }
    Exp(a) =>
      match eval(a, env) {
        Ok(x) =>
          if x > 709.0 {
            Err(EvalError::Overflow("exp overflow"))
          } else {
            Ok(@math.exp(x))
          }
        Err(e) => Err(e)
      }
    Ln(a) =>
      match eval(a, env) {
        Ok(x) =>
          if x <= 0.0 {
            Err(EvalError::Domain("ln of non-positive"))
          } else {
            Ok(@math.ln(x))
          }
        Err(e) => Err(e)
      }
    Sin(a) =>
      match eval(a, env) {
        Ok(x) => Ok(@math.sin(x))
        Err(e) => Err(e)
      }
    Cos(a) =>
      match eval(a, env) {
        Ok(x) => Ok(@math.cos(x))
        Err(e) => Err(e)
      }
    Tanh(a) =>
      match eval(a, env) {
        Ok(x) => Ok(@math.tanh(x))
        Err(e) => Err(e)
      }
  }
}

///|
/// Integer power by binary exponentiation (negative exponent = inverse).
pub fn ipow(x : Double, k : Int32) -> Double {
  let n = if k < 0 { -k } else { k }
  let mut acc = 1.0
  let mut b = x
  let mut e = n
  while e > 0 {
    if e % 2 == 1 {
      acc *= b
    }
    b *= b
    e /= 2
  }
  if k < 0 {
    1.0 / acc
  } else {
    acc
  }
}

///|
/// -------- interpreter 2: forward automatic differentiation --------
/// `Dual` is the newtype of first-order jets with operator overloading;
/// interpreting the *same* AST into `Dual` arithmetic yields exact
/// directional derivatives — the multi-interpreter design.
pub struct Dual {
  val : Double
  dot : Double
}

///|
pub fn Dual::Dual(val~ : Double, dot~ : Double) -> Dual {
  Dual::{ val, dot, }
}

///|
pub impl Add for Dual with fn add(a, b) {
  Dual::{ val: a.val + b.val, dot: a.dot + b.dot, }
}

///|
pub impl Sub for Dual with fn sub(a, b) {
  Dual::{ val: a.val - b.val, dot: a.dot - b.dot, }
}

///|
pub impl Mul for Dual with fn mul(a, b) {
  Dual::{ val: a.val * b.val, dot: a.dot * b.val + a.val * b.dot, }
}

///|
pub impl Div for Dual with fn div(a, b) {
  Dual::{
    val: a.val / b.val,
    dot: (a.dot * b.val - a.val * b.dot) / (b.val * b.val),
  }
}

///|
pub impl Neg for Dual with fn neg(a) {
  Dual::{ val: -a.val, dot: -a.dot, }
}

///|
pub fn Dual::exp(self : Dual) -> Dual {
  let e = @math.exp(self.val)
  Dual::{ val: e, dot: self.dot * e, }
}

///|
pub fn Dual::ln(self : Dual) -> Dual {
  Dual::{ val: @math.ln(self.val), dot: self.dot / self.val, }
}

///|
pub fn Dual::sin(self : Dual) -> Dual {
  Dual::{ val: @math.sin(self.val), dot: self.dot * @math.cos(self.val), }
}

///|
pub fn Dual::cos(self : Dual) -> Dual {
  Dual::{ val: @math.cos(self.val), dot: -self.dot * @math.sin(self.val), }
}

///|
pub fn Dual::tanh(self : Dual) -> Dual {
  let t = @math.tanh(self.val)
  Dual::{ val: t, dot: self.dot * (1.0 - t * t), }
}

///|
pub fn Dual::ipow(self : Dual, k : Int32) -> Dual {
  // d/ds x^k = k x^(k-1) x'
  let val = ipow(self.val, k)
  if k == 0 {
    Dual::{ val: 1.0, dot: 0.0, }
  } else {
    let d = k.to_double() * ipow(self.val, k - 1) * self.dot
    Dual::{ val, dot: d, }
  }
}

///|
/// Evaluate `e` on dual numbers seeded with direction `dir` at `env`.
/// Returns value and directional derivative in one pass.
pub fn eval_dual(
  e : Expr,
  env : Array[Double],
  dir : Array[Double],
) -> Result[Dual, EvalError] {
  let n = env.length()
  let seed = Array::make(n, Dual::{ val: 0.0, dot: 0.0, })
  let mut i = 0
  while i < n {
    let d = if i < dir.length() { dir[i] } else { 0.0 }
    seed[i] = Dual::{ val: env[i], dot: d, }
    i += 1
  }
  eval_dual_rec(e, seed)
}

///|
fn eval_dual_rec(e : Expr, env : Array[Dual]) -> Result[Dual, EvalError] {
  match e {
    Lit(x) => Ok(Dual::{ val: x, dot: 0.0, })
    Var(i) =>
      if i < 0 || i >= env.length() {
        Err(EvalError::Unbound(i))
      } else {
        Ok(env[i])
      }
    Add(a, b) => bin(a, b, env, (x, y) => x + y)
    Sub(a, b) => bin(a, b, env, (x, y) => x - y)
    Mul(a, b) => bin(a, b, env, (x, y) => x * y)
    Div(a, b) =>
      match eval_dual_rec(b, env) {
        Ok(y) =>
          if y.val == 0.0 {
            Err(EvalError::Domain("division by zero"))
          } else {
            bin(a, b, env, (x, z) => x / z)
          }
        Err(er) => Err(er)
      }
    Neg(a) =>
      match eval_dual_rec(a, env) {
        Ok(x) => Ok(-x)
        Err(er) => Err(er)
      }
    Pow(a, k) =>
      match eval_dual_rec(a, env) {
        Ok(x) =>
          if x.val == 0.0 && k < 0 {
            Err(EvalError::Domain("0 raised to a negative power"))
          } else {
            Ok(x.ipow(k))
          }
        Err(er) => Err(er)
      }
    Exp(a) =>
      match eval_dual_rec(a, env) {
        Ok(x) =>
          if x.val > 709.0 {
            Err(EvalError::Overflow("exp overflow"))
          } else {
            Ok(x.exp())
          }
        Err(er) => Err(er)
      }
    Ln(a) =>
      match eval_dual_rec(a, env) {
        Ok(x) =>
          if x.val <= 0.0 {
            Err(EvalError::Domain("ln of non-positive"))
          } else {
            Ok(x.ln())
          }
        Err(er) => Err(er)
      }
    Sin(a) =>
      match eval_dual_rec(a, env) {
        Ok(x) => Ok(x.sin())
        Err(er) => Err(er)
      }
    Cos(a) =>
      match eval_dual_rec(a, env) {
        Ok(x) => Ok(x.cos())
        Err(er) => Err(er)
      }
    Tanh(a) =>
      match eval_dual_rec(a, env) {
        Ok(x) => Ok(x.tanh())
        Err(er) => Err(er)
      }
  }
}

///|
fn bin(
  a : Expr,
  b : Expr,
  env : Array[Dual],
  f : (Dual, Dual) -> Dual,
) -> Result[Dual, EvalError] {
  match eval_dual_rec(a, env) {
    Ok(x) =>
      match eval_dual_rec(b, env) {
        Ok(y) => Ok(f(x, y))
        Err(er) => Err(er)
      }
    Err(er) => Err(er)
  }
}

///|
/// -------- interpreter 3: symbolic differentiation --------
/// Exact gradient in the syntax itself; `simplify` cleans the result.
pub fn grad(e : Expr, index : Int32) -> Expr {
  simplify(grad_raw(e, index))
}

///|
fn grad_raw(e : Expr, index : Int32) -> Expr {
  match e {
    Lit(_) => Expr::Lit(0.0)
    Var(i) => if i == index { Expr::Lit(1.0) } else { Expr::Lit(0.0) }
    Add(a, b) => Expr::Add(grad_raw(a, index), grad_raw(b, index))
    Sub(a, b) => Expr::Sub(grad_raw(a, index), grad_raw(b, index))
    Mul(a, b) =>
      Expr::Add(
        Expr::Mul(grad_raw(a, index), b),
        Expr::Mul(a, grad_raw(b, index)),
      )
    Div(a, b) =>
      Expr::Div(
        Expr::Sub(
          Expr::Mul(grad_raw(a, index), b),
          Expr::Mul(a, grad_raw(b, index)),
        ),
        Expr::Mul(b, b),
      )
    Neg(a) => Expr::Neg(grad_raw(a, index))
    Pow(a, k) =>
      if k == 0 {
        Expr::Lit(0.0)
      } else {
        Expr::Mul(
          Expr::Lit(k.to_double()),
          Expr::Mul(grad_raw(a, index), Expr::Pow(a, k - 1)),
        )
      }
    Exp(a) => Expr::Mul(grad_raw(a, index), Expr::Exp(a))
    Ln(a) => Expr::Div(grad_raw(a, index), a)
    Sin(a) => Expr::Mul(grad_raw(a, index), Expr::Cos(a))
    Cos(a) => Expr::Neg(Expr::Mul(grad_raw(a, index), Expr::Sin(a)))
    Tanh(a) => {
      let t = Expr::Tanh(a)
      Expr::Mul(grad_raw(a, index), Expr::Sub(Expr::Lit(1.0), Expr::Mul(t, t)))
    }
  }
}

///|
/// -------- interpreter 4: simplification (constant folding) --------
pub fn simplify(e : Expr) -> Expr {
  match e {
    Lit(_) => e
    Var(_) => e
    Add(a, b) => {
      let sa = simplify(a)
      let sb = simplify(b)
      match (sa, sb) {
        (Lit(x), Lit(y)) => Expr::Lit(x + y)
        (Lit(0.0), r) => r
        (l, Lit(0.0)) => l
        _ => Expr::Add(sa, sb)
      }
    }
    Sub(a, b) => {
      let sa = simplify(a)
      let sb = simplify(b)
      match (sa, sb) {
        (Lit(x), Lit(y)) => Expr::Lit(x - y)
        (l, Lit(0.0)) => l
        _ => if same_expr(sa, sb) { Expr::Lit(0.0) } else { Expr::Sub(sa, sb) }
      }
    }
    Mul(a, b) => {
      let sa = simplify(a)
      let sb = simplify(b)
      match (sa, sb) {
        (Lit(x), Lit(y)) => Expr::Lit(x * y)
        (Lit(0.0), _) => Expr::Lit(0.0)
        (_, Lit(0.0)) => Expr::Lit(0.0)
        (Lit(1.0), r) => r
        (l, Lit(1.0)) => l
        _ => Expr::Mul(sa, sb)
      }
    }
    Div(a, b) => {
      let sa = simplify(a)
      let sb = simplify(b)
      match (sa, sb) {
        (Lit(x), Lit(y)) =>
          if y != 0.0 {
            Expr::Lit(x / y)
          } else {
            Expr::Div(sa, sb)
          }
        (l, Lit(1.0)) => l
        _ => Expr::Div(sa, sb)
      }
    }
    Neg(a) => {
      let sa = simplify(a)
      match sa {
        Lit(x) => Expr::Lit(-x)
        Neg(x) => x
        _ => Expr::Neg(sa)
      }
    }
    Pow(a, k) => {
      let sa = simplify(a)
      match sa {
        Lit(x) => Expr::Lit(ipow(x, k))
        _ =>
          if k == 0 {
            Expr::Lit(1.0)
          } else if k == 1 {
            sa
          } else {
            Expr::Pow(sa, k)
          }
      }
    }
    Exp(a) => {
      let sa = simplify(a)
      match sa {
        Lit(x) => Expr::Lit(@math.exp(x))
        _ => Expr::Exp(sa)
      }
    }
    Ln(a) => {
      let sa = simplify(a)
      match sa {
        Lit(x) => if x > 0.0 { Expr::Lit(@math.ln(x)) } else { Expr::Ln(sa) }
        _ => Expr::Ln(sa)
      }
    }
    Sin(a) => Expr::Sin(simplify(a))
    Cos(a) => Expr::Cos(simplify(a))
    Tanh(a) => Expr::Tanh(simplify(a))
  }
}

///|
/// Structural equality (helper of `simplify`).
pub fn same_expr(a : Expr, b : Expr) -> Bool {
  match (a, b) {
    (Lit(x), Lit(y)) => x == y
    (Var(i), Var(j)) => i == j
    (Add(a1, b1), Add(a2, b2)) => same_expr(a1, a2) && same_expr(b1, b2)
    (Sub(a1, b1), Sub(a2, b2)) => same_expr(a1, a2) && same_expr(b1, b2)
    (Mul(a1, b1), Mul(a2, b2)) => same_expr(a1, a2) && same_expr(b1, b2)
    (Div(a1, b1), Div(a2, b2)) => same_expr(a1, a2) && same_expr(b1, b2)
    (Neg(a1), Neg(a2)) => same_expr(a1, a2)
    (Pow(a1, k1), Pow(a2, k2)) => k1 == k2 && same_expr(a1, a2)
    (Exp(a1), Exp(a2)) => same_expr(a1, a2)
    (Ln(a1), Ln(a2)) => same_expr(a1, a2)
    (Sin(a1), Sin(a2)) => same_expr(a1, a2)
    (Cos(a1), Cos(a2)) => same_expr(a1, a2)
    (Tanh(a1), Tanh(a2)) => same_expr(a1, a2)
    _ => false
  }
}

///|
/// -------- interpreter 5: pretty printing --------
pub fn pretty(e : Expr) -> String {
  match e {
    Lit(x) => "\{x}"
    Var(i) => "x\{i}"
    Add(a, b) => "(\{pretty(a)} + \{pretty(b)})"
    Sub(a, b) => "(\{pretty(a)} - \{pretty(b)})"
    Mul(a, b) => "(\{pretty(a)} * \{pretty(b)})"
    Div(a, b) => "(\{pretty(a)} / \{pretty(b)})"
    Neg(a) => "(-\{pretty(a)})"
    Pow(a, k) => "(\{pretty(a)}^\{k})"
    Exp(a) => "exp(\{pretty(a)})"
    Ln(a) => "ln(\{pretty(a)})"
    Sin(a) => "sin(\{pretty(a)})"
    Cos(a) => "cos(\{pretty(a)})"
    Tanh(a) => "tanh(\{pretty(a)})"
  }
}

///|
/// -------- interpreter 6: polynomial degree --------
/// -1 encodes "not a polynomial" (transcendentals / divisions).
pub fn degree(e : Expr) -> Int32 {
  fold(
    e,
    lit=_ => 0,
    varr=_ => 1,
    add=(a, b) => dmax(a, b),
    sub=(a, b) => dmax(a, b),
    mul=(a, b) => if a < 0 || b < 0 { -1 } else { a + b },
    div=(_, _) => -1,
    neg=a => a,
    powf=(a, k) => if a < 0 || k < 0 { -1 } else { a * k },
    expf=_ => -1,
    lnf=_ => -1,
    sinf=_ => -1,
    cosf=_ => -1,
    tanhf=_ => -1,
  )
}

///|
fn dmax(a : Int32, b : Int32) -> Int32 {
  if a < 0 || b < 0 {
    -1
  } else if a > b {
    a
  } else {
    b
  }
}
