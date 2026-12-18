///|
/// ===================================================================
/// syntax — the expression eDSL core of statflow.
/// ===================================================================
/// Macro view: this package is the *language layer* of the loop.  Every
/// structure downstream (score, Langevin, Fokker-Planck, proofs) speaks
/// about densities/energies through this AST, so a single object can be
/// read many ways: numerically, symbolically, formally (as a certificate
/// input), or in log space.
///
/// Design (the five requested mechanisms):
///   1. enum AST           `Expr` — the abstract syntax of expressions
///   2. operator overloading `impl Add/Sub/Mul/Div/Neg for Expr` and for
///      the semantic newtypes (`LogProb` adds in log space: `+` is Bayes)
///   3. label~ parameters  smart constructors `c(value=…)`, `v(index=…)`,
///      `pow(base=…, exponent=…)` …
///   4. newtype            `Dual` (forward-AD jet), `LogProb` (log-space
///      probability monoid), `Linear` (ordinary arithmetic carrier)
///   5. trait interpreters the universal `fold` (catamorphism: every
///      interpreter factors through it — the universal-property proof of
///      the DSL) plus the concrete interpreters `eval`, `eval_dual`,
///      `grad`, `simplify`, `pretty`, `degree`.
///
/// Failure is real: `eval`/`eval_dual` return `Result` with structured
/// errors (unbound variable, domain violation, overflow) — bad input is
/// reported, never silently green.

///|
/// Expression AST.
pub(all) enum Expr {
  Lit(Double)
  Var(Int32)
  Add(Expr, Expr)
  Sub(Expr, Expr)
  Mul(Expr, Expr)
  Div(Expr, Expr)
  Neg(Expr)
  /// Integer power (keeps polynomial degree exact).
  Pow(Expr, Int32)
  Exp(Expr)
  Ln(Expr)
  Sin(Expr)
  Cos(Expr)
  Tanh(Expr)
}

///|
/// -------- labeled smart constructors (the eDSL surface syntax) --------

///|
/// constant
pub fn c(value~ : Double) -> Expr {
  Expr::Lit(value)
}

///|
/// variable x_index
pub fn v(index~ : Int32) -> Expr {
  Expr::Var(index)
}

///|
pub fn pow(base~ : Expr, exponent~ : Int32) -> Expr {
  Expr::Pow(base, exponent)
}

///|
pub fn exp(arg~ : Expr) -> Expr {
  Expr::Exp(arg)
}

///|
pub fn ln(arg~ : Expr) -> Expr {
  Expr::Ln(arg)
}

///|
pub fn sin(arg~ : Expr) -> Expr {
  Expr::Sin(arg)
}

///|
pub fn cos(arg~ : Expr) -> Expr {
  Expr::Cos(arg)
}

///|
pub fn tanh(arg~ : Expr) -> Expr {
  Expr::Tanh(arg)
}

///|
/// -------- operator overloading: expressions compose with + - * / --------
pub impl Add for Expr with fn add(a, b) {
  Expr::Add(a, b)
}

///|
pub impl Sub for Expr with fn sub(a, b) {
  Expr::Sub(a, b)
}

///|
pub impl Mul for Expr with fn mul(a, b) {
  Expr::Mul(a, b)
}

///|
pub impl Div for Expr with fn div(a, b) {
  Expr::Div(a, b)
}

///|
pub impl Neg for Expr with fn neg(a) {
  Expr::Neg(a)
}

///|
/// -------- newtypes: carriers with *different arithmetic* --------
/// `LogProb` is log-space probability: `+` is multiplication of
/// probabilities (Bayes rule is written `posterior = prior + likelihood`),
/// `Linear` is the ordinary real carrier.  Same operator glyphs, distinct
/// algebras — the newtype trick.
pub struct LogProb {
  val : Double
}

///|
pub fn LogProb::LogProb(val : Double) -> LogProb {
  LogProb::{ val, }
}

///|
/// log-space "multiplication" of probabilities
pub impl Add for LogProb with fn add(a, b) {
  LogProb::{ val: a.val + b.val, }
}

///|
/// mixture / marginalization bound in log space (log-sum-exp of two)
pub fn LogProb::or(self : LogProb, other : LogProb) -> LogProb {
  let m = if self.val > other.val { self.val } else { other.val }
  if m == -1.0 / 0.0 {
    LogProb::{ val: -1.0 / 0.0, }
  } else {
    LogProb::{
      val: m + @math.ln(@math.exp(self.val - m) + @math.exp(other.val - m)),
    }
  }
}

///|
pub struct Linear {
  val : Double
}

///|
pub fn Linear::Linear(val : Double) -> Linear {
  Linear::{ val, }
}

///|
pub impl Add for Linear with fn add(a, b) {
  Linear::{ val: a.val + b.val, }
}

///|
pub impl Mul for Linear with fn mul(a, b) {
  Linear::{ val: a.val * b.val, }
}

///|
/// -------- errors: evaluation can and will fail on bad input --------
pub(all) enum EvalError {
  Unbound(Int32)
  Domain(String)
  Overflow(String)
}

///|
pub fn EvalError::to_text(self : EvalError) -> String {
  match self {
    Unbound(i) => "unbound variable x\{i}"
    Domain(m) => "domain error: " + m
    Overflow(m) => "overflow: " + m
  }
}
