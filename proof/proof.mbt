///|
/// ===================================================================
/// proof — certificates that break the finite/infinite barrier.
/// ===================================================================
/// Macro view: numerical tests are finite; many claims of the loop live
/// on infinite domains (identities on all of R, convergence of infinite
/// iterations, stationarity of measures, uniqueness of limits).  This
/// package supplies *certificates*: finite computational objects whose
/// existence, under an explicitly named proof principle, establishes the
/// infinite claim.  Every constructor is fallible — a failed attempt
/// returns a witness (counterexample / failing index / reason), so the
/// machinery is a real verifier, not a decoration.
///
///   LocalGlobal   polynomial identity from finitely many probes
///                 (1-D Schwartz–Zippel) — finite => all of R
///   Contradiction non-negativity by refuting the negation over a grid
///                 with a Lipschitz tail argument
///   Probabilistic Hoeffding/Bernstein inversions: explicit (eps, delta)
///                 for Monte-Carlo claims
///   Coinduction   Banach contraction: greatest fixed point from a
///                 finite Lipschitz certificate (infinite horizon)
///   Transfinite   Kleene iteration: the omega-limit reached at a
///                 computable finite stage
///   Compactness   finite-basis stationarity + tail bound => stationarity
///                 on all of R (moment/Hermite basis)
///   Universal     max-entropy universal property via the entropy gap
///   Bijective     exhaustive mutual-inverse check + Burnside orbit count
///                 (see `combi.mbt`)
pub(all) enum ProofMethod {
  LocalGlobal
  Contradiction
  Probabilistic
  Coinduction
  Transfinite
  Compactness
  Universal
  Bijective
}

///|
pub fn ProofMethod::name(self : ProofMethod) -> String {
  match self {
    LocalGlobal => "local-global (Schwartz-Zippel)"
    Contradiction => "proof by contradiction"
    Probabilistic => "probabilistic method"
    Coinduction => "coinduction (contraction)"
    Transfinite => "transfinite/Kleene iteration"
    Compactness => "compactness (finite basis + tail)"
    Universal => "universal property (max-entropy)"
    Bijective => "bijective proof (Burnside)"
  }
}

///|
/// A verified certificate.
pub struct Cert {
  via : ProofMethod
  statement : String
  bound : Double
}

///|
/// A refutation witness: where and why the claim fails.
pub struct Witness {
  at : Array[Double]
  message : String
}

///|
/// -------- [LocalGlobal] polynomial identity: finite probes => all of R --------
/// If deg(p - q) <= d and p = q on more than d distinct points, then
/// p = q identically.  Refutations carry the witness point.
pub fn poly_identity_cert(
  lhs~ : @syntax.Expr,
  rhs~ : @syntax.Expr,
  degree_bound~ : Int32,
  grid~ : Array[Double],
  tol~ : Double,
) -> Result[Cert, Witness] {
  let dl = @syntax.degree(lhs)
  let dr = @syntax.degree(rhs)
  if dl < 0 || dr < 0 {
    Err(Witness::{ at: [], message: "not a polynomial expression", })
  } else if dl > degree_bound || dr > degree_bound {
    Err(Witness::{ at: [], message: "degree exceeds the supplied bound", })
  } else if grid.length() <= degree_bound {
    Err(Witness::{ at: [], message: "grid too small for the degree bound", })
  } else {
    let mut i = 0
    let mut ok = true
    let mut witness = Witness::{ at: [], message: "", }
    while ok && i < grid.length() {
      let env = [grid[i]]
      match (@syntax.eval(lhs, env), @syntax.eval(rhs, env)) {
        (Ok(a), Ok(b)) =>
          if Double::abs(a - b) > tol {
            ok = false
            witness = Witness::{
              at: [grid[i]],
              message: "lhs and rhs differ here",
            }
          }
        _ => {
          ok = false
          witness = Witness::{ at: [grid[i]], message: "evaluation failed", }
        }
      }
      i += 1
    }
    if ok {
      Ok(Cert::{
        via: ProofMethod::LocalGlobal,
        statement: "identity holds on all of R (deg <= \{degree_bound}, \{grid.length()} probes)",
        bound: 0.0,
      })
    } else {
      Err(witness)
    }
  }
}

///|
/// -------- [Contradiction] non-negativity on R --------
/// Assume f < 0 somewhere and refute it: a grid of [lo, hi] plus a
/// Lipschitz margin certifies f >= 0 on the interval; `outside` certifies
/// the tails.  Inconclusive margins are reported, never hidden.
pub fn nonnegativity_cert(
  f~ : @syntax.Expr,
  lo~ : Double,
  hi~ : Double,
  grid~ : Int32,
  lipschitz~ : Double,
  outside~ : Double,
  tol~ : Double,
) -> Result[Cert, Witness] {
  if grid < 2 || hi <= lo || lipschitz < 0.0 {
    Err(Witness::{ at: [], message: "invalid grid/interval/Lipschitz input", })
  } else {
    let spacing = (hi - lo) / (grid - 1).to_double()
    let margin = lipschitz * spacing / 2.0
    let mut i = 0
    let mut min_val = 1.0 / 0.0
    let mut min_at = lo
    let mut witness = Witness::{ at: [], message: "", }
    let mut refuted = false
    while i < grid {
      let x = lo + spacing * i.to_double()
      match @syntax.eval(f, [x]) {
        Ok(val) => {
          if val < min_val {
            min_val = val
            min_at = x
          }
          if val < -tol {
            refuted = true
            witness = Witness::{
              at: [x],
              message: "negation holds here: f(x) = \{val}",
            }
          }
        }
        Err(er) => {
          refuted = true
          witness = Witness::{
            at: [x],
            message: "evaluation failed: " + @syntax.EvalError::to_text(er),
          }
        }
      }
      i += 1
    }
    if refuted {
      Err(witness)
    } else if min_val - margin < -tol {
      // grid says ok but the Lipschitz margin cannot close the gap
      Err(Witness::{
        at: [min_at],
        message: "inconclusive: Lipschitz margin \{margin} too large near minimum \{min_val}",
      })
    } else if outside > -tol {
      Ok(Cert::{
        via: ProofMethod::Contradiction,
        statement: "f >= 0 on R (interval [\{lo}, \{hi}] grid-certified, tails >= \{outside})",
        bound: Double::min(min_val, outside),
      })
    } else {
      Err(Witness::{
        at: [],
        message: "tail bound outside = \{outside} is negative",
      })
    }
  }
}

///|
/// -------- [Probabilistic] concentration inversions --------
/// From (n, delta) to an explicit epsilon: P(|mean - E| > eps) <= delta.
pub fn hoeffding_cert(
  n~ : Int32,
  range~ : Double,
  delta~ : Double,
) -> Result[Cert, String] {
  if n < 1 {
    Err("n must be positive")
  } else if range < 0.0 {
    Err("range must be non-negative")
  } else if delta <= 0.0 || delta >= 1.0 {
    Err("delta must lie in (0, 1)")
  } else {
    let eps = range *
      Double::sqrt(@math.ln(2.0 / delta) / (2.0 * n.to_double()))
    Ok(Cert::{
      via: ProofMethod::Probabilistic,
      statement: "P(|mean - E| > \{eps}) <= \{delta} (Hoeffding, n = \{n})",
      bound: eps,
    })
  }
}

///|
/// Bernstein inversion for sub-exponential tails:
/// eps = sqrt(2 var ln(2/delta)/n) + 2 M ln(2/delta)/(3n).
pub fn bernstein_cert(
  n~ : Int32,
  var_bound~ : Double,
  bound~ : Double,
  delta~ : Double,
) -> Result[Cert, String] {
  if n < 1 {
    Err("n must be positive")
  } else if var_bound < 0.0 || bound < 0.0 {
    Err("variance/bound must be non-negative")
  } else if delta <= 0.0 || delta >= 1.0 {
    Err("delta must lie in (0, 1)")
  } else {
    let l = @math.ln(2.0 / delta)
    let nn = n.to_double()
    let eps = Double::sqrt(2.0 * var_bound * l / nn) +
      2.0 * bound * l / (3.0 * nn)
    Ok(Cert::{
      via: ProofMethod::Probabilistic,
      statement: "P(|mean - E| > \{eps}) <= \{delta} (Bernstein, n = \{n})",
      bound: eps,
    })
  }
}

///|
/// -------- [Coinduction] contraction: finite check => infinite horizon --------
/// A strict contraction on a complete metric space has a unique fixed
/// point (greatest fixed point of the coinduction principle), and stage-n
/// iterates converge geometrically.  The certificate computes the
/// remaining error after `steps` stages; L >= 1 is refused.
pub fn contraction_cert(
  lipschitz~ : Double,
  steps~ : Int32,
  start_error~ : Double,
) -> Result[Cert, String] {
  if lipschitz < 0.0 {
    Err("Lipschitz constant must be non-negative")
  } else if steps < 0 {
    Err("steps must be non-negative")
  } else if start_error < 0.0 {
    Err("start_error must be non-negative")
  } else if lipschitz >= 1.0 {
    Err("not a contraction: L = \{lipschitz} >= 1")
  } else {
    let bound = ipow_small(lipschitz, steps) / (1.0 - lipschitz) * start_error
    Ok(Cert::{
      via: ProofMethod::Coinduction,
      statement: "unique fixed point; stage-\{steps} iterate within \{bound} (L = \{lipschitz})",
      bound,
    })
  }
}

///|
/// -------- [Transfinite] Kleene iteration: omega-limit at a finite stage --------
/// The omega-stage of a Kleene chain on a complete lattice is the limit of
/// the finite stages; for contractions a computable finite n already
/// captures it within eps.
pub fn kleene_stages(
  lipschitz~ : Double,
  eps~ : Double,
) -> Result[Cert, String] {
  if lipschitz <= 0.0 || lipschitz >= 1.0 {
    Err("need 0 < L < 1 for a contractive Kleene chain")
  } else if eps <= 0.0 {
    Err("eps must be positive")
  } else {
    // smallest n with L^n / (1 - L) <= eps  (start_error normalized to 1)
    let target = eps * (1.0 - lipschitz)
    let mut n = 0
    let mut p = 1.0
    let mut exploded = false
    while p > target && !exploded {
      p *= lipschitz
      n += 1
      if n > 1000000 {
        exploded = true
      }
    }
    if exploded {
      Err("iteration count exploded")
    } else {
      Ok(Cert::{
        via: ProofMethod::Transfinite,
        statement: "omega-iteration stabilized at finite stage n = \{n} within eps = \{eps}",
        bound: n.to_double(),
      })
    }
  }
}

///|
/// -------- [Compactness] finite basis + tail => stationarity on R --------
/// For a sub-Gaussian measure and generator L, E[L h_k] = 0 on a Hermite
/// basis up to degree K, together with a tail bound beyond K, implies
/// stationarity against every L^2 test function — an infinite-dimensional
/// claim from a finite table.
pub fn stationarity_cert(
  residuals~ : Array[Double],
  tail_bound~ : Double,
  tol~ : Double,
) -> Result[Cert, Witness] {
  if residuals.length() == 0 {
    Err(Witness::{ at: [], message: "empty basis", })
  } else if tail_bound < 0.0 {
    Err(Witness::{ at: [], message: "tail bound must be non-negative", })
  } else {
    let mut i = 0
    let mut mx = 0.0
    let mut witness = Witness::{ at: [], message: "", }
    let mut ok = true
    while ok && i < residuals.length() {
      let r = Double::abs(residuals[i])
      if r > mx {
        mx = r
      }
      if r + tail_bound > tol {
        ok = false
        witness = Witness::{
          at: [i.to_double()],
          message: "basis element \{i} has residual \{r}",
        }
      }
      i += 1
    }
    if ok {
      Ok(Cert::{
        via: ProofMethod::Compactness,
        statement: "stationary on R: max residual \{mx} + tail \{tail_bound} <= \{tol} over \{residuals.length()} basis elements",
        bound: mx + tail_bound,
      })
    } else {
      Err(witness)
    }
  }
}

///|
/// -------- [Universal] max-entropy universal property --------
/// Among all laws of given variance, the Gaussian maximizes entropy; the
/// gap 1/2 ln(2 pi e v) - H(p) is the certificate.  Claimed variance must
/// match the atoms' actual second moment (otherwise the witness names the
/// inconsistency).
pub fn maxentropy_cert(
  atoms~ : Array[Double],
  weights~ : Array[Double],
  variance~ : Double,
  tol~ : Double,
) -> Result[Cert, Witness] {
  if atoms.length() == 0 || atoms.length() != weights.length() {
    Err(Witness::{ at: [], message: "atoms/weights mismatch", })
  } else if variance <= 0.0 {
    Err(Witness::{ at: [], message: "variance must be positive", })
  } else {
    let mut ws = 0.0
    let mut m = 0.0
    let mut i = 0
    let mut bad = Witness::{ at: [], message: "", }
    let mut ok = true
    while ok && i < atoms.length() {
      if weights[i] < 0.0 {
        ok = false
        bad = Witness::{ at: [i.to_double()], message: "negative weight", }
      } else {
        ws += weights[i]
        m += weights[i] * atoms[i]
      }
      i += 1
    }
    if !ok {
      Err(bad)
    } else if ws <= 0.0 {
      Err(Witness::{ at: [], message: "weights do not sum positively", })
    } else {
      // normalize
      let mut v = 0.0
      let mut h = 0.0
      let mut j = 0
      while j < atoms.length() {
        let w = weights[j] / ws
        let d = atoms[j] - m / ws
        v += w * d * d
        if w > 0.0 {
          h -= w * @math.ln(w)
        }
        j += 1
      }
      if v <= 0.0 {
        Err(Witness::{ at: [], message: "degenerate: zero variance atoms", })
      } else if Double::abs(v - variance) > tol {
        Err(Witness::{
          at: [v],
          message: "claimed variance \{variance} != actual \{v}",
        })
      } else {
        let gap = 0.5 *
          @math.ln(6.283185307179586477 * 2.718281828459045235 * v) -
          h
        if gap < -tol {
          Err(Witness::{
            at: [],
            message: "entropy H = \{h} exceeds the Gaussian maximum — violation",
          })
        } else {
          Ok(Cert::{
            via: ProofMethod::Universal,
            statement: "Gaussian is the entropy maximizer at variance \{v}: gap = \{gap} >= 0",
            bound: gap,
          })
        }
      }
    }
  }
}

///|
fn ipow_small(x : Double, k : Int32) -> Double {
  let mut acc = 1.0
  let mut i = 0
  while i < k {
    acc *= x
    i += 1
  }
  acc
}

///|
pub fn Cert::to_text(self : Cert) -> String {
  "[\{ProofMethod::name(self.via)}] \{self.statement} (bound = \{self.bound})"
}
