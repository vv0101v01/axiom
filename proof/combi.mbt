///|
/// -------- [Bijective] exhaustive inverse check + Burnside orbits --------
/// Bijective proofs count finite sets by exhibiting a mutual inverse pair;
/// here the check is exhaustive (so it can genuinely fail), and Burnside's
/// lemma counts orbits under label-switching symmetry — the tool that
/// turns the k! combinatorial explosion of labelled models into a
/// tractable quotient.
pub fn check_bijection(
  fwd~ : (Int32) -> Int32,
  bwd~ : (Int32) -> Int32,
  size~ : Int32,
) -> Result[Cert, Witness] {
  if size <= 0 {
    Err(Witness::{ at: [], message: "size must be positive", })
  } else {
    let mut i = 0
    let mut ok = true
    let mut w = Witness::{ at: [], message: "", }
    while ok && i < size {
      if bwd(fwd(i)) != i {
        ok = false
        w = Witness::{
          at: [i.to_double()],
          message: "bwd(fwd(\{i})) = \{bwd(fwd(i))} != \{i}",
        }
      } else if fwd(bwd(i)) != i {
        ok = false
        w = Witness::{
          at: [i.to_double()],
          message: "fwd(bwd(\{i})) = \{fwd(bwd(i))} != \{i}",
        }
      }
      i += 1
    }
    if ok {
      Ok(Cert::{
        via: ProofMethod::Bijective,
        statement: "fwd and bwd are mutually inverse on [\{0}, \{size})",
        bound: size.to_double(),
      })
    } else {
      Err(w)
    }
  }
}

///|
/// k! with an explicit refusal past the Int32 horizon: the explosion is
/// *felt*, not computed away.
pub fn perm_count(k~ : Int32) -> Result[Int32, String] {
  if k < 0 {
    Err("k must be non-negative")
  } else if k > 12 {
    Err(
      "combinatorial explosion: \{k}! exceeds Int32; quotient the symmetry instead",
    )
  } else {
    let mut acc = 1
    let mut i = 2
    while i <= k {
      acc = acc * i
      i += 1
    }
    Ok(acc)
  }
}

///|
/// Burnside: |X/G| = (1/|G|) * sum_g |Fix(g)|.  The caller supplies the
/// fixed-point counts of each group element; divisibility must hold or
/// the input is inconsistent (real failure).
pub fn orbit_count_burnside(
  fixed_point_counts~ : Array[Int32],
  group_order~ : Int32,
) -> Result[Int32, String] {
  if group_order <= 0 {
    Err("group order must be positive")
  } else if fixed_point_counts.length() != group_order {
    Err("need one fixed-point count per group element")
  } else {
    let mut s = 0
    let mut i = 0
    while i < fixed_point_counts.length() {
      s = s + fixed_point_counts[i]
      i += 1
    }
    if s % group_order != 0 {
      Err("inconsistent counts: \{s} not divisible by |G| = \{group_order}")
    } else {
      Ok(s / group_order)
    }
  }
}

///|
/// Heap's algorithm: enumerate all n! permutations, invoking `cb` with
/// each.  Stops early when `cb` returns false.  This is where the k!
/// explosion is actually traversed.
fn heap_perms(n : Int32, cb~ : (Array[Int32]) -> Bool) -> Bool {
  let arr = Array::make(n, 0)
  let c = Array::make(n, 0)
  let mut i = 0
  while i < n {
    arr[i] = i
    i += 1
  }
  let mut proceed = cb(arr)
  let mut k = 0
  while proceed && k < n {
    if c[k] < k {
      if k % 2 == 0 {
        let t = arr[0]
        arr[0] = arr[k]
        arr[k] = t
      } else {
        let t = arr[c[k]]
        arr[c[k]] = arr[k]
        arr[k] = t
      }
      proceed = cb(arr)
      c[k] = c[k] + 1
      k = 0
    } else {
      c[k] = 0
      k = k + 1
    }
  }
  proceed
}

///|
/// Label-switching application: k labelled components admit k! relabellings
/// (the gauge group S_k).  Fixing the gauge by sorting collapses every
/// orbit to the single sorted representative; the certificate *verifies
/// this exhaustively* across all k! permutations (k <= 8) and reports the
/// explosion factor it survived.
pub fn label_switching_cert(k~ : Int32) -> Result[Cert, Witness] {
  if k < 0 {
    Err(Witness::{ at: [], message: "k must be non-negative", })
  } else if k > 8 {
    Err(Witness::{
      at: [k.to_double()],
      message: "exhaustive check capped at k = 8 — use perm_count/quotient beyond",
    })
  } else {
    let mut count = 0
    let mut bad = -1
    let mut bad_msg = ""
    let proceed = heap_perms(k, cb=perm => {
      count = count + 1
      // the gauge map: sort.  Its image must be (0, 1, ..., k-1) for
      // every input permutation.
      let sorted = perm.copy()
      // insertion sort
      let mut a = 0
      while a < sorted.length() {
        let mut b = a
        while b > 0 && sorted[b - 1] > sorted[b] {
          let t = sorted[b - 1]
          sorted[b - 1] = sorted[b]
          sorted[b] = t
          b = b - 1
        }
        a = a + 1
      }
      let mut ok = true
      let mut j = 0
      while j < sorted.length() {
        if sorted[j] != j {
          ok = false
        }
        j = j + 1
      }
      if !ok {
        bad = count
        bad_msg = "sorted image is not the identity rep"
      }
      ok
    })
    if bad >= 0 {
      Err(Witness::{ at: [bad.to_double()], message: bad_msg, })
    } else if !proceed {
      Err(Witness::{ at: [], message: "enumeration stopped early", })
    } else {
      match perm_count(k~) {
        Err(msg) => Err(Witness::{ at: [], message: msg, })
        Ok(n_fact) =>
          if count != n_fact {
            Err(Witness::{
              at: [count.to_double()],
              message: "enumerated \{count} != \{n_fact}!",
            })
          } else {
            Ok(Cert::{
              via: ProofMethod::Bijective,
              statement: "all \{n_fact} = \{k}! labellings map to the sorted rep: 1 gauge orbit (explosion quotiented)",
              bound: n_fact.to_double(),
            })
          }
      }
    }
  }
}
