///|
/// numerics/mat — dense row-major matrices.
/// Local axiom NM-1: `Mat` is a linear map R^ncol -> R^nrow in the standard
/// basis; factorizations (LU, Cholesky) assume square nonsingular / SPD input
/// && report failure through Option instead of aborting.
/// Optimization: row-offset addressing in matmul/matvec (single multiply per
/// element access), rank-1 in-place updates for Fisher/Newton accumulation.
pub struct Mat {
  nrow : Int32
  ncol : Int32
  data : Array[Double]
}

///|
/// Allocate a zero matrix.
pub fn Mat::new(nrow : Int32, ncol : Int32) -> Mat {
  Mat::{ nrow, ncol, data: Array::make(nrow * ncol, 0.0), }
}

///|
/// Build a matrix from a row-major data array.
pub fn Mat::make(nrow : Int32, ncol : Int32, data : Array[Double]) -> Mat {
  if data.length() != nrow * ncol {
    abort("Mat::make: data length mismatch")
  }
  Mat::{ nrow, ncol, data, }
}

///|
/// Identity matrix.
pub fn Mat::eye(n : Int32) -> Mat {
  let m = Mat::new(n, n)
  let mut i = 0
  while i < n {
    m.data[i * n + i] = 1.0
    i += 1
  }
  m
}

///|
/// Diagonal matrix from a vector.
pub fn Mat::diag(d : Array[Double]) -> Mat {
  let n = d.length()
  let m = Mat::new(n, n)
  let mut i = 0
  while i < n {
    m.data[i * n + i] = d[i]
    i += 1
  }
  m
}

///|
/// Entry read.
pub fn Mat::get(self : Mat, i : Int32, j : Int32) -> Double {
  self.data[i * self.ncol + j]
}

///|
/// Entry write.
pub fn Mat::set(self : Mat, i : Int32, j : Int32, v : Double) -> Unit {
  self.data[i * self.ncol + j] = v
}

///|
/// Deep copy.
pub fn Mat::copy(self : Mat) -> Mat {
  Mat::{ nrow: self.nrow, ncol: self.ncol, data: copy(self.data), }
}

///|
/// Matrix-vector product `A x`.
pub fn Mat::matvec(self : Mat, x : Array[Double]) -> Array[Double] {
  if self.ncol != x.length() {
    abort("Mat::matvec: shape mismatch")
  }
  let out = Array::make(self.nrow, 0.0)
  let mut i = 0
  while i < self.nrow {
    let base = i * self.ncol
    let mut s = 0.0
    let mut j = 0
    while j < self.ncol {
      s += self.data[base + j] * x[j]
      j += 1
    }
    out[i] = s
    i += 1
  }
  out
}

///|
/// Matrix product `A B`.
pub fn Mat::matmul(self : Mat, other : Mat) -> Mat {
  if self.ncol != other.nrow {
    abort("Mat::matmul: shape mismatch")
  }
  let out = Mat::new(self.nrow, other.ncol)
  let mut i = 0
  while i < self.nrow {
    let a_base = i * self.ncol
    let c_base = i * other.ncol
    let mut k = 0
    while k < self.ncol {
      let aik = self.data[a_base + k]
      if aik != 0.0 {
        let b_base = k * other.ncol
        let mut j = 0
        while j < other.ncol {
          out.data[c_base + j] += aik * other.data[b_base + j]
          j += 1
        }
      }
      k += 1
    }
    i += 1
  }
  out
}

///|
/// Transpose.
pub fn Mat::transpose(self : Mat) -> Mat {
  let out = Mat::new(self.ncol, self.nrow)
  let mut i = 0
  while i < self.nrow {
    let mut j = 0
    while j < self.ncol {
      out.data[j * self.nrow + i] = self.data[i * self.ncol + j]
      j += 1
    }
    i += 1
  }
  out
}

///|
/// Quadratic form `x^T A x`.
pub fn Mat::quadratic(self : Mat, x : Array[Double]) -> Double {
  dot(x, self.matvec(x))
}

///|
/// In-place rank-1 update `A := A + c * x y^T` (Fisher/Newton accumulation).
pub fn Mat::outer_update(
  self : Mat,
  c : Double,
  x : Array[Double],
  y : Array[Double],
) -> Unit {
  let mut i = 0
  while i < self.nrow {
    let base = i * self.ncol
    let ci = c * x[i]
    if ci != 0.0 {
      let mut j = 0
      while j < self.ncol {
        self.data[base + j] += ci * y[j]
        j += 1
      }
    }
    i += 1
  }
}

/// Frobenius norm (for tests / residuals).

///|
/// LU factorization with partial pivoting.
/// Returns (L, U, perm) packed as: LU in one matrix (unit diagonal of L
/// implicit), plus the row permutation as Int32 array.  None if singular.

///|
/// Gaussian-elimination solve `A x = b`; None if numerically singular.
/// Optimization: single pass over the working buffer, pivoting in place.
pub fn Mat::solve(self : Mat, b : Array[Double]) -> Array[Double]? {
  if self.nrow != self.ncol || self.nrow != b.length() {
    abort("Mat::solve: shape mismatch")
  }
  let n = self.nrow
  // augmented working copy [A | b]
  let w = Array::make(n * (n + 1), 0.0)
  let mut i = 0
  while i < n {
    let mut j = 0
    while j < n {
      w[i * (n + 1) + j] = self.data[i * n + j]
      j += 1
    }
    w[i * (n + 1) + n] = b[i]
    i += 1
  }
  let mut ok = true
  let mut col = 0
  while ok && col < n {
    // partial pivoting
    let mut piv = col
    let mut best = Double::abs(w[col * (n + 1) + col])
    let mut r = col + 1
    while r < n {
      let v = Double::abs(w[r * (n + 1) + col])
      if v > best {
        best = v
        piv = r
      }
      r += 1
    }
    if best < 1.0e-12 {
      ok = false
    } else {
      if piv != col {
        let mut j = col
        while j <= n {
          let tmp = w[col * (n + 1) + j]
          w[col * (n + 1) + j] = w[piv * (n + 1) + j]
          w[piv * (n + 1) + j] = tmp
          j += 1
        }
      }
      let diag = w[col * (n + 1) + col]
      let mut r2 = col + 1
      while r2 < n {
        let f = w[r2 * (n + 1) + col] / diag
        if f != 0.0 {
          let mut j = col
          while j <= n {
            w[r2 * (n + 1) + j] -= f * w[col * (n + 1) + j]
            j += 1
          }
        }
        r2 += 1
      }
      col += 1
    }
  }
  if !ok {
    None
  } else {
    // back substitution
    let x = Array::make(n, 0.0)
    let mut k = n - 1
    while k >= 0 {
      let mut s = w[k * (n + 1) + n]
      let mut j = k + 1
      while j < n {
        s -= w[k * (n + 1) + j] * x[j]
        j += 1
      }
      x[k] = s / w[k * (n + 1) + k]
      k -= 1
    }
    Some(x)
  }
}

///|
/// Cholesky factorization `A = L L^T` for symmetric positive definite A.
/// Returns the lower-triangular L.  None if not SPD.
pub fn Mat::cholesky(self : Mat) -> Mat? {
  if self.nrow != self.ncol {
    None
  } else {
    let n = self.nrow
    let l = Mat::new(n, n)
    let mut i = 0
    let mut ok = true
    while ok && i < n {
      let mut j = 0
      while ok && j <= i {
        let mut s = self.data[i * n + j]
        let mut k = 0
        while k < j {
          s -= l.data[i * n + k] * l.data[j * n + k]
          k += 1
        }
        if i == j {
          if s <= 0.0 {
            ok = false
          } else {
            l.data[i * n + j] = Double::sqrt(s)
          }
        } else {
          l.data[i * n + j] = s / l.data[j * n + j]
        }
        j += 1
      }
      i += 1
    }
    if ok {
      Some(l)
    } else {
      None
    }
  }
}

///|
/// Solve `A x = b` given a Cholesky factor `L` of A (A = L L^T).
pub fn Mat::cholesky_solve(l : Mat, b : Array[Double]) -> Array[Double]? {
  let n = l.nrow
  if b.length() != n {
    abort("Mat::cholesky_solve: shape mismatch")
  }
  // forward: L y = b
  let y = Array::make(n, 0.0)
  let mut i = 0
  let mut ok = true
  while ok && i < n {
    let mut s = b[i]
    let mut k = 0
    while k < i {
      s -= l.data[i * n + k] * y[k]
      k += 1
    }
    let dii = l.data[i * n + i]
    if dii == 0.0 {
      ok = false
    } else {
      y[i] = s / dii
    }
    i += 1
  }
  if !ok {
    None
  } else {
    // backward: L^T x = y
    let x = Array::make(n, 0.0)
    let mut p = n - 1
    let mut ok2 = true
    while ok2 && p >= 0 {
      let mut s = y[p]
      let mut k = p + 1
      while k < n {
        s -= l.data[k * n + p] * x[k]
        k += 1
      }
      let dpp = l.data[p * n + p]
      if dpp == 0.0 {
        ok2 = false
      } else {
        x[p] = s / dpp
      }
      p -= 1
    }
    if ok2 {
      Some(x)
    } else {
      None
    }
  }
}

///|
/// Matrix inverse via LU solves on the columns of I.  None if singular.
pub fn Mat::inverse(self : Mat) -> Mat? {
  if self.nrow != self.ncol {
    None
  } else {
    let n = self.nrow
    let inv = Mat::new(n, n)
    let mut ok = true
    let mut j = 0
    while ok && j < n {
      let e = Array::make(n, 0.0)
      e[j] = 1.0
      match self.solve(e) {
        Some(col) => {
          let mut i = 0
          while i < n {
            inv.data[i * n + j] = col[i]
            i += 1
          }
        }
        None => ok = false
      }
      j += 1
    }
    if ok {
      Some(inv)
    } else {
      None
    }
  }
}
