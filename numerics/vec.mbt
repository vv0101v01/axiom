///|
/// numerics/vec — dense Double vectors on `Array[Double]`.
/// Local axiom NV-1: vectors are finite-dimensional real coordinate arrays;
/// all inner products are the Euclidean pairing (the only metric used).
/// Optimization: in-place kernels (`add_scaled_inplace`, `scale_inplace`)
/// keep hot loops allocation-free.

/// Zero vector of length `n`.

/// Constant vector of length `n`.

///|
/// Euclidean inner product.  Loop is kept branch-free && allocation-free.
pub fn dot(a : Array[Double], b : Array[Double]) -> Double {
  let n = a.length()
  let mut s = 0.0
  let mut i = 0
  // 4x unrolled accumulation: fewer loop overheads on large vectors.
  while i + 4 <= n {
    s += a[i] * b[i] +
      a[i + 1] * b[i + 1] +
      a[i + 2] * b[i + 2] +
      a[i + 3] * b[i + 3]
    i += 4
  }
  while i < n {
    s += a[i] * b[i]
    i += 1
  }
  s
}

///|
/// Squared Euclidean norm.
pub fn norm2sq(a : Array[Double]) -> Double {
  dot(a, a)
}

///|
/// Euclidean norm.
pub fn norm2(a : Array[Double]) -> Double {
  Double::sqrt(norm2sq(a))
}

///|
/// Componentwise `a + b`.
pub fn add(a : Array[Double], b : Array[Double]) -> Array[Double] {
  let n = a.length()
  let out = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    out[i] = a[i] + b[i]
    i += 1
  }
  out
}

/// Componentwise `a - b`.

///|
/// Scalar multiple `c * a`.
pub fn scale(c : Double, a : Array[Double]) -> Array[Double] {
  let n = a.length()
  let out = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    out[i] = c * a[i]
    i += 1
  }
  out
}

///|
/// In-place `dst := dst + c * src` (hot-loop kernel; no allocation).
pub fn add_scaled_inplace(
  dst : Array[Double],
  c : Double,
  src : Array[Double],
) -> Unit {
  let n = dst.length()
  let mut i = 0
  while i < n {
    dst[i] += c * src[i]
    i += 1
  }
}

///|
/// In-place `dst := c * dst`.
pub fn scale_inplace(dst : Array[Double], c : Double) -> Unit {
  let n = dst.length()
  let mut i = 0
  while i < n {
    dst[i] *= c
    i += 1
  }
}

///|
/// Sum of entries.
pub fn sum(a : Array[Double]) -> Double {
  let mut s = 0.0
  let mut i = 0
  while i < a.length() {
    s += a[i]
    i += 1
  }
  s
}

///|
/// Arithmetic mean.
pub fn mean(a : Array[Double]) -> Double {
  if a.length() == 0 {
    0.0
  } else {
    sum(a) / a.length().to_double()
  }
}

///|
/// Constant vector copy.
pub fn copy(a : Array[Double]) -> Array[Double] {
  let n = a.length()
  let out = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    out[i] = a[i]
    i += 1
  }
  out
}
