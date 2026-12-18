///|
/// numerics/rng — deterministic pseudo-random numbers.
/// Local axiom NR-1 (algorithmic, not mathematical): all randomness in the
/// library flows from this Park-Miller minimal standard LCG
/// (modulus 2^31-1, multiplier 48271).  Every product fits exactly in f64
/// (< 2^53), so the stream is bit-exact deterministic across platforms —
/// the base of every reproducible Monte-Carlo theorem below.
/// Optimization: state kept in a 1-element array (mutable cell with no
/// `mut` field), so Rng values can cross package boundaries read-only.
pub struct Rng {
  state : Array[Double]
}

///|
/// Create a generator; `seed` must lie in (0, 2^31-1).
pub fn Rng::new(seed : Double) -> Rng {
  let s = seed.mod(2147483646.0) + 1.0
  Rng::{ state: [s], }
}

///|
/// Raw Park-Miller step, result in (0, 1) open interval.
pub fn Rng::next_uniform(self : Rng) -> Double {
  let s = (self.state[0] * 48271.0).mod(2147483647.0)
  self.state[0] = s
  s / 2147483647.0
}

/// Uniform sample in (lo, hi).

///|
/// Standard normal via Box-Muller (cos branch), deterministic.
pub fn Rng::next_normal(self : Rng) -> Double {
  let u1 = self.next_uniform()
  let u2 = self.next_uniform()
  Double::sqrt(-2.0 * @math.ln(u1)) * @math.cos(6.283185307179586477 * u2)
}

///|
/// N(0,1) sample vector.
pub fn Rng::next_normals(self : Rng, n : Int32) -> Array[Double] {
  let out = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    out[i] = self.next_normal()
    i += 1
  }
  out
}

///|
/// N(mu, sigma^2) sample vector.
pub fn Rng::normals(
  self : Rng,
  n : Int32,
  mu : Double,
  sigma : Double,
) -> Array[Double] {
  let out = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    out[i] = mu + sigma * self.next_normal()
    i += 1
  }
  out
}

/// Bernoulli(p) sample.
