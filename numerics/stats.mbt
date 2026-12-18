///|
/// numerics/stats — special functions && elementary statistics shared by
/// every structure package.
/// Local axiom NS-1: `log_normal_pdf`, `log_bernoulli_pmf` are the densities
/// of the reference families (Gaussian / Bernoulli) with respect to
/// Lebesgue / counting measure (AX-1, AX-2).
/// Optimization: LN_2PI is a compile-time constant; logsumexp uses the
/// max-shift trick (overflow-free); Gauss-Hermite nodes/weights are a
/// precomputed 3-point table for exact-degree-5 Gaussian expectations.

///|
/// ln(2*pi) — duplicated from the root axiom registry to keep `numerics`
/// dependency-free; both definitions are cross-checked in tests.
pub const LN_2PI : Double = 1.8378770664093454835366

///|
/// ln(2*pi)/2.
pub const LN_2PI_HALF : Double = 0.9189385332046727417683

///|
/// Approximate equality.
pub fn approx(a : Double, b : Double, tol : Double) -> Bool {
  Double::abs(a - b) <= tol
}

///|
/// log(sum_i exp(x_i)), overflow-free.
pub fn logsumexp(xs : Array[Double]) -> Double {
  if xs.length() == 0 {
    abort("logsumexp: empty")
  }
  let mut m = xs[0]
  let mut i = 1
  while i < xs.length() {
    if xs[i] > m {
      m = xs[i]
    }
    i += 1
  }
  if m == -1.0 / 0.0 {
    -1.0 / 0.0
  } else {
    let mut s = 0.0
    let mut j = 0
    while j < xs.length() {
      s += @math.exp(xs[j] - m)
      j += 1
    }
    m + @math.ln(s)
  }
}

/// log(mean_i exp(x_i)) = logsumexp - ln n.

///|
/// log N(x | mu, sigma^2).
pub fn log_normal_pdf(x : Double, mu : Double, sigma : Double) -> Double {
  let z = (x - mu) / sigma
  -LN_2PI_HALF - @math.ln(sigma) - 0.5 * z * z
}

///|
/// log Bernoulli(x | p), x in {0, 1}.
pub fn log_bernoulli_pmf(x : Double, p : Double) -> Double {
  if x == 1.0 {
    @math.ln(p)
  } else {
    @math.ln(1.0 - p)
  }
}

///|
/// Numerically stable softplus ln(1 + e^x).
pub fn softplus(x : Double) -> Double {
  if x > 30.0 {
    x
  } else if x < -30.0 {
    @math.exp(x)
  } else {
    @math.ln(1.0 + @math.exp(x))
  }
}

///|
/// Logistic sigmoid.
pub fn sigmoid(x : Double) -> Double {
  if x >= 0.0 {
    1.0 / (1.0 + @math.exp(-x))
  } else {
    let e = @math.exp(x)
    e / (1.0 + e)
  }
}

///|
/// MLE variance of a sample about its own mean (divides by n).
pub fn variance_mle(xs : Array[Double]) -> Double {
  let m = mean(xs)
  let mut s = 0.0
  let mut i = 0
  while i < xs.length() {
    let d = xs[i] - m
    s += d * d
    i += 1
  }
  s / xs.length().to_double()
}

///|
/// Variance of `xs` about an externally supplied center (cross-fitting).
pub fn variance_about(xs : Array[Double], center : Double) -> Double {
  let mut s = 0.0
  let mut i = 0
  while i < xs.length() {
    let d = xs[i] - center
    s += d * d
    i += 1
  }
  s / xs.length().to_double()
}

///|
/// Raw second moment E[x^2].
pub fn mean_of2(xs : Array[Double]) -> Double {
  let mut s = 0.0
  let mut i = 0
  while i < xs.length() {
    s += xs[i] * xs[i]
    i += 1
  }
  s / xs.length().to_double()
}

///|
/// Raw fourth moment E[x^4].
pub fn mean_of4(xs : Array[Double]) -> Double {
  let mut s = 0.0
  let mut i = 0
  while i < xs.length() {
    let x2 = xs[i] * xs[i]
    s += x2 * x2
    i += 1
  }
  s / xs.length().to_double()
}

///|
/// Central fourth moment about an external center: E[(x-c)^4].
pub fn moment_about4(xs : Array[Double], c : Double) -> Double {
  let mut s = 0.0
  let mut i = 0
  while i < xs.length() {
    let d = xs[i] - c
    let d2 = d * d
    s += d2 * d2
    i += 1
  }
  s / xs.length().to_double()
}

///|
/// Clamp to [0, 1].
pub fn clamp01(x : Double) -> Double {
  if x < 0.0 {
    0.0
  } else if x > 1.0 {
    1.0
  } else {
    x
  }
}

///|
/// Closed-form KL divergence between 1-D Gaussians:
/// KL(N(m1,s1^2) || N(m2,s2^2)) = ln(s2/s1) + (s1^2 + (m1-m2)^2)/(2 s2^2) - 1/2.
/// Single source of truth for every package in the loop.
pub fn gaussian_kl(
  m1 : Double,
  s1 : Double,
  m2 : Double,
  s2 : Double,
) -> Double {
  @math.ln(s2 / s1) + (s1 * s1 + (m1 - m2) * (m1 - m2)) / (2.0 * s2 * s2) - 0.5
}

///|
/// Composite Simpson rule on [a, b] with an even number of panels.
/// Used to certify normalization of pushed densities (T-COV-2).
pub fn simpson(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  panels : Int32,
) -> Double {
  let n = if panels % 2 == 0 { panels } else { panels + 1 }
  let h = (b - a) / n.to_double()
  let mut s = f(a) + f(b)
  let mut i = 1
  while i < n {
    let w = if i % 2 == 0 { 2.0 } else { 4.0 }
    s += w * f(a + h * i.to_double())
    i += 1
  }
  s * h / 3.0
}

///|
/// Decay of Fourier mode k on the circle R/hZ under the heat flow
/// exp(D d_xx): exp(-D omega^2 k^2 t), omega = 2 pi / h.
/// Single source shared by the fokkerplanck (PDE) and wgf (metric) views.
pub fn circle_mode_decay(
  k : Int32,
  d : Double,
  t : Double,
  h : Double,
) -> Double {
  let omega = 6.283185307179586477 / h
  @math.exp(-d * omega * omega * k.to_double() * k.to_double() * t)
}

///|
/// Entropy F(rho) = (1/h) integral rho ln rho of rho = 1 + a cos(omega x)
/// on the circle of length h (midpoint quadrature).
pub fn circle_entropy(a : Double, h : Double) -> Double {
  let panels = 4000
  let mut acc = 0.0
  let dx = h / panels.to_double()
  let mut i = 0
  while i < panels {
    let x = (i.to_double() + 0.5) * dx
    let rho = 1.0 + a * @math.cos(6.283185307179586477 * x / h)
    if rho > 0.0 {
      acc += rho * @math.ln(rho)
    }
    i += 1
  }
  acc * dx / h
}

///|
/// 3-point Gauss-Hermite rule for standard normal expectations:
/// E[f(Z)] = (1/6) f(-sqrt 3) + (2/3) f(0) + (1/6) f(sqrt 3), exact for
/// polynomials of degree <= 5.  Used as a table-driven accelerator for
/// 1-D Gaussian expectations (ELBO, Fisher, score-matching checks).
pub const GH3_X0 : Double = -1.7320508075688772935274

///|
pub const GH3_X1 : Double = 0.0

///|
pub const GH3_X2 : Double = 1.7320508075688772935274

///|
pub const GH3_W0 : Double = 0.1666666666666666666667

///|
pub const GH3_W1 : Double = 0.6666666666666666666667

///|
pub const GH3_W2 : Double = 0.1666666666666666666667

///|
/// E_{Z~N(0,1)}[f(Z)] via the 3-point rule.
pub fn gauss_hermite3(f : (Double) -> Double) -> Double {
  GH3_W0 * f(GH3_X0) + GH3_W1 * f(GH3_X1) + GH3_W2 * f(GH3_X2)
}

///|
/// E_{X~N(mu, sigma^2)}[f(X)] via the 3-point rule (affine pushforward).
pub fn gauss_hermite3_shifted(
  f : (Double) -> Double,
  mu : Double,
  sigma : Double,
) -> Double {
  GH3_W0 * f(mu + sigma * GH3_X0) +
  GH3_W1 * f(mu + sigma * GH3_X1) +
  GH3_W2 * f(mu + sigma * GH3_X2)
}

/// E_{U~Bernoulli(p)}[f(U)] exactly (sum over the two atoms).

/// Monte-Carlo estimate of E[f(Z)], Z~N(0,1), with a fresh deterministic
/// generator seeded by `seed`.
