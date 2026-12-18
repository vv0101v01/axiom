///|
/// Macro-level perspective (the closed loop of the whole library).
///
/// The ten implemented structures are one single loop:
///
///   MLE --duality--> ELBO --gap--> KL --pushforward--> Change of Variables
///     ^                                                   |
///     |                                                   v
///   Contrastive Divergence <--negative phase-- Score Matching
///     |                                                   |
///     v                                                   v
///   Fisher Information <--local metric-- Langevin Dynamics --forward eq.--> Fokker-Planck
///     ^                                                   |
///     |______________ W2 geometry / JKO ___________________|
///
/// Every arrow is a theorem proved numerically in the package tests
/// (see docs/PROOFS.md).  All packages depend only on `numerics`
/// (lattice-free, closed under the operations they use).
///
/// Global axioms (AX-1 .. AX-6).  They are declared once here and are the
/// only assumptions used anywhere in the library; every theorem in
/// docs/PROOFS.md cites them.  Local (package-level) axioms are declared
/// in the header comment of each package.

///|
/// AX-1 Kolmogorov: a probability measure is non-negative, countably
/// additive and normalized; densities are w.r.t. a fixed reference measure.
/// AX-2 Radon-Nikodym: all densities used here exist and are positive a.e.
/// AX-3 Fubini-Tonelli: iterated integrals may be interchanged.
/// AX-4 Smoothness & tails: log-densities are C^2 with Gaussian tails, so
/// integration by parts has no boundary term.
/// AX-5 Ito: (dW)^2 = dt; the Ito and Stratonovich drifts of the noise
/// terms used here coincide (additive noise).
/// AX-6 Quotient principle: finite group actions on parameter/sample spaces
/// preserve all measures below (unit Jacobian per group element).
pub fn axioms() -> Array[String] {
  [
    "AX-1 Kolmogorov: probability measure, densities w.r.t. reference measure", "AX-2 Radon-Nikodym: densities exist and are positive a.e.",
    "AX-3 Fubini-Tonelli: interchange of iterated integrals", "AX-4 Smoothness & tails: log-density C^2, Gaussian tails, IBP valid",
    "AX-5 Ito: (dW)^2 = dt; additive noise => Ito = Stratonovich", "AX-6 Quotient: finite group actions preserve measure (unit Jacobian)",
  ]
}

///|
/// Global numeric axioms-as-constants used by every package.
/// LN_2PI = ln(2*pi), the universal Gaussian normalizer term.
pub const LN_2PI : Double = 1.8378770664093454835366

///|
/// Absolute tolerance of the library's numerical theorems.
pub const NUM_TOL : Double = 1.0e-6
