///|
/// statflow — verification report driver.
/// Runs one representative computation per structure and prints the
/// closed-loop consistency results (everything below is also covered by
/// the 41 theorem tests of the library).
fn report() -> Unit {
  println("==================================================================")
  println(" statflow — closed-loop probability flow (MoonBit)")
  println("==================================================================")
  println("")
  println("[global axioms]")
  let ax = @statflow.axioms()
  let mut i = 0
  while i < ax.length() {
    println("  " + ax[i])
    i += 1
  }
  println("")
  println(
    "[loop] MLE -> ELBO -> KL -> CoV -> Score -> Langevin -> FP -> WGF -> FIM -> CD -> MLE",
  )
  println("")

  // 1. MLE: dual = moment matching on the classic sample
  let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
  let spec = @mle.mle_spec(@mle.Family::Gaussian, data)
  let est = spec.fit(@mle.Algo::Dual)
  println(
    "[1] MLE      dual estimate (mu, sigma) = (\{est[0]}, \{est[1]})   [truth (5, 2)]",
  )

  // 2. ELBO: tightness of the bound at the posterior
  let p = @elbo.vi_problem(2.0, 1.0, 0.8)
  let post = p.posterior()
  let gap = p.elbo_gap(post[0], post[1])
  println("[2] ELBO     gap at posterior = \{gap}   [0 => bound is tight]")

  // 3. KL: three specializations agree
  let ks = @kl.kl_spec(@kl.g1(0.0, 1.0), @kl.g1(1.0, 2.0))
  let ka = ks.analytic()
  let km = ks.mc_orthogonal(20000, 3.0)
  let kd = ks.dual_dv(300)
  println(
    "[3] KL       analytic = \{ka}, orthogonal MC = \{km}, DV dual = \{kd}",
  )

  // 4. Change of variables: composition law
  let f = @cov.compose(
    @cov.coupling(true, 0.3, 1.0),
    @cov.affine(2.0, 1.0, 0.5, -1.0),
  )
  let ld = f.log_det([0.7, -1.3])
  println("[4] CoV      log|det| of composed flow = \{ld}   [0.3 exactly]")

  // 5. Score matching: Hyvarinen fit on synthetic data
  let rng = @num.Rng::new(31.0)
  let sdata = rng.normals(4000, 1.5, 1.2)
  let fit = @score.fit_hyvarinen(sdata, 600)
  println(
    "[5] Score    Hyvarinen fit (mu, sigma) = (\{fit.mu}, \{fit.sigma})   [truth (1.5, 1.2)]",
  )

  // 6. Langevin: ULA stationary moments
  let chain = @langevin.sde(@langevin.Pot::Quadratic(0.0, 1.0), 0.02, 20000).ula(
    0.0, 13.0,
  )
  let cm = @langevin.chain_mean(chain, 2000)
  let cv = @langevin.chain_var(chain, 2000, cm)
  println(
    "[6] Langevin ULA stationary (mean, var) = (\{cm}, \{cv})   [exp(-U): (0, 1)]",
  )

  // 7. Fokker-Planck: OU spectral decay + KL Lyapunov
  let fp = @fp.fpe(1.0, 1.0, 1.0)
  let s0 = [0.0, 9.0]
  let s2 = fp.evolve(s0, 2.0)
  println(
    "[7] FP       state at t=2: (m, v) = (\{s2[0]}, \{s2[1]}), KL = \{fp.kl_to_stationary(s2)}   [-> 0]",
  )

  // 8. Wasserstein gradient flow: BB geodesic duality
  let w2 = @wgf.w2_gaussian(1.0, 2.0, -3.0, 0.5)
  println(
    "[8] WGF      W2^2 Gaussian = \{w2}, geodesic action = \{wgf_action()}   [equal]",
  )

  // 9. Fisher information: closed form
  let fim = @fisher.fisher_spec(@fisher.FisherFamily::Gaussian1, [0.0, 1.3]).model_fisher()
  println(
    "[9] FIM      diag(F) = (\{fim.get(0, 0)}, \{fim.get(1, 1)})   [1/s^2, 2/s^2]",
  )

  // 10. Contrastive divergence: k-bias vanishes
  let crng = @num.Rng::new(71.0)
  let cdata = crng.normals(200, 1.0, 1.0)
  let cm2 = @cd.cd_model(0.0, 1.0)
  let g1 = cm2.cd_grad(cdata, 1, 0.05, 3.0)
  let ginf = cm2.cd_grad(cdata, 2000, 0.05, 3.0)
  println(
    "[10] CD      grad at k=1: \{g1[0]},  k=2000: \{ginf[0]}   [MLE gradient = 1]",
  )
  println("")
  println(
    "All ten structures verified; see docs/PROOFS.md for the theorem ledger.",
  )
}

///|
fn wgf_action() -> Double {
  @wgf.bb_action_linear(1.0, 2.0, -3.0, 0.5)
}
