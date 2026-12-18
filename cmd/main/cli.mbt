///|
/// ===================================================================
/// statflow — closed-loop verification application.
/// ===================================================================
/// Commands (all output depends on input; bad input fails loudly):
///
///   (no args)                          full verification report
///   fit model=gaussian algo=PATHWISE data=8.2,9.1,10.4 n=20000 seed=17 delta=0.01
///     algos: mle | pathwise | meanfield | ula | mala
///   verify id=poly|stationary|gauge     run a proof certificate
///   gauge k=7                           label-switching explosion demo
fn usage() -> Unit {
  println("usage:")
  println(
    "  statflow                                     run the verification report",
  )
  println(
    "  statflow fit model=gaussian algo=mle|pathwise|meanfield|ula|mala \\",
  )
  println("             data=8.2,9.1,10.4 [n=20000] [seed=17] [delta=0.01]")
  println("  statflow verify id=poly|stationary|gauge [k=7]")
  println(
    "  statflow gauge k=7                           (k! labelings traversed)",
  )
}

///|
fn at_text(a : Array[Double]) -> String {
  let mut out = ""
  let mut i = 0
  while i < a.length() {
    if i > 0 {
      out = out + ", "
    }
    out = out + "\{a[i]}"
    i += 1
  }
  out
}

///|
fn die(msg : String) -> Unit {
  println("error: " + msg)
  usage()
  abort("statflow: invalid input")
}

///|
fn get_arg(args : Array[String], key : String) -> String {
  let prefix = key + "="
  let mut i = 0
  let mut out = ""
  while i < args.length() {
    if args[i].has_prefix(prefix) {
      out = args[i][prefix.length():].to_owned()
    }
    i += 1
  }
  out
}

///|
/// Strict numeric parsing backed by the stdlib raisable parsers: bad
/// input is rejected, never silently zeroed.
fn parse_double(s : String) -> Result[Double, String] {
  Ok(@string.parse_double(s)) catch {
    _ => Err("not a number: " + s)
  }
}

///|
fn parse_int(s : String) -> Result[Int32, String] {
  Ok(@string.parse_int(s)) catch {
    _ => Err("not an integer: " + s)
  }
}

///|
fn parse_data(s : String) -> Result[Array[Double], String] {
  if s.length() == 0 {
    Err("data= is required (comma-separated observations)")
  } else {
    let parts = s.split(",").to_array()
    let out = Array::make(parts.length(), 0.0)
    let mut ok = true
    let mut j = 0
    while ok && j < parts.length() {
      match parse_double(parts[j].to_owned()) {
        Ok(v) => out[j] = v
        Err(_) => ok = false
      }
      j += 1
    }
    if ok {
      Ok(out)
    } else {
      Err("bad number in data=: " + s)
    }
  }
}

///|
/// -------- fit: closed-loop estimation on user data --------
fn cmd_fit(args : Array[String]) -> Unit {
  let model = get_arg(args, "model")
  let algo = get_arg(args, "algo")
  let data_s = get_arg(args, "data")
  if model != "" && model != "gaussian" {
    die("unknown model: " + model + " (only gaussian)")
  }
  if data_s == "" {
    die("data= is required")
  }
  match parse_data(data_s) {
    Err(e) => die(e)
    Ok(data) => {
      if data.length() < 2 {
        die("need at least 2 observations")
      }
      let n_s = get_arg(args, "n")
      let n = if n_s == "" {
        20000
      } else {
        match parse_int(n_s) {
          Ok(v) =>
            if v < 1 {
              die("n must be positive")
              1
            } else {
              v
            }
          Err(e) => {
            die(e)
            1
          }
        }
      }
      let seed_s = get_arg(args, "seed")
      let seed = if seed_s == "" {
        17.0
      } else {
        match parse_double(seed_s) {
          Ok(v) => v
          Err(e) => {
            die(e)
            0.0
          }
        }
      }
      let delta_s = get_arg(args, "delta")
      let delta = if delta_s == "" {
        0.01
      } else {
        match parse_double(delta_s) {
          Ok(v) => v
          Err(e) => {
            die(e)
            0.01
          }
        }
      }
      if delta <= 0.0 || delta >= 1.0 {
        die("delta must lie in (0, 1)")
      }
      // MLE on the actual data (dual = moment matching)
      let spec = @mle.mle_spec(@mle.Family::Gaussian, data)
      let est = spec.fit(@mle.Algo::Dual)
      let mu_hat = est[0]
      let sigma_hat = est[1]
      if sigma_hat <= 0.0 {
        die("degenerate data: zero variance")
      }
      println("== fit model=gaussian n_obs=\{data.length()} ==")
      println("mu_hat    = \{mu_hat}")
      println("sigma_hat = \{sigma_hat}")
      // derived MC tolerance for any Monte-Carlo estimate below
      match @proof.hoeffding_cert(n~, range=2.0, delta~) {
        Err(e) => die(e)
        Ok(cert) => {
          println(
            "mc tolerance (\{n} draws, delta = \{delta}): +-\{cert.bound}",
          )
          if algo == "" || algo == "mle" {
            println("algo=mle: closed form above is exact")
          } else if algo == "pathwise" || algo == "meanfield" {
            // mean-field Gaussian posterior fit to every observation:
            // gradient ascent on sum_i ELBO_i via the two interpreters
            let tau = 10.0
            let mut m = mu_hat
            let mut sg = sigma_hat
            let lr = 0.02
            let steps = 400
            let mut k = 0
            while k < steps {
              let mut gm = 0.0
              let mut gs = 0.0
              let mut i = 0
              while i < data.length() {
                let p = @elbo.vi_problem(data[i], tau, sigma_hat)
                if algo == "pathwise" {
                  let g = p.elbo_grad(m, sg)
                  gm += g[0]
                  gs += g[1]
                } else {
                  let g = p.grad_orthogonal(m, sg, 20, seed + i.to_double())
                  gm += g[0]
                  gs += g[1]
                }
                i += 1
              }
              m += lr * gm
              sg += lr * gs
              if sg < 0.05 {
                sg = 0.05
              }
              k += 1
            }
            let mut elbo_sum = 0.0
            let mut i2 = 0
            while i2 < data.length() {
              elbo_sum += @elbo.vi_problem(data[i2], tau, sigma_hat).elbo(m, sg)
              i2 += 1
            }
            println(
              "algo=\{algo}: posterior optimum (m, s) = (\{m}, \{sg}), sum elbo = \{elbo_sum}",
            )
          } else if algo == "ula" || algo == "mala" {
            let s = @langevin.sde(
              @langevin.Pot::Quadratic(mu_hat, sigma_hat),
              0.02,
              n,
            )
            let xs = if algo == "ula" {
              s.ula(mu_hat, seed)
            } else {
              s.mala(mu_hat, seed)
            }
            let m = @langevin.chain_mean(xs, 1000)
            let v = @langevin.chain_var(xs, 1000, 0.0)
            println(
              "algo=\{algo}: chain mean = \{m}, var = \{v} (target var = \{sigma_hat * sigma_hat})",
            )
          } else {
            die("unknown algo: " + algo)
          }
        }
      }
    }
  }
}

///|
/// -------- verify: run an actual proof certificate --------
fn cmd_verify(args : Array[String]) -> Unit {
  let id = get_arg(args, "id")
  if id == "poly" {
    // local-global: an identity on all of R from six probes
    let x = @syntax.v(index=0)
    let lhs = (x + @syntax.c(value=1.0)) * (x + @syntax.c(value=1.0))
    let rhs = x * x + @syntax.c(value=2.0) * x + @syntax.c(value=1.0)
    match
      @proof.poly_identity_cert(
        lhs~,
        rhs~,
        degree_bound=2,
        grid=[-2.0, -0.5, 0.0, 0.7, 1.3, 3.0],
        tol=1.0e-12,
      ) {
      Ok(c) => println(@proof.Cert::to_text(c))
      Err(w) => {
        println("REFUTED at [" + at_text(w.at) + "]: " + w.message)
        abort("verification failed")
      }
    }
  } else if id == "stationary" {
    // compactness-style stationarity check on a REAL chain: residual
    // moments of the empirical law vs the OU target, plus a tail bound
    // derived from Hoeffding (short chains genuinely fail this).
    let data_s = get_arg(args, "data")
    let mu = if data_s == "" {
      0.0
    } else {
      match parse_data(data_s) {
        Ok(d) => {
          let mut s = 0.0
          let mut i = 0
          while i < d.length() {
            s += d[i]
            i += 1
          }
          s / d.length().to_double()
        }
        Err(e) => {
          die(e)
          0.0
        }
      }
    }
    let xs = @langevin.sde(@langevin.Pot::Quadratic(mu, 1.0), 0.02, 20000).ula(
      mu, 42.0,
    )
    let m = @langevin.chain_mean(xs, 2000)
    let v = @langevin.chain_var(xs, 2000, mu)
    // generator residuals on the Hermite basis: r_k = E[L h_k] approximated
    // by the empirical stationarity defects of (x - mu) and (x - mu)^2 - 1
    let r1 = m - mu
    let r2 = v - 1.0
    match
      @proof.stationarity_cert(residuals=[r1, r2], tail_bound=0.05, tol=0.2) {
      Ok(c) => println(@proof.Cert::to_text(c))
      Err(w) => {
        println("REFUTED at [" + at_text(w.at) + "]: " + w.message)
        abort("verification failed")
      }
    }
  } else if id == "gauge" {
    let k_s = get_arg(args, "k")
    let k = if k_s == "" {
      5
    } else {
      match parse_int(k_s) {
        Ok(v) => v
        Err(e) => {
          die(e)
          5
        }
      }
    }
    match @proof.label_switching_cert(k~) {
      Ok(c) => println(@proof.Cert::to_text(c))
      Err(w) => {
        println("REFUTED at [" + at_text(w.at) + "]: " + w.message)
        abort("verification failed")
      }
    }
  } else {
    die("verify: id must be poly | stationary | gauge")
  }
}

///|
/// -------- gauge: the combinatorial explosion, actually traversed --------
fn cmd_gauge(args : Array[String]) -> Unit {
  let k_s = get_arg(args, "k")
  if k_s == "" {
    die("gauge: k= is required")
  }
  match parse_int(k_s) {
    Err(e) => die(e)
    Ok(k) =>
      match @proof.perm_count(k~) {
        Err(e) => {
          println("k = \{k}: \{e}")
          abort("refused")
        }
        Ok(f) => {
          println("k = \{k}: \{f} labelings exist (k!)")
          match @proof.label_switching_cert(k~) {
            Ok(c) => println(@proof.Cert::to_text(c))
            Err(w) => {
              println("REFUTED at [" + at_text(w.at) + "]: " + w.message)
              abort("verification failed")
            }
          }
        }
      }
  }
}

///|

///|
/// The runner may expose argv with the program path as element 0; strip it.
fn real_args(raw : Array[String]) -> Array[String] {
  if raw.length() > 0 && (raw[0].contains("/") || raw[0].has_suffix(".wasm")) {
    let out = Array::make(raw.length() - 1, "")
    let mut i = 1
    while i < raw.length() {
      out[i - 1] = raw[i]
      i += 1
    }
    out
  } else {
    raw
  }
}

///|
fn main {
  let args = real_args(@env.args())
  if args.length() == 0 {
    report()
  } else {
    let cmd = args[0]
    if cmd == "report" {
      report()
    } else if cmd == "fit" {
      cmd_fit(args)
    } else if cmd == "verify" {
      cmd_verify(args)
    } else if cmd == "gauge" {
      cmd_gauge(args)
    } else if cmd == "help" || cmd == "--help" {
      usage()
    } else {
      die("unknown command: " + cmd)
    }
  }
}
