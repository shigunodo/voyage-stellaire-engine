//! Native CLI.
//!   stellar edd <M> <R> [X] [Z]          Eddington standard model as TSV
//!   stellar pack-tables <input> <output> [--stride N]
//!       Turn the f64 tables exported from MESA into f32 tables for delivery, keeping every N-th grid point.
//!   stellar evolve <M> [Z] [--ov] [--n N] [--max-steps K] [--tc Tc] [--past-tams]
//!       --ov: exponential overshoot (f = 0.016), --n: number of zones (default 400), --tc: initial central temperature,
//!       --past-tams: do not stop at the end of the main sequence (for development)
//!   stellar life <M> [Z] [--ov] [--max-steps K] [--superwind] [--sv20] [--no-sv20]
//!       From the pre-main sequence to the end (thermal pulses / end of carbon burning), including phase detection and the helium flash
//!   stellar life <M> [Z] [--ov] --max-age T --eta η (Reimers η; default 0.1 for Z ≥ 0.001, 0.3 below) --ov-he (overshoot on He-burning cores too; experimental)
//!       Stop once the age exceeds T [yr] (for the cluster grid: low-mass stars that stay on the main sequence beyond the age of the universe)
//!   stellar pack-tracks <input> <output> [--z Z]
//!       Resample life histories at evolutionary milestones (EEPs) into a cluster grid (tracks.rs)
//!   stellar compare-profile <MESA profile*.data>
//!       Evaluate EOS, opacity and ε_nuc at the (T, ρ, composition) of each MESA zone and compare with the MESA values
//!       (evolve) computes from pre-MS to the end of the main sequence (central X < 1e-4) and writes the history as TSV to stdout.
//!       Tables are read from data/tables (changeable with the environment variable STELLAR_TABLES).

use stellar_core::constants::{MSUN, SECYER};
use stellar_core::micro::{Micro, H1};
use stellar_core::star::{Params, Star, I_LND, I_LNT, I_X};
use stellar_core::eddington_standard_model;
use std::time::Instant;

mod tracks;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("edd") => edd(&args[1..]),
        Some("evolve") => evolve(&args[1..]),
        Some("life") => life(&args[1..]),
        Some("compare-profile") => compare_profile(&args[1..]),
        Some("pack-tables") => pack_tables(&args[1..]),
        Some("pack-tracks") => tracks::pack_tracks(&args[1..]),
        _ => eprintln!("usage: stellar edd <M> <R> [X] [Z] | stellar evolve <M> [Z] [--ov] [--n N]"),
    }
}

fn edd(a: &[String]) {
    let a: Vec<f64> = a.iter().filter_map(|s| s.parse().ok()).collect();
    let (m, r) = (*a.first().unwrap_or(&1.0), *a.get(1).unwrap_or(&1.0));
    let (x, z) = (*a.get(2).unwrap_or(&0.70), *a.get(3).unwrap_or(&0.014));
    let (p, beta) = eddington_standard_model(m, r, x, z, 50);
    println!("# Eddington standard model  M={m} Msun  R={r} Rsun  X={x}  Z={z}  beta={beta:.5}");
    println!("# q\tr/Rsun\tT[K]\trho[g/cc]\tP[dyn/cm2]");
    for i in 0..p.len() {
        println!("{:.5}\t{:.5}\t{:.4e}\t{:.4e}\t{:.4e}", p.q[i], p.r_rsun[i], p.temperature[i], p.density[i], p.pressure[i]);
    }
}

/// From the pre-main sequence to the end (using evolve::Evolution)
fn life(a: &[String]) {
    use stellar_core::evolve::{Evolution, Outcome};
    let with_value = ["--max-steps", "--dump-at", "--max-age", "--eta", "--profiles"];
    let mut nums: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < a.len() {
        if with_value.contains(&a[i].as_str()) {
            i += 2;
            continue;
        }
        if let Ok(v) = a[i].parse() {
            nums.push(v);
        }
        i += 1;
    }
    let flag = |f: &str| a.iter().position(|s| s == f);
    let opt = |f: &str| flag(f).and_then(|i| a.get(i + 1)).and_then(|s| s.parse::<f64>().ok());
    let mass = *nums.first().unwrap_or(&1.0);
    let mut p = Params::new(mass, *nums.get(1).unwrap_or(&0.014));
    if flag("--ov").is_some() {
        p.ov_f = 0.016;
        p.ov_f0 = 0.008;
    }
    if flag("--no-wind").is_some() {
        p.wind = false;
    }
    if flag("--no-ledoux-icz").is_some() {
        // for comparison: the inner edge of the ICZ also with the Schwarzschild criterion (the older behavior)
        p.ledoux_icz = false;
    }
    if let Some(eta) = opt("--eta") {
        p.reimers_eta = eta;
    }
    if flag("--superwind").is_some() {
        // experimental: high-L/M wind of luminous red supergiants (Vink & Sabhahit 2023)
        p.rsg_superwind = true;
        // hot-star winds blend Vink and Sander & Vink 2020 by surface X
        p.wr_sv20 = true;
    }
    if flag("--sv20").is_some() {
        // experimental: blend Vink and Sander & Vink 2020 even without superwind
        p.wr_sv20 = true;
    }
    if flag("--no-sv20").is_some() {
        // for comparison: switch to Nugis & Lamers at X = 0.4 (same as MESA's Dutch scheme)
        p.wr_sv20 = false;
    }
    if flag("--no-deep-bc").is_some() {
        // for comparison: keep the τ = 2/3 gray atmosphere even after stripping
        p.wr_deep_bc = false;
    }
    if flag("--mltpp").is_some() {
        // experimental: MLT++ (off by default, since convergence fails in yellow supergiants before stripping)
        p.mlt_pp = true;
    }
    if flag("--ov-he").is_some() {
        // overshoot on He-burning convective cores too (experimental); without --ov, a value that adds none to H-burning cores
        p.ov_f = 0.016;
        p.ov_f0 = 0.008;
        p.ov_he_core = true;
    }
    let max_steps = opt("--max-steps").unwrap_or(20000.0) as usize;
    let dir = std::env::var("STELLAR_TABLES").unwrap_or_else(|_| "data/tables".into());
    let micro = Micro::load_dir(std::path::Path::new(&dir)).expect("failed to load the tables");
    let t1 = Instant::now();
    let mut ev = match Evolution::new(p, &micro) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("stopped: initial model: {e}");
            return;
        }
    };
    // For accuracy evaluation: with --profiles <dir>, the per-zone quantities (snapshot::PROFILE_FIELDS) of milestone models are
    // written to <dir>/<model>_<milestone>.tsv. Milestones are phase changes, mid main sequence (Xc < 0.35), mid core He burning (Yc < 0.5) and the end
    let prof_dir = flag("--profiles").and_then(|i| a.get(i + 1)).map(std::path::PathBuf::from);
    if let Some(d) = &prof_dir {
        std::fs::create_dir_all(d).expect("cannot create the --profiles directory");
    }
    let write_profile = |ev: &Evolution, tag: &str| {
        let Some(d) = &prof_dir else { return };
        let sn = stellar_core::snapshot::take(&ev.star, &micro, 0, 0, ev.phase, &ev.diag);
        let mut out = stellar_core::snapshot::PROFILE_FIELDS.join("\t");
        out.push('\n');
        for j in 0..sn.n {
            let row: Vec<String> = (0..stellar_core::snapshot::PROFILE_FIELDS.len()).map(|i| format!("{:.6e}", sn.profile[i * sn.n + j])).collect();
            out.push_str(&row.join("\t"));
            out.push('\n');
        }
        let _ = std::fs::write(d.join(format!("{:05}_{tag}.tsv", ev.star.model)), out);
    };
    // columns: after the computational work (asm, res), quantities for accuracy evaluation (ms: time of this step, Lnuc/L, convective core mass, pp and CNO luminosities, surface composition)
    println!("model\tage_yr\tlog_dt\tlogL\tlogTeff\tlogR\tlogTc\tlogRhoc\tXc\tYc\tC12c\tphase\tmass\tlogLH\tlogLHe\tlogLC\tlogLnu\tMhe\tMco\tlogMdot\tn\titers\tretries\tasm\tres\tms\tLnuc_div_L\tMcc\tlogLpp\tlogLcno\tXs\tYs\tC12s\tN14s\tO16s");
    let mut ended = String::from("MaxSteps");
    let mut last_phase = ev.phase as u8;
    let (mut mid_ms, mut mid_he) = (false, false);
    write_profile(&ev, "init");
    for _ in 0..max_steps {
        let ts = Instant::now();
        let out = match ev.step(&micro) {
            Ok(o) => o,
            Err(e) => {
                ended = format!("failed: {e}");
                break;
            }
        };
        let (it, rt, asm, res) = match &out {
            Outcome::Step(i) => (i.iters, i.retries, i.assembles, i.residuals),
            Outcome::Flash { flash_yr } => {
                eprintln!("helium flash: rebuilt the ZAHB (+{flash_yr:.2e} yr)");
                (0, 0, 0, 0)
            }
            Outcome::Stripped { strip_yr, m_lost } => {
                eprintln!("stripped: removed {m_lost:.2} M☉ of envelope and rebuilt the star (+{strip_yr:.2e} yr, model {})", ev.star.model);
                (0, 0, 0, 0)
            }
            Outcome::Ended(_) => (0, 0, 0, 0),
        };
        let step_ms = 1e3 * ts.elapsed().as_secs_f64();
        let s = &ev.star;
        let c = s.center();
        let d = ev.diag;
        let lg = |x: f64| x.max(1e-99).log10();
        let sn = stellar_core::snapshot::take(s, &micro, 0, 0, ev.phase, &d);
        let sc = |k: &str| sn.scalars[stellar_core::snapshot::SCALAR_FIELDS.iter().position(|f| *f == k).unwrap()];
        let surf = |k: &str| sn.profile[stellar_core::snapshot::PROFILE_FIELDS.iter().position(|f| *f == k).unwrap() * sn.n + sn.n - 1] as f64;
        println!(
            "{}\t{:.8e}\t{:.4}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.3e}\t{:.3e}\t{:.3e}\t{}\t{:.5}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.5}\t{:.4}\t{:.4}\t{:.4}\t{:.5}\t{:.5}\t{:.4e}\t{:.4e}\t{:.4e}",
            s.model,
            s.age / SECYER,
            (s.dt / SECYER).log10(),
            s.luminosity_lsun().log10(),
            s.teff().log10(),
            (s.radius() / 6.957e10).log10(),
            c[I_LNT] / std::f64::consts::LN_10,
            c[I_LND] / std::f64::consts::LN_10,
            c[I_X + H1],
            c[I_X + stellar_core::micro::HE4],
            c[I_X + stellar_core::micro::C12],
            ev.phase as u8,
            s.m_total / 1.98847e33,
            lg(d.l_h),
            lg(d.l_he),
            lg(d.l_c),
            lg(d.l_nu),
            d.m_he,
            d.m_co,
            lg(s.mdot),
            s.n,
            it,
            rt,
            asm,
            res,
            step_ms,
            sc("Lnuc_div_L"),
            sc("Mcc"),
            lg(sc("L_pp")),
            lg(sc("L_cno")),
            surf("h1"),
            surf("he4"),
            surf("c12"),
            surf("n14"),
            surf("o16")
        );
        let ph = ev.phase as u8;
        if ph != last_phase {
            write_profile(&ev, &format!("phase{ph}"));
            last_phase = ph;
        }
        if !mid_ms && ph == 1 && c[I_X + stellar_core::micro::H1] < 0.35 {
            write_profile(&ev, "xc035");
            mid_ms = true;
        }
        if !mid_he && ph == 4 && c[I_X + stellar_core::micro::HE4] < 0.5 {
            write_profile(&ev, "yc050");
            mid_he = true;
        }
        if opt("--dump-at").map(|m| m as usize) == Some(s.model) {
            // for development: print all zones of this model
            eprintln!("k\tm\tlogT\tlogRho\tL\the4\tc12\to16\tconv\tgrad_rad\tgrad_ad\tlogD\tdm\tgrad_T\tlogR");
            for k in 0..s.n {
                let m = s.m_face[k] / 1.98847e33;
                let v = &s.v[k];
                eprintln!(
                    "{k}\t{m:.5}\t{:.4}\t{:.4}\t{:.4e}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{:.4}\t{:.2}\t{:.3e}\t{:.4}\t{:.4}",
                    v[I_LNT] / std::f64::consts::LN_10,
                    v[I_LND] / std::f64::consts::LN_10,
                    v[stellar_core::star::I_L],
                    v[I_X + stellar_core::micro::HE4],
                    v[I_X + stellar_core::micro::C12],
                    v[I_X + stellar_core::micro::O16],
                    s.conv[k] as u8,
                    s.grad_rad[k],
                    s.grad_ad[k],
                    s.d_mix[k].max(1e-99).log10(),
                    s.dm[k] / 1.98847e33,
                    s.grad_t[k],
                    s.v[k][stellar_core::star::I_LNR] / std::f64::consts::LN_10
                );
            }
        }
        if let Outcome::Ended(e) = out {
            ended = format!("{e:?}");
            break;
        }
        // for the cluster grid: stop beyond the age of the universe (low-mass stars still on the main sequence)
        if opt("--max-age").is_some_and(|t| s.age / SECYER > t) {
            ended = String::from("MaxAge");
            break;
        }
    }
    write_profile(&ev, "end");
    let el = t1.elapsed().as_secs_f64();
    eprintln!("end: {ended}  time {el:.2} s, {} models, {:.1} ms/model", ev.star.model, 1e3 * el / ev.star.model.max(1) as f64);
}

fn evolve(a: &[String]) {
    // positional arguments (excluding option names and their values)
    let with_value = ["--n", "--max-steps", "--tc"];
    let mut nums: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < a.len() {
        if with_value.contains(&a[i].as_str()) {
            i += 2;
            continue;
        }
        if !a[i].starts_with("--") {
            if let Ok(v) = a[i].parse() {
                nums.push(v);
            }
        }
        i += 1;
    }
    let flag = |f: &str| a.iter().position(|s| s == f);
    let opt = |f: &str| flag(f).and_then(|i| a.get(i + 1)).and_then(|s| s.parse::<f64>().ok());
    let mass = *nums.first().unwrap_or(&1.0);
    let z = *nums.get(1).unwrap_or(&0.014);
    let mut p = Params::new(mass, z);
    if flag("--ov").is_some() {
        p.ov_f = 0.016;
        p.ov_f0 = 0.008;
    }
    if let Some(n) = opt("--n") {
        p.n_cells = n as usize;
    }
    let max_steps = opt("--max-steps").unwrap_or(5000.0) as usize;
    let dir = std::env::var("STELLAR_TABLES").unwrap_or_else(|_| "data/tables".into());
    let t0 = Instant::now();
    let micro = Micro::load_dir(std::path::Path::new(&dir)).expect("failed to load the tables");
    eprintln!("tables loaded: {:.2} s", t0.elapsed().as_secs_f64());

    let mut star = Star::pre_ms_auto(p, opt("--tc").unwrap_or(1.5e6), &micro).expect("initial model");
    let t1 = Instant::now();
    println!("model\tage_yr\tlog_dt\tlogL\tlogTeff\tlogR\tlogTc\tlogRhoc\tXc\tLnuc_div_L\tMcc\titers\tretries");
    let mut zams_age = None;
    for _ in 0..max_steps {
        let info = match star.step(&micro) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("stopped: {e}");
                break;
            }
        };
        let c = star.center();
        let xc = c[I_X + H1];
        let lnuc = star.l_nuc(&micro) / star.luminosity_lsun();
        if zams_age.is_none() && lnuc > 0.99 {
            zams_age = Some(star.age);
        }
        println!(
            "{}\t{:.6e}\t{:.4}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.6}\t{:.5}\t{:.4}\t{}\t{}",
            star.model,
            star.age / SECYER,
            (star.dt / SECYER).log10(),
            star.luminosity_lsun().log10(),
            star.teff().log10(),
            (star.radius() / 6.957e10).log10(),
            c[I_LNT] / std::f64::consts::LN_10,
            c[I_LND] / std::f64::consts::LN_10,
            xc,
            lnuc,
            star.conv_core_mass(),
            info.iters,
            info.retries
        );
        if xc < 1e-4 && flag("--past-tams").is_none() {
            break;
        }
    }
    let el = t1.elapsed().as_secs_f64();
    eprintln!("time {:.2} s, {} models, {:.1} ms/model", el, star.model, 1e3 * el / star.model.max(1) as f64);
    if std::env::var("STELLAR_PROFILE").is_ok() {
        let p = stellar_core::star::profile_seconds();
        eprintln!("breakdown: cell evaluation {:.2}s, equations {:.2}s, linear {:.2}s, line search {:.2}s", p[0], p[1], p[2], p[3]);
    }
    if let Some(z) = zams_age {
        eprintln!("ZAMS age {:.4e} yr, MS lifetime (ZAMS→Xc<1e-4) {:.4} Gyr", z / SECYER, (star.age - z) / SECYER / 1e9);
    }
    let _ = MSUN;
}

/// Evaluate the stellar-core microphysics at the (T, ρ, composition) of each zone of a MESA profile and compare with the MESA values
fn compare_profile(a: &[String]) {
    use stellar_core::micro::{NSPEC, SPECIES_NAMES};
    let path = a.first().expect("a profile path is required");
    let text = std::fs::read_to_string(path).expect("cannot read");
    let lines: Vec<&str> = text.lines().collect();
    let names: Vec<&str> = lines[5].split_whitespace().collect();
    let col = |n: &str| names.iter().position(|&c| c == n).unwrap_or_else(|| panic!("column {n} is missing"));
    let dir = std::env::var("STELLAR_TABLES").unwrap_or_else(|_| "data/tables".into());
    let micro = Micro::load_dir(std::path::Path::new(&dir)).unwrap();
    let rows: Vec<Vec<f64>> = lines[6..]
        .iter()
        .map(|l| l.split_whitespace().map(|v| v.parse().unwrap_or(f64::NAN)).collect())
        .collect();
    println!("zone\tlogT\tlogRho\tP/P_mesa\tkap/kap_mesa\tgradad-mesa\teps/eps_mesa\teps_mesa\tkap_mesa");
    let step = (rows.len() / 40).max(1);
    for r in rows.iter().step_by(step) {
        let lt = r[col("logT")] * std::f64::consts::LN_10;
        let ld = r[col("logRho")] * std::f64::consts::LN_10;
        let mut x = [0.0; NSPEC];
        for i in 0..NSPEC {
            x[i] = r[col(SPECIES_NAMES[i])];
        }
        let zm = stellar_core::micro::metals(&x);
        let e = micro.eos(lt, ld, x[H1], zm);
        let k = micro.kappa(lt, ld, x[H1], zm);
        let b = micro.burn(lt, ld, &x);
        let p_m = 10f64.powf(r[col("logP")]);
        let eps_m = r[col("eps_nuc")];
        println!(
            "{}\t{:.3}\t{:.3}\t{:.4}\t{:.4}\t{:+.4}\t{:.4}\t{:.3e}\t{:.3e}",
            r[col("zone")],
            r[col("logT")],
            r[col("logRho")],
            e.p / p_m,
            k / r[col("opacity")],
            e.grad_ad - r[col("grada")],
            if eps_m.abs() > 1e-10 { b.eps_nuc / eps_m } else { f64::NAN },
            eps_m,
            r[col("opacity")]
        );
    }
}

/// Build the tables for delivery: 2D tables keep every stride-th point of the (logT, logQ/logR) grid and are converted to f32.
/// The nodes carry MESA's exact partial derivatives, so bicubic Hermite interpolation stays accurate after thinning.
fn pack_tables(a: &[String]) {
    let inp = std::path::Path::new(a.first().expect("an input directory is required"));
    let out = std::path::Path::new(a.get(1).expect("an output directory is required"));
    let stride = a.iter().position(|s| s == "--stride").and_then(|i| a.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(2usize);
    std::fs::create_dir_all(out).unwrap();
    let f64s = |b: &[u8]| -> Vec<f64> { b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect() };
    let write_f32 = |path: &std::path::Path, v: &[f64]| {
        let bytes: Vec<u8> = v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    };
    for (name, yname, nf) in [("eos", "logQ", 8usize), ("kap", "logR", 3usize), ("neu", "logRho", 3usize)] {
        if !inp.join(format!("{name}.json")).exists() {
            eprintln!("{name}: missing, skipped");
            continue;
        }
        let mut meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(inp.join(format!("{name}.json"))).unwrap()).unwrap();
        let raw = f64s(&std::fs::read(inp.join(format!("{name}.bin"))).unwrap());
        let ax = |m: &serde_json::Value, k: &str| (m[k]["n"].as_u64().unwrap() as usize, m[k]["step"].as_f64().unwrap());
        let (nt, st) = ax(&meta, "logT");
        let (ny, sy) = ax(&meta, yname);
        // number of layers: X layers and metallicity Zm layers for EOS and opacity, composition layers for neutrinos
        let count = |k: &str| meta[k].as_array().map(|a| a.len()).unwrap_or(0);
        let nx = count("X") + count("Zm") + count("layers");
        assert_eq!(raw.len(), nx * ny * nt * nf);
        assert!((nt - 1) % stride == 0 && (ny - 1) % stride == 0, "the number of grid points is not divisible by stride");
        let (nt2, ny2) = ((nt - 1) / stride + 1, (ny - 1) / stride + 1);
        let mut v = Vec::with_capacity(nx * ny2 * nt2 * nf);
        for ix in 0..nx {
            for iy in (0..ny).step_by(stride) {
                for it in (0..nt).step_by(stride) {
                    let base = ((ix * ny + iy) * nt + it) * nf;
                    v.extend_from_slice(&raw[base..base + nf]);
                }
            }
        }
        meta["logT"]["n"] = nt2.into();
        meta["logT"]["step"] = (st * stride as f64).into();
        meta[yname]["n"] = ny2.into();
        meta[yname]["step"] = (sy * stride as f64).into();
        meta["dtype"] = "f32".into();
        std::fs::write(out.join(format!("{name}.json")), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
        write_f32(&out.join(format!("{name}.bin")), &v);
        eprintln!("{name}: {nt}×{ny} → {nt2}×{ny2}, {:.2} MB", v.len() as f64 * 4.0 / 1e6);
    }
    // reaction rates are 1D and small, so they are only converted to f32 without thinning
    let mut meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(inp.join("rates.json")).unwrap()).unwrap();
    let raw = f64s(&std::fs::read(inp.join("rates.bin")).unwrap());
    meta["dtype"] = "f32".into();
    std::fs::write(out.join("rates.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    write_f32(&out.join("rates.bin"), &raw);
    eprintln!("rates: {:.2} MB", raw.len() as f64 * 4.0 / 1e6);
}
