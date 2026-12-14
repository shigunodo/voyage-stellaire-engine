//! End-to-end tests: build a pre-main-sequence model and evolve it to the zero-age main sequence (ZAMS)
//! with the real microphysics tables, then check the result against well-known values.
//!
//! The tables are looked up in the environment variable STELLAR_TABLES (solar-like composition only), then in
//! data/tables and data/tables_z0001 of the repository. If they are missing, the tests are skipped.

use std::path::{Path, PathBuf};

use stellar_core::evolve::{Evolution, Outcome, Phase};
use stellar_core::micro::Micro;
use stellar_core::snapshot::{self, PROFILE_FIELDS, SCALAR_FIELDS};
use stellar_core::star::Params;

fn tables(dir: &str) -> Option<Micro> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dirs: Vec<PathBuf> = Vec::new();
    if dir == "tables" {
        if let Ok(d) = std::env::var("STELLAR_TABLES") {
            dirs.push(d.into());
        }
    }
    dirs.push(root.join("data").join(dir));
    let micro = dirs.iter().find_map(|d| Micro::load_dir(d).ok());
    if micro.is_none() {
        eprintln!("data/{dir} not found: test skipped");
    }
    micro
}

/// Evolve until the star enters the main sequence (nuclear luminosity ≥ 0.99 L) and return it.
fn evolve_to_zams(p: Params, micro: &Micro) -> Evolution {
    let mut ev = Evolution::new(p, micro).expect("initial model");
    assert_eq!(ev.phase, Phase::PreMS);
    for _ in 0..3000 {
        match ev.step(micro).expect("step") {
            Outcome::Step(_) => {}
            other => panic!("unexpected outcome before the ZAMS: {:?}", std::mem::discriminant(&other)),
        }
        if ev.phase == Phase::MS {
            return ev;
        }
    }
    panic!("did not reach the ZAMS within 3000 models (age {:.3e} yr)", ev.star.age / stellar_core::constants::SECYER);
}

/// The Sun at the ZAMS: L ≈ 0.7 L☉ and Teff ≈ 5600–5700 K, reached after a few tens of Myr of pre-main-sequence contraction.
#[test]
fn sun_reaches_zams() {
    let Some(micro) = tables("tables") else { return };
    let ev = evolve_to_zams(Params::new(1.0, 0.014), &micro);
    let s = &ev.star;
    let log_l = s.luminosity_lsun().log10();
    let teff = s.teff();
    let age_myr = s.age / stellar_core::constants::SECYER / 1e6;
    eprintln!("1 Msun ZAMS: model {}, age {age_myr:.1} Myr, log L {log_l:.3}, Teff {teff:.0} K", s.model);
    assert!((-0.3..0.0).contains(&log_l), "log L = {log_l}");
    assert!((5300.0..6000.0).contains(&teff), "Teff = {teff}");
    assert!((10.0..100.0).contains(&age_myr), "age = {age_myr} Myr");
    // central hydrogen has barely been touched yet
    let xc = s.center()[stellar_core::star::I_X + stellar_core::micro::H1];
    assert!(xc > 0.69, "Xc = {xc}");
}

/// A 5 M☉ star (with overshoot, as used from 1.2 M☉ up) is much brighter and hotter at the ZAMS: log L ≈ 2.8, Teff ≈ 17 kK.
#[test]
fn five_msun_reaches_zams() {
    let Some(micro) = tables("tables") else { return };
    let mut p = Params::new(5.0, 0.014);
    p.ov_f = 0.016;
    p.ov_f0 = 0.008;
    let ev = evolve_to_zams(p, &micro);
    let log_l = ev.star.luminosity_lsun().log10();
    let teff = ev.star.teff();
    eprintln!("5 Msun ZAMS: model {}, log L {log_l:.3}, Teff {teff:.0} K", ev.star.model);
    assert!((2.6..3.0).contains(&log_l), "log L = {log_l}");
    assert!((15000.0..20000.0).contains(&teff), "Teff = {teff}");
}

/// A metal-poor (population II) star is hotter and brighter at the ZAMS than a solar-metallicity star of the same mass,
/// because the opacity is lower.
#[test]
fn metal_poor_star_is_hotter() {
    let (Some(solar), Some(poor)) = (tables("tables"), tables("tables_z0001")) else { return };
    let a = evolve_to_zams(Params::new(0.8, 0.014), &solar);
    let b = evolve_to_zams(Params::new(0.8, 0.0001), &poor);
    let (ta, tb) = (a.star.teff(), b.star.teff());
    let (la, lb) = (a.star.luminosity_lsun().log10(), b.star.luminosity_lsun().log10());
    eprintln!("0.8 Msun ZAMS: Z=0.014 Teff {ta:.0} K log L {la:.3}; Z=0.0001 Teff {tb:.0} K log L {lb:.3}");
    assert!(tb > ta + 500.0, "Teff {ta} vs {tb}");
    assert!(lb > la + 0.2, "log L {la} vs {lb}");
}

/// The snapshot handed to the UI has the documented layout.
#[test]
fn snapshot_layout() {
    let Some(micro) = tables("tables") else { return };
    let ev = Evolution::new(Params::new(1.0, 0.014), &micro).expect("initial model");
    let sn = snapshot::take(&ev.star, &micro, 0, 0, ev.phase, &ev.diag);
    assert_eq!(sn.scalars.len(), SCALAR_FIELDS.len());
    assert_eq!(sn.profile.len(), PROFILE_FIELDS.len() * sn.n);
    assert!(sn.scalars.iter().all(|v| v.is_finite() || v.is_nan()));
    // zones run from the center to the surface: the mass coordinate increases and ends at the total mass
    // (non-decreasing in f32, since the outermost zones are as thin as 10⁻¹² M)
    let im = PROFILE_FIELDS.iter().position(|f| *f == "m").unwrap();
    let m = &sn.profile[im * sn.n..(im + 1) * sn.n];
    assert!(m.windows(2).all(|w| w[1] >= w[0]), "mass coordinate is not increasing");
    assert!(m[sn.n / 2] > m[0] && m[sn.n - 1] > m[sn.n / 2]);
    let total = sn.scalars[SCALAR_FIELDS.iter().position(|f| *f == "mass").unwrap()];
    assert!((m[sn.n - 1] as f64 - total).abs() < 0.01 * total, "m_surface = {}, M = {total}", m[sn.n - 1]);
}
