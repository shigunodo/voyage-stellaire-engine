//! Management of evolutionary phases (pre-main sequence → … → end).
//!
//! `Star::step` only solves one step, so phases are detected here, and phases too short to compute are handled here.
//!
//! | Phase | Entry condition | Notes |
//! |---|---|---|
//! | Pre-main sequence | start | |
//! | Main sequence | nuclear luminosity ≥ 0.99 L (same as MESA's ZAMS) | |
//! | Red giant | central H < 10⁻⁴ | includes subgiants |
//! | Helium flash | L_He > 10 L☉ in a degenerate core (ρc > 10⁵) | not computed; a ZAHB model is rebuilt (see below) |
//! | Core helium burning | central triple-α ε > 100 erg/g/s | includes the horizontal branch and blue loops |
//! | Asymptotic giant branch (AGB) | central He < 10⁻⁴ | |
//! | Carbon burning | L_C > 100 L☉ with central He < 10⁻⁴ | massive stars |
//!
//! End: the first thermal pulse (same as MESA's TP-AGB criterion), loss of the envelope to winds before the thermal pulses (envelope < 0.01 M☉),
//! or central C < 0.02 (end of carbon burning). If Δt stays small and the age stops advancing, the run ends as a failure (stall) (STALL_MODELS).
//!
//! **Helium flash**: ignition in a degenerate He core is a runaway reaching 10¹⁰ L☉ within days,
//! followed by repeated smaller flashes over millions of years. An implicit solver can follow it, but it takes thousands of steps.
//! So once the flash starts, a star with the same total mass, He core mass and composition profile is rebuilt (from a polytrope,
//! relaxing only the structure with the composition held fixed), and evolution continues from quiet helium burning at the center of the core (ZAHB).
//! This is a classic technique, and MESA has relax functions based on the same idea. The duration of the flash (about 1.5 Myr) is added to the age.

use crate::constants::*;
use crate::micro::{self, Micro, NSPEC};
use crate::star::{eval_cell, Params, Star, StepInfo, I_L, I_LND, I_LNT, I_X};

/// Evolutionary phase (also used to color the time ranges in the UI; the number is the "phase" column of the snapshot)
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Phase {
    PreMS = 0,
    MS = 1,
    RGB = 2,
    HeFlash = 3,
    CoreHe = 4,
    AGB = 5,
    CBurn = 6,
}

/// Number of models allowed in the carbon-burning phase. 8 M☉ at Z = 0.014 (off-center ignition → flame moving to the center) ends in about 500 models.
/// 8 M☉ at Z = 0.0001 has a flame that does not advance and went on for thousands of models with 1-year steps
const C_BURN_MAX_MODELS: usize = 1000;
/// Overshoot on the He-burning convective core of stars that went through the flash (exponential; same value as for H-burning cores)
const FLASH_HE_OV_F: f64 = 0.016;
const FLASH_HE_OV_F0: f64 = 0.008;
/// Upper limit of central C below which a non-converging carbon-burning phase may end as CarbonStalled
const C_BURN_STALL_C12: f64 = 0.1;
/// Cutoff in the late part of carbon burning: if both M_CO and M_He changed by less than C_SETTLE_TOL [M☉] over the last C_SETTLE_W models,
/// the rate of central C depletion would not reach 0.02 by the limit, and extending the growth of M_CO up to the limit
/// would not cross the boundary between O-Ne white dwarfs and supernovae (C_SETTLE_MCO_EDGE), the run ends as CarbonStalled.
/// What remains are off-center carbon flames and shell flashes, which barely change the M_CO that decides the fate of the star
/// (on the test grids, the M_CO grown after the cutoff is at most 0.016 M☉, and no star changes its fate)
const C_SETTLE_W: usize = 100;
/// Rebuilding after stripping: if the current wind would blow away the remaining envelope faster than this, the star is rebuilt
/// with the envelope removed except for STRIP_RES_ENV [M☉] [yr]. 20 kyr is about 4% of core He burning for solar-metallicity 30–40 M☉ stars
const STRIP_T_MAX: f64 = 2e4;
/// Mass outside the He core left in the rebuilt star [M☉]. If the first value does not converge, the others are tried in order
const STRIP_RES_ENV: f64 = 0.3;
const STRIP_RES_FALLBACK: [f64; 2] = [0.5, 0.15];
/// The first remaining mass to try. Can be changed with STELLAR_STRIP_RES for experiments
fn strip_res_env() -> f64 {
    std::env::var("STELLAR_STRIP_RES").ok().and_then(|s| s.parse().ok()).unwrap_or(STRIP_RES_ENV)
}
/// Detection of a stalled computation: outside the carbon-burning phase, if STALL_MODELS consecutive steps have Δt < STALL_DT_YR [yr],
/// the run ends as a failure. The steps converge but the age does not advance; in the browser the age would stay frozen up to the 30,000-model limit
/// (a population II 3.5 M☉ star sat at Δt 10⁻⁴ yr for more than 4000 models at the end of the AGB).
/// On grid tracks computed to the end, Δt < 0.01 yr outside carbon burning lasts at most 121 models (end of the AGB of a solar-metallicity 1.1 M☉ star).
/// The carbon-burning phase is cut off separately by C_BURN_MAX_MODELS and CarbonStalled
const STALL_DT_YR: f64 = 1e-2;
const STALL_MODELS: usize = 500;
/// Number of ordinary models computed before trying again when none of the rebuilds converged
const STRIP_RETRY_MODELS: usize = 20;
/// Lower limit of the wind strength at which a rebuild is considered [M☉/yr]
const STRIP_MDOT_MIN: f64 = 1e-4;
/// Upper He core mass [M☉] of stars whose computation ends when they lose the envelope (also used as a reference for the range where winds apply in star.rs)
pub const ENV_LOST_MAX_MHE: f64 = 2.5;
const C_SETTLE_TOL: f64 = 2e-3;
const C_SETTLE_MCO_EDGE: f64 = 1.37;

#[derive(Clone, Debug, PartialEq)]
pub enum End {
    /// First thermal pulse (beyond this, the planetary nebula → white dwarf is drawn in a simplified way)
    ThermalPulse,
    /// Nearly lost the envelope (outside the He core) to winds before the thermal pulses (low-mass stars with He core ≤ 2.5 M☉; on to a white dwarf)
    EnvelopeLost,
    /// Central carbon exhausted (from here to the collapse of the iron core, shown as a table)
    CarbonDepleted,
    /// Approached the edge of the EOS table (logT = 9)
    TableEdge,
    /// Carbon burning stalled: the off-center carbon flame did not advance to the center and Δt shrank to about 1 year
    /// (more than C_BURN_MAX_MODELS since carbon burning started, or M_CO and M_He settled; C_SETTLE_W), or no convergence with central C < 0.1.
    /// The rest of carbon burning lasts years to thousands of years, so from here on it is shown as a table, the same as CarbonDepleted
    CarbonStalled,
}

/// Diagnostics of one model (used for phase detection and snapshots)
#[derive(Clone, Copy, Debug, Default)]
pub struct Diag {
    pub l_h: f64,
    pub l_he: f64,
    pub l_c: f64,
    pub l_nu: f64,
    pub l_nuc: f64,
    /// He core and CO core masses [M☉] (boundaries at X(¹H) < 0.1 and X(⁴He) < 0.1, as in MESA)
    pub m_he: f64,
    pub m_co: f64,
    /// Central triple-α ε [erg/g/s]
    pub eps_he_center: f64,
    /// Whether there is a convective zone driven by He burning between the He core and the CO core (thermal pulse detection)
    pub he_conv_shell: bool,
}

pub fn diagnose(star: &Star, micro: &Micro) -> Diag {
    let n = star.n;
    let mut d = Diag::default();
    let mut eps_he = vec![0.0; n];
    let mut eps_h = vec![0.0; n];
    for k in 0..n {
        let v = &star.v[k];
        let c = eval_cell(micro, v);
        let b = micro.burn(v[I_LNT], v[I_LND], &c.x);
        let dm = star.dm[k];
        d.l_h += (b.eps_pp + b.eps_cno) * dm;
        d.l_he += b.eps_he * dm;
        d.l_c += b.eps_c * dm;
        d.l_nu += c.eps_nu * dm;
        d.l_nuc += b.eps_nuc * dm;
        eps_he[k] = b.eps_he;
        eps_h[k] = b.eps_pp + b.eps_cno;
        if k == n - 1 {
            d.eps_he_center = b.eps_he;
        }
    }
    for x in [&mut d.l_h, &mut d.l_he, &mut d.l_c, &mut d.l_nu, &mut d.l_nuc] {
        *x /= LSUN;
    }
    // core boundary: looking outward from the center, the first face where the condition no longer holds
    let boundary = |f: &dyn Fn(&[f64]) -> bool| -> f64 {
        let mut k = n;
        while k > 0 && f(&star.v[k - 1][I_X..]) {
            k -= 1;
        }
        if k == n { 0.0 } else { star.m_face[k] / MSUN }
    };
    d.m_he = boundary(&|x: &[f64]| x[micro::H1] < 0.1);
    d.m_co = boundary(&|x: &[f64]| x[micro::H1] < 0.1 && x[micro::HE4] < 0.1);
    for k in 1..n {
        let m = star.m_face[k] / MSUN;
        if m > d.m_co && m < d.m_he && star.conv[k] && eps_he[k] > 10.0 && eps_he[k] > eps_h[k] {
            d.he_conv_shell = true;
        }
    }
    d
}

/// Result of one step
pub enum Outcome {
    /// Advanced one ordinary step
    Step(StepInfo),
    /// Skipped the helium flash and restarted from the ZAHB (flash_yr is the number of years added for the flash)
    Flash { flash_yr: f64 },
    /// Skipped the phase in which strong winds strip the envelope quickly, by rebuilding the star without the envelope (strip_yr is the number of years added to the age,
    /// m_lost is the removed mass [M☉])
    Stripped { strip_yr: f64, m_lost: f64 },
    /// The computation ended
    Ended(End),
}

/// Duration of the flash (from the first flash to quiet core He burning; about 1.5 Myr for 1 M☉ in MESA)
const FLASH_YEARS: f64 = 1.5e6;

pub struct Evolution {
    pub star: Star,
    pub phase: Phase,
    pub diag: Diag,
    c_burn_started: bool,
    /// Model number at which carbon burning started
    c_burn_model: usize,
    /// (M_CO, M_He, central C) for each model since entering carbon burning (for the cutoff)
    c_burn_hist: Vec<(f64, f64, f64)>,
    /// Model number from which a rebuild after stripping may be tried again
    strip_retry_model: usize,
    /// Number of consecutive steps with Δt < STALL_DT_YR (stall detection)
    slow_steps: usize,
    pub ended: Option<End>,
}

impl Evolution {
    pub fn new(p: Params, micro: &Micro) -> Result<Self, String> {
        let star = Star::pre_ms_auto(p, 1.5e6, micro)?;
        let diag = diagnose(&star, micro);
        Ok(Self { star, phase: Phase::PreMS, diag, c_burn_started: false, c_burn_model: 0, c_burn_hist: Vec::new(), strip_retry_model: 0, slow_steps: 0, ended: None })
    }

    pub fn step(&mut self, micro: &Micro) -> Result<Outcome, String> {
        if let Some(e) = &self.ended {
            return Ok(Outcome::Ended(e.clone()));
        }
        let age0 = self.star.age;
        let info = match self.star.step(micro) {
            Ok(i) => i,
            // If convergence fails near the end of carbon burning (central C < 0.1), end here. The rest of carbon burning
            // lasts years to hundreds of years and is shown as a table from here on, the same as carbon depletion (10 M☉ at Z = 0.014 stopped
            // at central C 0.04, with off-center carbon burning at 10⁶ L☉ and Δt shrinking to 10⁻⁸ yr)
            Err(e) => {
                let c12c = self.star.center()[I_X + micro::C12];
                if self.c_burn_started && c12c < C_BURN_STALL_C12 {
                    self.ended = Some(End::CarbonStalled);
                    return Ok(Outcome::Ended(End::CarbonStalled));
                }
                return Err(e);
            }
        };
        // stall detection (STALL_MODELS). Δt is measured by the age advance of accepted steps
        let dt_used = (self.star.age - age0) / SECYER;
        if self.phase != Phase::CBurn && dt_used < STALL_DT_YR {
            self.slow_steps += 1;
            if self.slow_steps >= STALL_MODELS {
                return Err(format!(
                    "stalled: {STALL_MODELS} consecutive steps with Δt < {STALL_DT_YR} yr (model {}, dt = {dt_used:.3e} yr)",
                    self.star.model
                ));
            }
        } else {
            self.slow_steps = 0;
        }
        self.diag = diagnose(&self.star, micro);
        let d = self.diag;
        let c = *self.star.center();
        let (xc, yc, c12c) = (c[I_X + micro::H1], c[I_X + micro::HE4], c[I_X + micro::C12]);
        let l = self.star.luminosity_lsun();
        let rho_c = c[I_LND].exp();
        let t_c = c[I_LNT].exp();

        // phase update (never goes back)
        if self.phase == Phase::PreMS && d.l_nuc >= 0.99 * l {
            self.phase = Phase::MS;
        }
        if self.phase <= Phase::MS && xc < 1e-4 {
            self.phase = Phase::RGB;
        }
        if self.phase == Phase::RGB {
            if rho_c > 1e5 && d.l_he > 10.0 {
                // ignition in a degenerate core → helium flash
                self.star = zahb_from(&self.star, micro)?;
                // Only low-mass stars that went through the flash get overshoot at the edge of the He-burning convective core too.
                // Without it, core He burning (horizontal branch / red clump) is about half as long as in MIST (0.8 M☉, Z = 0.0001:
                // 47 → 85 Myr; 1 M☉, Z = 0.014: 69 → 112 Myr). Stars without a flash have it only on the H-burning core,
                // as in the MESA reference runs (adding it to the He core made core He burning of 5 M☉ 40% longer than in MESA)
                self.star.p.ov_he_core = true;
                if self.star.p.ov_f <= 0.0 {
                    self.star.p.ov_f = FLASH_HE_OV_F;
                    self.star.p.ov_f0 = FLASH_HE_OV_F0;
                }
                self.star.age += FLASH_YEARS * SECYER;
                self.diag = diagnose(&self.star, micro);
                self.phase = Phase::CoreHe;
                self.slow_steps = 0;
                return Ok(Outcome::Flash { flash_yr: FLASH_YEARS });
            }
            if d.eps_he_center > 100.0 {
                self.phase = Phase::CoreHe;
            }
        }
        if self.phase == Phase::CoreHe && yc < 1e-4 {
            self.phase = Phase::AGB;
        }
        if self.phase >= Phase::AGB {
            if d.l_c > 100.0 {
                if !self.c_burn_started {
                    self.c_burn_model = self.star.model;
                }
                self.c_burn_started = true;
                self.phase = Phase::CBurn;
            }
            if self.phase == Phase::AGB && d.m_he - d.m_co <= 0.1 && d.he_conv_shell {
                self.ended = Some(End::ThermalPulse);
            }
            // Massive stars (He core > ENV_LOST_MAX_MHE) do not end when they lose the envelope; they continue as He stars (Wolf–Rayet stars)
            // until carbon depletion. Same value as the boundary of "the end of massive stars" in the UI
            if self.star.m_total / MSUN - d.m_he < 0.01 && d.m_he <= ENV_LOST_MAX_MHE {
                self.ended = Some(End::EnvelopeLost);
            }
            // central C can remain at 1–2% after convective core burning (8 M☉ moved on to shell burning at 0.015)
            if self.c_burn_started && c12c < 0.02 {
                self.ended = Some(End::CarbonDepleted);
            } else if self.c_burn_started && self.star.model > self.c_burn_model + C_BURN_MAX_MODELS {
                self.ended = Some(End::CarbonStalled);
            } else if self.c_burn_started {
                self.c_burn_hist.push((d.m_co, d.m_he, c12c));
                if self.c_burn_settled() {
                    self.ended = Some(End::CarbonStalled);
                }
            }
        }
        if t_c.log10() > 8.98 {
            self.ended = Some(End::TableEdge);
        }
        if let Some(e) = &self.ended {
            return Ok(Outcome::Ended(e.clone()));
        }
        if self.star.model >= self.strip_retry_model {
            if let Some(t) = self.strip_time(d.m_he) {
                // If a rebuild does not converge, try a different amount of remaining envelope. If none works, continue ordinary computation
                // for STRIP_RETRY_MODELS models and try again (a solar-metallicity 25 M☉ star did not converge with 0.3 M☉)
                let first = strip_res_env();
                let tries = std::iter::once(first).chain(STRIP_RES_FALLBACK.into_iter().filter(|&r| r != first));
                for res in tries {
                    let m_new = d.m_he + res;
                    match strip_to(&self.star, m_new, micro) {
                        Ok(mut s) => {
                            if s.p.wr_deep_bc {
                                s.set_deep_boundary(micro, deep_bc_logt());
                            }
                            let m_lost = self.star.m_total / MSUN - m_new;
                            s.age = self.star.age + t * SECYER;
                            s.model = self.star.model + 1;
                            self.star = s;
                            self.diag = diagnose(&self.star, micro);
                            self.slow_steps = 0;
                            return Ok(Outcome::Stripped { strip_yr: t, m_lost });
                        }
                        Err(e) => {
                            if std::env::var("STELLAR_ZAHBDEBUG").is_ok() {
                                eprintln!("rebuild after stripping (remaining envelope {res} M☉) failed: {e}");
                            }
                        }
                    }
                }
                self.strip_retry_model = self.star.model + STRIP_RETRY_MODELS;
            }
        }
        Ok(Outcome::Step(info))
    }

    /// Time [yr] until strong winds strip the envelope completely. Returned only when the rebuild condition (STRIP_T_MAX) holds.
    /// For the high-L/M wind (Ṁ ∝ M^−3.99, constant luminosity), ∫ dM / Ṁ = (M₀^4.99 − M₁^4.99) / (4.99 Ṁ₀ M₀^3.99).
    /// For other winds, M_env / Ṁ
    fn strip_time(&self, m_he: f64) -> Option<f64> {
        let s = &self.star;
        if !s.p.rsg_superwind || self.phase < Phase::CoreHe {
            return None;
        }
        let m0 = s.m_total / MSUN;
        // Stars in which the high-L/M wind has started to act (below 6000 K) are estimated with the unweighted rate. While the weight was small,
        // the envelope became thermally unsettled during the yellow supergiant phase and did not converge (solar-metallicity 35 M☉, 5600 K)
        let mdot = if s.teff() < crate::winds::RSG_T_OFF_PUB {
            s.mdot.max(crate::winds::rsg_high_lm_full(s.luminosity_lsun(), m0))
        } else {
            s.mdot
        };
        if mdot < STRIP_MDOT_MIN {
            return None;
        }
        let m1 = m_he + strip_res_env();
        if m0 - m1 < 0.1 {
            return None;
        }
        let t_lin = (m0 - m1) / mdot;
        let t_sw = (m0.powf(4.99) - m1.powf(4.99)) / (4.99 * mdot * m0.powf(3.99));
        let t = t_lin.min(t_sw);
        (t < STRIP_T_MAX).then_some(t)
    }
}

/// Remove the envelope and rebuild a star of total mass m_new [M☉].
/// A star carrying the composition of the original star at mass coordinates m < m_new is built with the same procedure as the ZAHB rebuild (`zahb_from`):
/// initial model with uniform composition → composition moved gradually to the target → relaxation to thermal equilibrium with the composition held fixed.
/// The stripping time (thousands of years) is short compared with the rest of core He burning, so the evolution of the core in that time is ignored
pub fn strip_to(pre: &Star, m_new: f64, micro: &Micro) -> Result<Star, String> {
    let n0 = pre.n;
    let comp_at = |m: f64| -> [f64; NSPEC] {
        let j = pre.m_face[..n0].partition_point(|&x| x >= m);
        let k = j.saturating_sub(1).min(n0 - 1);
        std::array::from_fn(|i| pre.v[k][I_X + i])
    };
    let debug = std::env::var("STELLAR_ZAHBDEBUG").is_ok();
    let p = Params { mass_msun: m_new, ..pre.p };
    let mut s = Star::pre_ms_auto(p, 1.5e6, micro).map_err(|e| format!("rebuild after stripping: {e}"))?;
    let x_env = comp_at(m_new * MSUN * (1.0 - 1e-9));
    let set_comp = |s: &mut Star, w: f64| {
        for k in 0..s.n {
            let m = s.m_face[k] - 0.5 * s.dm[k];
            let xt = comp_at(m);
            for i in 0..NSPEC {
                let x = x_env[i] + w * (xt[i] - x_env[i]);
                s.v[k][I_X + i] = x;
                s.v_old[k][I_X + i] = x;
            }
        }
        s.reset_old(micro);
    };
    set_comp(&mut s, 0.0);
    for _ in 0..5 {
        s.step(micro).map_err(|e| format!("initialization of the rebuild after stripping: {e}"))?;
    }
    s.freeze_comp = true;
    let mut w = 0.0;
    let mut dw: f64 = 0.05;
    // If the step becomes too small, let the structure settle for a few steps at that composition and restore the step (up to RESCUES times; same as pre_ms_auto).
    // A solar-metallicity 25 M☉ star did not converge at 87% of the composition even with reduced steps
    const RESCUES: usize = 8;
    let mut rescues = 0;
    while w < 1.0 {
        let backup = s.clone();
        let wn = (w + dw).min(1.0);
        set_comp(&mut s, wn);
        if s.try_step(micro).is_some() {
            w = wn;
            dw = (dw * 1.5).min(0.1);
            if debug {
                eprintln!("STRIP composition {w:.3}  logTc {:.3}  n {}", s.center()[I_LNT] / std::f64::consts::LN_10, s.n);
            }
        } else {
            s = backup;
            dw *= 0.5;
            if dw < 1e-3 {
                if rescues >= RESCUES {
                    return Err(format!("rebuild after stripping: no convergence after moving the composition {:.0}% of the way", 100.0 * w));
                }
                rescues += 1;
                for _ in 0..5 {
                    s.step(micro).map_err(|e| format!("relaxation during the rebuild after stripping: {e}"))?;
                }
                dw = 0.02;
            }
        }
    }
    // relax with the composition held fixed until the luminosity is almost entirely nuclear and the changes of L and L_nuc settle
    let (mut prev_ln, mut prev_l) = (0.0, 0.0);
    let mut settled = false;
    for it in 0..3000 {
        s.step(micro).map_err(|e| format!("relaxation of the rebuild after stripping: {e}"))?;
        let d = diagnose(&s, micro);
        let l = s.luminosity_lsun();
        if debug {
            let c = s.center();
            eprintln!(
                "STRIP {it}: logTc {:.3} logRhoc {:.3} logL {:.3} logTeff {:.3} L_H {:.3e} L_He {:.3e} Lnuc/L {:.3} n {}",
                c[I_LNT] / std::f64::consts::LN_10,
                c[I_LND] / std::f64::consts::LN_10,
                l.log10(),
                s.teff().log10(),
                d.l_h,
                d.l_he,
                d.l_nuc / l,
                s.n
            );
        }
        if (d.l_nuc / l - 1.0).abs() < 0.02
            && ((d.l_nuc - prev_ln) / d.l_nuc).abs() < 5e-3
            && ((l - prev_l) / l).abs() < 5e-3
        {
            settled = true;
            break;
        }
        prev_ln = d.l_nuc;
        prev_l = l;
    }
    if !settled {
        return Err("rebuild after stripping: does not settle into thermal equilibrium".into());
    }
    s.freeze_comp = false;
    s.dt = s.dt.min(1e2 * SECYER);
    Ok(s)
}

impl Evolution {
    /// Whether, late in carbon burning, the quantities that decide the fate of the star have settled (see C_SETTLE_W)
    fn c_burn_settled(&self) -> bool {
        let h = &self.c_burn_hist;
        let i = h.len();
        if i <= C_SETTLE_W {
            return false;
        }
        let (a, b) = (h[i - 1 - C_SETTLE_W], h[i - 1]);
        if (b.0 - a.0).abs() >= C_SETTLE_TOL || (b.1 - a.1).abs() >= C_SETTLE_TOL {
            return false;
        }
        let left = C_BURN_MAX_MODELS.saturating_sub(i) as f64;
        let w = C_SETTLE_W as f64;
        let c_rate = (a.2 - b.2) / w;
        if c_rate > 0.0 && (b.2 - 0.02) / c_rate < left {
            return false; // central carbon is expected to run out before the limit
        }
        // There is no safeguard against stopping near the boundary (M_CO ≈ 1.37 M☉): stopping in an interval where Δt shrank to 0.1–1 yr
        // gives an M_CO 0.02–0.03 M☉ too small, but the app decides the fate of stars near the boundary from their initial mass
        let proj = b.0 + (b.0 - a.0) / w * left;
        (b.0 - C_SETTLE_MCO_EDGE) * (proj - C_SETTLE_MCO_EDGE) > 0.0
    }
}

/// From the model just before the helium flash, build a ZAHB model with the same total mass and composition profile.
///
/// 1. Build a new star from an n = 1.5 polytrope and give each zone the composition at the same mass coordinate in the original model.
/// 2. Advance time with the composition held fixed (no burning, no mixing) and relax only the structure. The He core contracts and
///    heats up under gravity, and He ignites non-degenerately at 10⁸ K (a 0.45 M☉ He core is a mass that can ignite as a He star without degeneracy).
/// 3. Once the luminosity of central He burning settles (thermal equilibrium), release the composition and return.
pub fn zahb_from(pre: &Star, micro: &Micro) -> Result<Star, String> {
    // look up the composition of the original model as a function of mass coordinate (zone-center mass → composition)
    let n0 = pre.n;
    // use the composition of the original zone containing mass coordinate m as is (no interpolation: the H-burning shell on the RGB is thin,
    // about 10⁻⁴ M☉ in mass, and interpolation would smear it)
    let comp_at = |m: f64| -> [f64; NSPEC] {
        // zone k is (m_face[k+1], m_face[k]]; m_face decreases from the surface to the center
        let j = pre.m_face[..n0].partition_point(|&x| x >= m);
        let k = j.saturating_sub(1).min(n0 - 1);
        std::array::from_fn(|i| pre.v[k][I_X + i])
    };
    let p = Params { mass_msun: pre.m_total / MSUN, ..pre.p };
    let debug = std::env::var("STELLAR_ZAHBDEBUG").is_ok();
    // (1) build and converge a pre-main-sequence model with the same uniform composition as the envelope (the usual initial model)
    let mut s = Star::pre_ms(p, 1.5e6);
    let x_env: [f64; NSPEC] = std::array::from_fn(|i| pre.v[0][I_X + i]);
    let set_comp = |s: &mut Star, w: f64| {
        for k in 0..s.n {
            let m = s.m_face[k] - 0.5 * s.dm[k];
            let xt = comp_at(m);
            for i in 0..NSPEC {
                let x = x_env[i] + w * (xt[i] - x_env[i]);
                s.v[k][I_X + i] = x;
                s.v_old[k][I_X + i] = x;
            }
        }
        // the composition changed, so also rebuild the previous internal energy used by the energy equation
        s.reset_old(micro);
    };
    set_comp(&mut s, 0.0);
    for _ in 0..5 {
        s.step(micro).map_err(|e| format!("initialization of the ZAHB model: {e}"))?;
    }
    s.freeze_comp = true;
    // (2) move the composition gradually to the target (profile of the original model); on failure, go back and halve the step (MESA's relax_composition)
    let mut w = 0.0;
    let mut dw: f64 = 0.05;
    while w < 1.0 {
        let backup = s.clone();
        let wn = (w + dw).min(1.0);
        set_comp(&mut s, wn);
        if s.try_step(micro).is_some() {
            w = wn;
            dw = (dw * 1.5).min(0.1);
            if debug {
                eprintln!("ZAHB composition {w:.3}  logTc {:.3}  n {}", s.center()[I_LNT] / std::f64::consts::LN_10, s.n);
            }
        } else {
            s = backup;
            dw *= 0.5;
            if dw < 1e-3 {
                return Err(format!("ZAHB model: no convergence after moving the composition {:.0}% of the way", 100.0 * w));
            }
        }
    }
    // (3) relax the structure with the composition held fixed (until the He core contracts and heats up, and He ignites and settles)
    let (mut prev_lhe, mut prev_l) = (0.0, 0.0);
    for it in 0..3000 {
        s.step(micro).map_err(|e| format!("relaxation of the ZAHB model: {e}"))?;
        let d = diagnose(&s, micro);
        let c = s.center();
        let l = s.luminosity_lsun();
        if debug {
            eprintln!(
                "ZAHB {it}: age {:.3e} logTc {:.3} logRhoc {:.3} L {:.2} L_H {:.2} L_He {:.3} Lnuc/L {:.3} n {}",
                s.age / SECYER,
                c[I_LNT] / std::f64::consts::LN_10,
                c[I_LND] / std::f64::consts::LN_10,
                l,
                d.l_h,
                d.l_he,
                d.l_nuc / l,
                s.n
            );
        }
        // He burning has started, the luminosity is almost entirely nuclear, and L and L_He change by less than 0.5% per step
        if d.l_he > 1.0
            && (d.l_nuc / l - 1.0).abs() < 0.02
            && ((d.l_he - prev_lhe) / d.l_he).abs() < 5e-3
            && ((l - prev_l) / l).abs() < 5e-3
        {
            break;
        }
        prev_lhe = d.l_he;
        prev_l = l;
    }
    let _ = I_L;
    // (4) release the composition and advance for a while within the duration of the flash. In equilibrium with fixed composition,
    //     the H left at the base of the shell keeps burning at high temperature (L_H ≈ 160 L☉, logL ≈ 2.25 for 1 M☉). Once released, that H
    //     burns out in about 200 kyr and the luminosity settles to that of the red clump (logL ≈ 1.7). In real stars this happens
    //     during the flash, so it is not displayed
    s.freeze_comp = false;
    s.dt = s.dt.min(1e2 * SECYER);
    let t0 = s.age;
    let mut prev_l = s.luminosity_lsun();
    loop {
        s.step(micro).map_err(|e| format!("settling of the ZAHB model: {e}"))?;
        let l = s.luminosity_lsun();
        let el = (s.age - t0) / SECYER;
        if debug {
            let d = diagnose(&s, micro);
            eprintln!("ZAHB released {el:.3e} yr: L {l:.2} L_H {:.2} L_He {:.2} Yc {:.4}", d.l_h, d.l_he, s.center()[I_X + micro::HE4]);
        }
        if el > 1e6 || (el > 2e5 && ((l - prev_l) / l).abs() < 2e-3) {
            break;
        }
        prev_l = l;
    }
    s.age = pre.age;
    s.model = pre.model + 1;
    s.dt = s.dt.min(1e4 * SECYER);
    Ok(s)
}

/// Temperature log T_b of the deep outer boundary of stripped stars. Placed deeper than the iron opacity bump (log T ≈ 5.2–5.4) and
/// the radiative layer below it where the density of the inflated envelope is hard to determine (~5.6). Can be changed with STELLAR_DEEP_BC_LOGT for experiments
pub const DEEP_BC_LOGT: f64 = 5.7;
fn deep_bc_logt() -> f64 {
    std::env::var("STELLAR_DEEP_BC_LOGT").ok().and_then(|s| s.parse().ok()).unwrap_or(DEEP_BC_LOGT)
}
