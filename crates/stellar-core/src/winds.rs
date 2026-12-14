//! Mass loss (stellar winds). The formulas of MESA's winds.f90, in the same combination as MIST (Choi et al. 2016).
//!
//! - Cool (Teff ≤ 8000 K): Reimers for red giants (η is `Params::reimers_eta`; default 0.1 for Z ≥ 0.001 and 0.3 for population II), Blöcker (η = 0.2) after central He exhaustion (AGB).
//!   Red supergiants brighter than the AGB limit stay with Reimers. For red supergiants with log L > 4.6, the larger of that and the high-L/M wind of Vink & Sabhahit 2023
//! - Hot (Teff ≥ 12000 K): Dutch (Vink et al. 2001 above 10⁴ K, Nugis & Lamers 2000 if surface H < 0.4 (with the surface Z),
//!   de Jager et al. 1988 below 10⁴ K)
//!   With `wr_sv20` (enabled by --superwind of the CLI), the wind moves smoothly in log from Vink to Sander & Vink 2020 as surface X goes 0.7 → 0.4, and Nugis & Lamers is not used
//! - In between, the two are blended linearly

/// Stellar quantities used for the winds (solar units)
#[derive(Clone, Copy, Debug)]
pub struct WindInput {
    pub l: f64,
    pub r: f64,
    pub m: f64,
    pub teff: f64,
    pub x_surf: f64,
    pub y_surf: f64,
    /// Metallicity (the initial Z as a proxy for the iron group, same as MESA's Zbase)
    pub z: f64,
    pub center_h1: f64,
    pub center_he4: f64,
    /// Reimers η (red giant winds; determines the shape of the population II horizontal branch)
    pub reimers_eta: f64,
    /// Whether to use the high-L/M wind of luminous red supergiants (`rsg_high_lm`)
    pub rsg_superwind: bool,
    /// Use Sander & Vink 2020 instead of Nugis & Lamers 2000 for WR stars (surface X < 0.4) (`sander_vink`)
    pub wr_sv20: bool,
}

const COOL_FULL_ON_T: f64 = 8000.0;
const HOT_FULL_ON_T: f64 = 12000.0;
const BLOCKER_ETA: f64 = 0.2;
const RGB_TO_AGB: f64 = 1e-4;
/// Reference Z of the Vink formula (same as MESA's winds.f90)
const Z_SOLAR_VINK: f64 = 0.019;

/// Default Reimers η. Solar-like composition uses 0.1, as MIST.
/// Population II (Z < 0.001) uses 0.3: a 0.8 M☉ star with Z = 0.0001 then reaches the ZAHB at log Teff ≈ 4.0, matching the blue horizontal branches of globular clusters (M92 etc.).
/// The cluster grid varies η = 0.1–0.5 from star to star to spread the horizontal branch.
pub fn default_reimers_eta(z: f64) -> f64 {
    if z < 0.001 { 0.3 } else { 0.1 }
}

/// Mass-loss rate [M☉/yr] (positive)
/// Upper luminosity limit for using the AGB wind (Blöcker) [L☉]
const AGB_L_MAX: f64 = 5e4;

pub fn mdot(w: &WindInput) -> f64 {
    let base = 4e-13 * w.l * w.r / w.m; // Reimers (η = 1)
    let cool = if w.teff <= HOT_FULL_ON_T {
        if w.center_h1 < 0.01 && w.center_he4 < RGB_TO_AGB && w.l > AGB_L_MAX {
            // Even after central He exhaustion, stars brighter than the AGB limit (5×10⁴ L☉, which corresponds to
            // M_c = 1.38 M☉ by the core mass-luminosity relation) are red supergiants. The Blöcker formula (∝ L^2.7 M^−2.1) would give
            // 10⁻²·⁶ M☉/yr at 20 M☉ and strip the envelope within a few thousand years (the MESA reference run has 10⁻⁶·⁶).
            // Use Reimers as during central He burning, taking the larger of it and the high-L/M wind below (de Jager was used before;
            // de Jager overestimates the lifetime mass loss of red supergiants by up to 20–30 times: Beasor et al. 2020, Decin et al. 2024)
            base * w.reimers_eta
        } else if w.center_h1 < 0.01 && w.center_he4 < RGB_TO_AGB {
            base * BLOCKER_ETA * 4.83e-9 * w.m.powf(-2.1) * w.l.powf(2.7)
        } else {
            base * w.reimers_eta
        }
    } else {
        0.0
    };
    let cool = cool.max(rsg_high_lm(w));
    let hot = if w.teff >= COOL_FULL_ON_T { dutch(w) } else { 0.0 };
    let v = if w.teff >= HOT_FULL_ON_T {
        hot
    } else if w.teff <= COOL_FULL_ON_T {
        cool
    } else {
        let beta = ((HOT_FULL_ON_T - w.teff) / (HOT_FULL_ON_T - COOL_FULL_ON_T)).min(1.0);
        (1.0 - beta) * hot + beta * cool
    };
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

/// Strong L/M-dependent wind of luminous red supergiants (Vink & Sabhahit 2023, A&A 678, L3, eq. 2:
/// log Ṁ = −24 + 4.77 log L − 3.99 log M). Losing mass at constant luminosity raises L/M and strengthens it further.
/// It produces the observed upper luminosity limit of red supergiants (log L ≈ 5.5, Davies et al. 2018) and the path of massive stars to Wolf–Rayet stars
/// (McKeown et al. 2026 find the hydrogen envelope stripped above 20 M☉ at LMC composition).
/// Stars fainter than the paper's boundary (log L = 4.6) and the low-L/M branch (eq. 1 of the same paper; about 100 times Beasor et al. 2020 at 10 M☉) are not used,
/// and the larger of this and the current cool wind (Reimers etc.) is taken. Full strength below RSG_T_FULL, fading linearly up to RSG_T_OFF
/// (the paper treats stars below 4000 K, and McKeown et al. those below 5000 K, as red supergiants).
fn rsg_high_lm(w: &WindInput) -> f64 {
    if !w.rsg_superwind || w.teff >= RSG_T_OFF || w.l <= RSG_L_KINK {
        return 0.0;
    }
    let f = ((RSG_T_OFF - w.teff) / (RSG_T_OFF - RSG_T_FULL)).clamp(0.0, 1.0);
    f * 10f64.powf(-24.0 + 4.77 * w.l.log10() - 3.99 * w.m.log10())
}
/// The high-L/M wind without the temperature weight [M☉/yr] (L [L☉], M [M☉]). 0 below the boundary (log L = 4.6).
/// Used to estimate how a star whose weight is still small in the yellow supergiant region will be stripped once it becomes a red supergiant (strip_time in evolve.rs)
pub fn rsg_high_lm_full(l: f64, m: f64) -> f64 {
    if l <= RSG_L_KINK {
        return 0.0;
    }
    10f64.powf(-24.0 + 4.77 * l.log10() - 3.99 * m.log10())
}
pub const RSG_T_OFF_PUB: f64 = RSG_T_OFF;
const RSG_L_KINK: f64 = 39810.7; // 10^4.6 L☉
const RSG_T_FULL: f64 = 5000.0;
const RSG_T_OFF: f64 = 6000.0;

/// Surface X at which blending in Sander & Vink starts (no effect on main-sequence stars with initial X ≈ 0.7)
const SV20_X_HI: f64 = 0.7;

fn dutch(w: &WindInput) -> f64 {
    let (t_low, t_high) = (10000.0, 11000.0);
    let low = || 10f64.powf(1.769 * w.l.log10() - 1.676 * w.teff.log10() - 8.158); // de Jager
    let high = || {
        if w.wr_sv20 && w.x_surf < SV20_X_HI {
            // for surface X between SV20_X_HI and 0.4 (partly stripped H-rich stars), blend Vink and Sander & Vink smoothly in log
            // (instead of an abrupt switch to Nugis & Lamers at X = 0.4)
            let a = ((SV20_X_HI - w.x_surf) / (SV20_X_HI - 0.4)).clamp(0.0, 1.0);
            if a >= 1.0 {
                sander_vink(w)
            } else {
                10f64.powf((1.0 - a) * vink(w).log10() + a * sander_vink(w).max(1e-30).log10())
            }
        } else if w.x_surf < 0.4 {
            // Nugis & Lamers. Z is the surface metal fraction (as in the original; C and O increase in WC stars)
            let z_s = (1.0 - w.x_surf - w.y_surf).max(w.z);
            1e-11 * w.l.powf(1.29) * w.y_surf.max(0.0).powf(1.7) * z_s.sqrt()
        } else {
            vink(w)
        }
    };
    if w.teff <= t_low {
        low()
    } else if w.teff >= t_high {
        high()
    } else {
        let a = (w.teff - t_low) / (t_high - t_low);
        (1.0 - a) * low() + a * high()
    }
}

/// Winds of He stars and WR stars (Sander & Vink 2020, MNRAS 499, 873, eqs. 28–32; checked against the PDF of arXiv:2009.01849):
/// log Ṁ = a log[−log(1 − Γe)] − log 2 · (Γe,b/Γe)^c + log Ṁ_off, a = 2.932,
/// Γe,b = −0.324 log(Z/Z☉) + 0.244, log Ṁ_off = 0.23 log(Z/Z☉) − 2.61, c = −0.44 log(Z/Z☉) + 9.15.
/// Γe = 10^−4.51 q_ion (L/L☉)/(M/M☉) (eq. 4). q_ion is the number of free electrons per atomic mass unit, (1 + X)/2 for full ionization
/// (q_ion ≈ 0.5 in the original models with X = 0). Z☉ = 0.014 (X_He = 1 − 0.014 Z/Z☉ in Table 1). Z is the initial Z as a proxy for the iron group.
/// The original models are H-free with 10–500 M☉ and T★ = 141 kK. For Γe ≪ Γe,b the WR-type wind breaks down and weakens sharply (the original calls more than an order of magnitude below "uncertain")
pub fn sander_vink(w: &WindInput) -> f64 {
    let lz = (w.z / 0.014).log10();
    let gamma_e = 10f64.powf(-4.51) * 0.5 * (1.0 + w.x_surf.max(0.0)) * w.l / w.m;
    if !(gamma_e > 0.0) {
        return 0.0;
    }
    let gamma_e = gamma_e.min(0.999);
    let (a, gb, d, c) = (2.932, -0.324 * lz + 0.244, 0.23 * lz - 2.61, -0.44 * lz + 9.15);
    let lg = a * (-(1.0 - gamma_e).log10()).log10() - 2f64.log10() * (gb / gamma_e).powf(c) + d;
    10f64.powf(lg)
}

fn vink(w: &WindInput) -> f64 {
    let zr = w.z / Z_SOLAR_VINK;
    let t = w.teff;
    let alfa = if t > 27500.0 {
        1.0
    } else if t < 22500.0 {
        0.0
    } else {
        let tj = 1e3 * (61.2 + 2.59 * (-13.636 + 0.889 * zr.log10()));
        let dt = 100.0;
        if t > tj + dt {
            1.0
        } else if t < tj - dt {
            0.0
        } else {
            0.5 * (t - (tj - dt)) / dt
        }
    };
    let w1 = if alfa > 0.0 {
        let v = 2.6 * zr.powf(0.13);
        10f64.powf(
            -6.697 + 2.194 * (w.l / 1e5).log10() - 1.313 * (w.m / 30.0).log10() - 1.226 * (v / 2.0).log10()
                + 0.933 * (t / 4e4).log10()
                - 10.92 * (t / 4e4).log10().powi(2)
                + 0.85 * zr.log10(),
        )
    } else {
        0.0
    };
    let w2 = if alfa < 1.0 {
        let v = 1.3 * zr.powf(0.13);
        10f64.powf(
            -6.688 + 2.210 * (w.l / 1e5).log10() - 1.339 * (w.m / 30.0).log10() - 1.601 * (v / 2.0).log10()
                + 1.07 * (t / 2e4).log10()
                + 0.85 * zr.log10(),
        )
    } else {
        0.0
    };
    alfa * w1 + (1.0 - alfa) * w2
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typical_rates() {
        // near the solar RGB tip: L = 2500, R = 170, M = 0.9 → about 2×10⁻⁸ M☉/yr with Reimers η=0.1
        let rgb = WindInput { l: 2500.0, r: 170.0, m: 0.9, teff: 3200.0, x_surf: 0.7, y_surf: 0.29, z: 0.014, center_h1: 0.0, center_he4: 0.98, reimers_eta: 0.1, rsg_superwind: false, wr_sv20: false };
        let v = mdot(&rgb);
        assert!((1e-8..1e-7).contains(&v), "RGB {v}");
        // 20 M☉ main sequence (Teff 33 kK, L 5×10⁴): 10⁻⁷–10⁻⁶ M☉/yr with Vink
        let ms = WindInput { l: 5e4, r: 7.0, m: 20.0, teff: 33000.0, x_surf: 0.7, y_surf: 0.29, z: 0.014, center_h1: 0.5, center_he4: 0.5, reimers_eta: 0.1, rsg_superwind: true, wr_sv20: false };
        let v = mdot(&ms);
        assert!((1e-8..3e-6).contains(&v), "Vink {v}");
    }

    #[test]
    fn rsg_high_lm_wind() {
        // 20 M☉ red supergiant (log L = 5.15, M = 19, 3600 K): 10^−4.53 M☉/yr by eq. 2 of Vink & Sabhahit 2023
        let rsg = WindInput { l: 10f64.powf(5.15), r: 1100.0, m: 19.0, teff: 3600.0, x_surf: 0.7, y_surf: 0.29, z: 0.014, center_h1: 0.0, center_he4: 0.5, reimers_eta: 0.1, rsg_superwind: true, wr_sv20: false };
        let v = mdot(&rsg).log10();
        assert!((v + 4.53).abs() < 0.02, "RSG {v}");
        // a 10 M☉ red supergiant (log L = 4.4) is below the boundary, so it stays with Reimers
        let low = WindInput { l: 10f64.powf(4.4), m: 9.8, r: 500.0, ..rsg };
        let reimers = 4e-13 * low.l * low.r / low.m * 0.1;
        assert!((mdot(&low) / reimers - 1.0).abs() < 1e-9);
        // no effect above 6000 K (yellow supergiants)
        let ysg = WindInput { teff: 6500.0, ..rsg };
        assert!(mdot(&ysg) < 1e-5);
    }

    #[test]
    fn sander_vink_at_breakdown() {
        // Γe = Γe,b = 0.244 (Z = Z☉ = 0.014, X = 0): log Ṁ = 2.932 log[−log(0.756)] − log 2 − 2.61 = −5.5953
        let l_over_m = 0.244 / (10f64.powf(-4.51) * 0.5);
        let w = WindInput { l: l_over_m * 10.0, r: 1.0, m: 10.0, teff: 1.4e5, x_surf: 0.0, y_surf: 0.98, z: 0.014, center_h1: 0.0, center_he4: 0.5, reimers_eta: 0.1, rsg_superwind: false, wr_sv20: true };
        assert!((sander_vink(&w).log10() - (-5.5953)).abs() < 1e-3, "{}", sander_vink(&w).log10());
        // dividing Z by 10 raises Γe,b, so the wind is weaker at the same Γe
        assert!(sander_vink(&WindInput { z: 0.0014, ..w }) < sander_vink(&w));
    }
}
