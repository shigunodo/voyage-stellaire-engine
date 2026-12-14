//! Snapshots for display: the global quantities and the per-zone quantities of one model, as flat arrays that are easy to hand to the UI.
//!
//! - Global quantities (scalars) are an f64 array, ordered as [`SCALAR_FIELDS`].
//! - Per-zone quantities are an f32 array with n values per quantity (zone j of quantity i is at `i * n + j`), ordered as [`PROFILE_FIELDS`].
//!   Zones run **from the center to the surface** (the direction in which the mass coordinate on a plot's abscissa increases).
//! - f32 is used so that the timeline can hold hundreds to thousands of models (about 43 KB per model for 400 zones × 27 quantities).
//!
//! The lists of names are also passed to JS through wasm, and JS looks up columns by name (to avoid keeping the order in two places).

use crate::constants::*;
use crate::evolve::{Diag, Phase};
use crate::micro::{self, Micro, NSPEC};
use crate::star::{eval_cell, Star, I_L, I_LND, I_LNT, I_X};

pub const SCALAR_FIELDS: [&str; 27] = [
    "model", "age_yr", "dt_yr", "logL", "logTeff", "logR", "logTc", "logRhoc", "Xc", "Yc", "Lnuc_div_L", "Mcc",
    "L_pp", "L_cno", "L_he", "iters", "retries", "mass", "phase", "L_c", "L_nu", "M_he", "M_co", "mdot", "C12c",
    // surface hydrogen fraction, and log T at the outer boundary when it is placed deep (NaN for an ordinary surface)
    "Xs", "logT_bc",
];

pub const PROFILE_FIELDS: [&str; 27] = [
    "m", "r", "logT", "logRho", "logP", "L", "h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24", "eps_nuc",
    "eps_pp", "eps_cno", "eps_he", "kap", "grad_rad", "grad_ad", "grad_T", "logD", "mix", "cp", "mu",
    // carbon burning (¹²C+¹²C, ¹²C+¹⁶O) energy generation; appended at the end so the existing columns keep their positions
    "eps_c",
];

/// Snapshot of one model
pub struct Snapshot {
    pub scalars: Vec<f64>,
    pub profile: Vec<f32>,
    pub n: usize,
}

/// Kind of mixing (the "mix" column of PROFILE): 0 = none, 1 = convection, 2 = overshoot
pub const MIX_NONE: f32 = 0.0;
pub const MIX_CONV: f32 = 1.0;
pub const MIX_OVER: f32 = 2.0;

/// phase and diag are the phase and the diagnostics of evolve::Evolution (the columns "phase" to "M_co")
pub fn take(star: &Star, micro: &Micro, iters: usize, retries: usize, phase: Phase, diag: &Diag) -> Snapshot {
    let n = star.n;
    let nf = PROFILE_FIELDS.len();
    let mut prof = vec![0f32; nf * n];
    let (mut l_pp, mut l_cno, mut l_he, mut l_nuc) = (0.0, 0.0, 0.0, 0.0);
    for k in 0..n {
        let j = n - 1 - k; // index counted from the center
        let v = &star.v[k];
        let c = eval_cell(micro, v);
        let b = micro.burn(v[I_LNT], v[I_LND], &c.x);
        l_pp += b.eps_pp * star.dm[k];
        l_cno += b.eps_cno * star.dm[k];
        l_he += b.eps_he * star.dm[k];
        l_nuc += b.eps_nuc * star.dm[k];
        // mass at the cell center [M☉]
        let m = (star.m_face[k] - 0.5 * star.dm[k]) / MSUN;
        // face quantities (∇ etc.) are the values on face k, the outer face of cell k; k = 0 (surface) uses the neighboring face
        let kf = k.max(1);
        let mix = if star.conv[kf] {
            MIX_CONV
        } else if star.d_mix[kf] > 0.0 {
            MIX_OVER
        } else {
            MIX_NONE
        };
        // mean molecular weight μ (fully ionized)
        let inv_mu: f64 = (0..NSPEC).map(|i| c.x[i] * (1.0 + micro::Z_ION[i]) / micro::A_ION[i]).sum();
        let vals: [f64; 27] = [
            m,
            c.r / RSUN,
            v[I_LNT] / std::f64::consts::LN_10,
            v[I_LND] / std::f64::consts::LN_10,
            c.eos.lnp / std::f64::consts::LN_10,
            v[I_L],
            c.x[0],
            c.x[1],
            c.x[2],
            c.x[3],
            c.x[4],
            c.x[5],
            c.x[6],
            c.x[7],
            b.eps_nuc,
            b.eps_pp,
            b.eps_cno,
            b.eps_he,
            c.kap,
            star.grad_rad[kf],
            star.grad_ad[kf],
            star.grad_t[kf],
            star.d_mix[kf].max(1e-99).log10(),
            mix as f64,
            c.eos.cp,
            1.0 / inv_mu,
            b.eps_c,
        ];
        for (i, &x) in vals.iter().enumerate() {
            prof[i * n + j] = x as f32;
        }
    }
    let ctr = star.center();
    let l = star.luminosity_lsun();
    let scalars = vec![
        star.model as f64,
        star.age / SECYER,
        star.dt / SECYER,
        l.log10(),
        star.teff().log10(),
        (star.radius() / RSUN).log10(),
        ctr[I_LNT] / std::f64::consts::LN_10,
        ctr[I_LND] / std::f64::consts::LN_10,
        ctr[I_X + micro::H1],
        ctr[I_X + micro::HE4],
        l_nuc / LSUN / l,
        star.conv_core_mass(),
        l_pp / LSUN,
        l_cno / LSUN,
        l_he / LSUN,
        iters as f64,
        retries as f64,
        star.m_total / MSUN,
        phase as u8 as f64,
        diag.l_c,
        diag.l_nu,
        diag.m_he,
        diag.m_co,
        star.mdot,
        ctr[I_X + micro::C12],
        star.v[0][I_X + micro::H1],
        star.bc_logt.unwrap_or(f64::NAN),
    ];
    Snapshot { scalars, profile: prof, n }
}
