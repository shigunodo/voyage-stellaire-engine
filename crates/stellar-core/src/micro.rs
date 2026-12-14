//! Microphysics: equation of state (EOS), opacity, nuclear reaction network (equivalent to basic.net), screening.
//!
//! Everything is written generically over `Real`, so it can be called with f64 or with Dual<N>.
//! The tables are exported from MESA (tables.rs).

use crate::constants::*;
use crate::dual::Real;
use crate::tables::{eos_field as ef, load_eos, load_kap, load_neu, Axis, Grid2, Table1};
use serde::Deserialize;
use std::f64::consts::{LN_10, PI};

/// Species of basic.net
pub const NSPEC: usize = 8;
pub const H1: usize = 0;
pub const HE3: usize = 1;
pub const HE4: usize = 2;
pub const C12: usize = 3;
pub const N14: usize = 4;
pub const O16: usize = 5;
pub const NE20: usize = 6;
pub const MG24: usize = 7;
pub const SPECIES_NAMES: [&str; NSPEC] = ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
/// Mass numbers (as in MESA's chem, Y = X/A with integer mass numbers)
pub const A_ION: [f64; NSPEC] = [1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0];
pub const Z_ION: [f64; NSPEC] = [1.0, 2.0, 2.0, 6.0, 7.0, 8.0, 10.0, 12.0];

const AVO: f64 = 6.02214076e23;
const MEV_TO_ERG: f64 = 1.602176634e-6;
const QE: f64 = 4.80320471257e-10; // elementary charge [esu]
const HBAR: f64 = 1.054571817e-27;

/// EOS result (total pressure and total energy include radiation)
#[derive(Clone, Copy, Debug)]
pub struct EosResult<T> {
    pub p: T,
    pub lnp: T,
    pub prad: T,
    /// Specific internal energy [erg/g]
    pub e: T,
    pub chi_rho: T,
    pub chi_t: T,
    pub cp: T,
    pub grad_ad: T,
    /// δ = -(∂lnρ/∂lnT)_P = χ_T/χ_ρ
    pub delta: T,
}

#[derive(Deserialize)]
struct RateMeta {
    #[serde(rename = "logT")]
    log_t: Axis,
    reactions: Vec<RateEntry>,
    #[serde(default)]
    dtype: Option<String>,
}
#[derive(Deserialize)]
struct RateEntry {
    name: String,
    #[serde(rename = "Q_MeV")]
    q: f64,
    #[serde(rename = "Qneu_MeV")]
    qneu: f64,
}

/// Reactions used in basic.net (corresponding to MESA reaction names)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Rx {
    Pp,
    Pep,
    He3He3,
    Pp2,
    Pp3,
    Hep,
    C12toN14,
    N14toC12,
    N14toO16,
    O16toN14,
    TripleAlpha,
    C12ag,
    O16ag,
    Ne20ag,
    /// ¹²C + ¹²C → ²⁰Ne + α (MESA's r1212, including the ²³Na + p branch)
    C12C12,
    /// ¹²C + ¹⁶O → ²⁴Mg + α
    C12O16,
}
pub const NRX: usize = 16;
const RX_TABLE_NAMES: [&str; NRX] = [
    "rpp_to_he3",
    "rpep_to_he3",
    "r_he3_he3_to_h1_h1_he4",
    "r34_pp2",
    "r34_pp3",
    "r_h1_he3_wk_he4",
    "rc12_to_n14",
    "rn14pg_aux", // rn14_to_c12 / rn14_to_o16 split the N14(p,γ) rate by the N15 branching ratio
    "rn14pg_aux",
    "ro16_to_n14",
    "r_he4_he4_he4_to_c12",
    "r_c12_ag_o16",
    "r_o16_ag_ne20",
    "r_ne20_ag_mg24",
    "r1212",
    "r1216_to_mg24",
];
/// Reaction names whose Q values are used (the two rn14 branches use the Q of the combined reaction)
const RX_Q_NAMES: [&str; NRX] = [
    "rpp_to_he3",
    "rpep_to_he3",
    "r_he3_he3_to_h1_h1_he4",
    "r34_pp2",
    "r34_pp3",
    "r_h1_he3_wk_he4",
    "rc12_to_n14",
    "rn14_to_c12",
    "rn14_to_o16",
    "ro16_to_n14",
    "r_he4_he4_he4_to_c12",
    "r_c12_ag_o16",
    "r_o16_ag_ne20",
    "r_ne20_ag_mg24",
    "r1212",
    "r1216_to_mg24",
];

pub struct Micro {
    pub eos: Grid2,
    pub kap: Grid2,
    rates: Vec<Table1>,
    /// Net energy release per reaction (Q - Qν) [erg/mol]
    q_eff: [f64; NRX],
    be7ec: Table1,
    be7pg: Table1,
    n15pg: Table1,
    n15pa: Table1,
    /// Thermal neutrinos (taken as 0 if absent)
    neu: Option<(Grid2, f64)>,
}

/// Metallicity Zm = 1 − X(¹H) − X(³He) − X(⁴He) (including the products of He burning)
#[inline]
pub fn metals<T: Real>(x: &[T; NSPEC]) -> T {
    T::cst(1.0) - x[H1] - x[HE3] - x[HE4]
}

/// Result of the nuclear network
#[derive(Clone, Copy, Debug)]
pub struct BurnResult<T> {
    /// ε_nuc [erg/g/s] (net, excluding what escapes in neutrinos)
    pub eps_nuc: T,
    /// dX_i/dt [1/s]
    pub dxdt: [T; NSPEC],
    /// Breakdown (for display): pp chains, CNO, triple-α and beyond [erg/g/s]
    pub eps_pp: f64,
    pub eps_cno: f64,
    pub eps_he: f64,
    /// C burning (¹²C+¹²C, ¹²C+¹⁶O)
    pub eps_c: f64,
}

impl Micro {
    /// Build from the contents of each file in data/tables (in the browser, the fetched contents are passed)
    pub fn from_bytes(
        eos_json: &str,
        eos_bin: &[u8],
        kap_json: &str,
        kap_bin: &[u8],
        rates_json: &str,
        rates_bin: &[u8],
        neu: Option<(&str, &[u8])>,
    ) -> Result<Self, String> {
        let eos = load_eos(eos_json, eos_bin)?;
        let kap = load_kap(kap_json, kap_bin)?;
        let meta: RateMeta = serde_json::from_str(rates_json).map_err(|e| e.to_string())?;
        let raw = crate::tables::read_floats(rates_bin, meta.dtype.as_deref())?;
        let n = meta.log_t.n;
        let find = |name: &str| -> Result<usize, String> {
            meta.reactions.iter().position(|r| r.name == name).ok_or(format!("reaction {name} is not in rates.json"))
        };
        let table = |name: &str| -> Result<Table1, String> {
            let i = find(name)?;
            Ok(Table1 { axis: meta.log_t, v: raw[i * n..(i + 1) * n].to_vec() })
        };
        let mut rates = Vec::new();
        let mut q_eff = [0.0; NRX];
        for k in 0..NRX {
            rates.push(table(RX_TABLE_NAMES[k])?);
            let e = &meta.reactions[find(RX_Q_NAMES[k])?];
            q_eff[k] = (e.q - e.qneu) * MEV_TO_ERG * AVO;
        }
        Ok(Self {
            eos,
            kap,
            rates,
            q_eff,
            be7ec: table("rbe7ec_li7_aux")?,
            be7pg: table("rbe7pg_b8_aux")?,
            n15pg: table("rn15pg_aux")?,
            n15pa: table("rn15pa_aux")?,
            neu: match neu {
                Some((j, b)) => Some(load_neu(j, b)?),
                None => None,
            },
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_dir(dir: &std::path::Path) -> Result<Self, String> {
        let rd = |f: &str| std::fs::read(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()));
        let rs = |f: &str| std::fs::read_to_string(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()));
        let neu = match (rs("neu.json"), rd("neu.bin")) {
            (Ok(j), Ok(b)) => Some((j, b)),
            _ => None,
        };
        Self::from_bytes(
            &rs("eos.json")?,
            &rd("eos.bin")?,
            &rs("kap.json")?,
            &rd("kap.bin")?,
            &rs("rates.json")?,
            &rd("rates.bin")?,
            neu.as_ref().map(|(j, b)| (j.as_str(), b.as_slice())),
        )
    }

    #[inline]
    fn tab<T: Real>(&self, g: &Grid2, field: usize, x: T, y: T, xh: T, zm: T) -> T {
        let r = g.eval(field, x.val(), y.val(), xh.val(), zm.val());
        // assemble a Dual from the value r.f and its partial derivatives by the chain rule
        lift3(r.f, r.dx, x, r.dy, y, r.dxc, xh) + zm * r.dzm - r.dzm * zm.val()
    }

    /// Whether the tables have metallicity layers (old tables without them ignore Zm)
    pub fn has_metal_layers(&self) -> bool {
        !self.eos.zs.is_empty()
    }

    /// Losses to thermal neutrinos ε_ν [erg/g/s]
    pub fn neutrino<T: Real>(&self, ln_t: T, ln_rho: T, zm: T) -> T {
        let Some((g, floor)) = &self.neu else { return T::cst(0.0) };
        let log_t = ln_t * (1.0 / LN_10);
        if log_t.val() < g.x.min {
            return T::cst(0.0);
        }
        let log_rho = ln_rho * (1.0 / LN_10);
        // composition coordinate: 0 = He (also used for layers containing H), 1 = C/O
        let c = ((zm - self.eos.z0) * (1.0 / (1.0 - self.eos.z0))).max_r(T::cst(0.0)).min_r(T::cst(1.0));
        let r = g.eval(0, log_t.val(), log_rho.val(), c.val(), 0.0);
        let f = lift3(r.f, r.dx, log_t, r.dy, log_rho, r.dxc, c);
        (f.exp10() - *floor).max_r(T::cst(0.0))
    }

    /// Equation of state. Inputs are ln T, ln ρ, hydrogen mass fraction X and metallicity Zm
    pub fn eos<T: Real>(&self, ln_t: T, ln_rho: T, xh: T, zm: T) -> EosResult<T> {
        let log_t = ln_t * (1.0 / LN_10);
        let log_q = ln_rho * (1.0 / LN_10) - log_t * 2.0 + 12.0;
        let g = &self.eos;
        let ln_pg = self.tab(g, ef::LN_PGAS, log_t, log_q, xh, zm);
        let dpg_dd = self.tab(g, ef::DLNPGAS_DLND, log_t, log_q, xh, zm);
        let dpg_dt = self.tab(g, ef::DLNPGAS_DLNT, log_t, log_q, xh, zm);
        let ln_eg = self.tab(g, ef::LN_EGAS, log_t, log_q, xh, zm);
        let deg_dt = self.tab(g, ef::DLNEGAS_DLNT, log_t, log_q, xh, zm);

        let t = ln_t.exp();
        let rho = ln_rho.exp();
        let t4 = t.powi(4);
        let prad = t4 * (A_RAD / 3.0);
        let pg = ln_pg.exp();
        let p = pg + prad;
        let eg = ln_eg.exp();
        let erad = t4 * A_RAD / rho;
        let e = eg + erad;
        let chi_rho = pg / p * dpg_dd;
        let chi_t = pg / p * dpg_dt + prad / p * 4.0;
        // c_V = (∂e/∂T)_ρ,  c_P = c_V + P χ_T² / (ρ T χ_ρ)
        let cv = (eg * deg_dt + erad * 4.0) / t;
        let cp = cv + p * chi_t * chi_t / (rho * t * chi_rho);
        let grad_ad = p * chi_t / (rho * t * cp * chi_rho);
        EosResult { p, lnp: p.ln(), prad, e, chi_rho, chi_t, cp, grad_ad, delta: chi_t / chi_rho }
    }

    /// Opacity κ [cm²/g]
    pub fn kappa<T: Real>(&self, ln_t: T, ln_rho: T, xh: T, zm: T) -> T {
        let log_t = ln_t * (1.0 / LN_10);
        let log_r = ln_rho * (1.0 / LN_10) - log_t * 3.0 + 18.0;
        self.tab(&self.kap, 0, log_t, log_r, xh, zm).exp10()
    }

    /// Raw reaction rate λ(T) (from the log10 table)
    #[inline]
    fn rate<T: Real>(tab: &Table1, log_t: T) -> T {
        let (f, fx) = tab.eval(log_t.val());
        let v = 10f64.powf(f);
        lift1(v, v * LN_10 * fx, log_t)
    }

    /// Nuclear reaction network (following the conventions of MESA's basic.net)
    pub fn burn<T: Real>(&self, ln_t: T, ln_rho: T, x: &[T; NSPEC]) -> BurnResult<T> {
        let t = ln_t.exp();
        let rho = ln_rho.exp();
        let log_t = ln_t * (1.0 / LN_10);
        let zero = T::cst(0.0);
        let y: [T; NSPEC] = std::array::from_fn(|i| x[i].max_r(zero) / A_ION[i]);
        // composition averages
        let mut ysum = zero;
        let mut zy = zero;
        for i in 0..NSPEC {
            ysum += y[i];
            zy += y[i] * Z_ION[i];
        }
        let abar = ysum.recip();
        let zbar = zy * abar;
        let ye = zy;
        let sc = ScreenCtx::new(t, rho, abar, zbar);

        let r = |k: Rx| Self::rate(&self.rates[k as usize], log_t);
        // rate of each reaction [mol/g/s] (MESA net_derivs conventions: Y²/2 for identical pairs, Y³/6 for triple-α)
        let mut rr = [zero; NRX];
        let half = 0.5;
        rr[Rx::Pp as usize] = y[H1] * y[H1] * half * r(Rx::Pp) * rho * sc.screen(1.0, 1.0, 1.0, 1.0);
        rr[Rx::Pep as usize] =
            y[H1] * y[H1] * half * r(Rx::Pep) * rho * rho * ye * sc.screen(1.0, 1.0, 1.0, 1.0);
        rr[Rx::He3He3 as usize] =
            y[HE3] * y[HE3] * half * r(Rx::He3He3) * rho * sc.screen(2.0, 2.0, 3.0, 3.0);
        // pp2 / pp3 branching: ratio of Be7 electron capture to Be7(p,γ)
        let ec = Self::rate(&self.be7ec, log_t) * rho * ye;
        let pg = Self::rate(&self.be7pg, log_t) * rho * y[H1];
        // add a tiny value to the denominator so that it is not 0/0 when both rates are 0 at low temperature (and H is 0)
        // (this produced NaN at the surface of a stripped He star, 1.2×10⁵ K)
        let f2 = ec / (ec + pg + T::cst(1e-300));
        let r34 = y[HE3] * y[HE4] * r(Rx::Pp2) * rho * sc.screen(2.0, 2.0, 3.0, 4.0);
        rr[Rx::Pp2 as usize] = r34 * f2;
        rr[Rx::Pp3 as usize] = r34 * (T::cst(1.0) - f2);
        rr[Rx::Hep as usize] = y[H1] * y[HE3] * r(Rx::Hep) * rho * sc.screen(1.0, 2.0, 1.0, 3.0);
        rr[Rx::C12toN14 as usize] = y[C12] * y[H1] * r(Rx::C12toN14) * rho * sc.screen(6.0, 1.0, 12.0, 1.0);
        // N15 branching between (p,α) and (p,γ)
        let pa = Self::rate(&self.n15pa, log_t);
        let pgn = Self::rate(&self.n15pg, log_t);
        let fpa = pa / (pa + pgn + T::cst(1e-300));
        let r14 = y[N14] * y[H1] * r(Rx::N14toC12) * rho * sc.screen(7.0, 1.0, 14.0, 1.0);
        rr[Rx::N14toC12 as usize] = r14 * fpa;
        rr[Rx::N14toO16 as usize] = r14 * (T::cst(1.0) - fpa);
        rr[Rx::O16toN14 as usize] = y[O16] * y[H1] * r(Rx::O16toN14) * rho * sc.screen(8.0, 1.0, 16.0, 1.0);
        // triple-α: screening is the product of (α+α) and (α+⁸Be)
        rr[Rx::TripleAlpha as usize] = y[HE4] * y[HE4] * y[HE4] * (1.0 / 6.0) * r(Rx::TripleAlpha) * rho * rho
            * sc.screen(2.0, 2.0, 4.0, 4.0)
            * sc.screen(2.0, 4.0, 4.0, 8.0);
        rr[Rx::C12ag as usize] = y[C12] * y[HE4] * r(Rx::C12ag) * rho * sc.screen(6.0, 2.0, 12.0, 4.0);
        rr[Rx::O16ag as usize] = y[O16] * y[HE4] * r(Rx::O16ag) * rho * sc.screen(8.0, 2.0, 16.0, 4.0);
        rr[Rx::Ne20ag as usize] = y[NE20] * y[HE4] * r(Rx::Ne20ag) * rho * sc.screen(10.0, 2.0, 20.0, 4.0);
        rr[Rx::C12C12 as usize] = y[C12] * y[C12] * half * r(Rx::C12C12) * rho * sc.screen(6.0, 6.0, 12.0, 12.0);
        rr[Rx::C12O16 as usize] = y[C12] * y[O16] * r(Rx::C12O16) * rho * sc.screen(6.0, 8.0, 12.0, 16.0);

        // stoichiometric coefficients (negative for inputs, positive for outputs)
        let mut dy = [zero; NSPEC];
        let mut add = |k: Rx, items: &[(usize, f64)]| {
            for &(i, c) in items {
                dy[i] += rr[k as usize] * c;
            }
        };
        add(Rx::Pp, &[(H1, -3.0), (HE3, 1.0)]);
        add(Rx::Pep, &[(H1, -3.0), (HE3, 1.0)]);
        add(Rx::He3He3, &[(HE3, -2.0), (H1, 2.0), (HE4, 1.0)]);
        add(Rx::Pp2, &[(HE3, -1.0), (HE4, 1.0), (H1, -1.0)]);
        add(Rx::Pp3, &[(HE3, -1.0), (HE4, 1.0), (H1, -1.0)]);
        add(Rx::Hep, &[(H1, -1.0), (HE3, -1.0), (HE4, 1.0)]);
        add(Rx::C12toN14, &[(C12, -1.0), (H1, -2.0), (N14, 1.0)]);
        add(Rx::N14toC12, &[(N14, -1.0), (H1, -2.0), (C12, 1.0), (HE4, 1.0)]);
        add(Rx::N14toO16, &[(N14, -1.0), (H1, -2.0), (O16, 1.0)]);
        add(Rx::O16toN14, &[(O16, -1.0), (H1, -2.0), (N14, 1.0), (HE4, 1.0)]);
        add(Rx::TripleAlpha, &[(HE4, -3.0), (C12, 1.0)]);
        add(Rx::C12ag, &[(C12, -1.0), (HE4, -1.0), (O16, 1.0)]);
        add(Rx::O16ag, &[(O16, -1.0), (HE4, -1.0), (NE20, 1.0)]);
        add(Rx::Ne20ag, &[(NE20, -1.0), (HE4, -1.0), (MG24, 1.0)]);
        add(Rx::C12C12, &[(C12, -2.0), (NE20, 1.0), (HE4, 1.0)]);
        add(Rx::C12O16, &[(C12, -1.0), (O16, -1.0), (MG24, 1.0), (HE4, 1.0)]);

        let mut eps = zero;
        let (mut e_pp, mut e_cno, mut e_he, mut e_c) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..NRX {
            let e = rr[k] * self.q_eff[k];
            eps += e;
            match k {
                0..=5 => e_pp += e.val(),
                6..=9 => e_cno += e.val(),
                10..=13 => e_he += e.val(),
                _ => e_c += e.val(),
            }
        }
        let dxdt: [T; NSPEC] = std::array::from_fn(|i| dy[i] * A_ION[i]);
        BurnResult { eps_nuc: eps, dxdt, eps_pp: e_pp, eps_cno: e_cno, eps_he: e_he, eps_c: e_c }
    }
}

#[inline]
fn lift1<T: Real>(v: f64, dv: f64, x: T) -> T {
    // first-order expansion of v(x) around x: v + dv (x - x0); the value is v and the derivative dv·dx
    x * dv + (v - dv * x.val())
}
#[inline]
fn lift3<T: Real>(v: f64, d1: f64, x1: T, d2: f64, x2: T, d3: f64, x3: T) -> T {
    x1 * d1 + x2 * d2 + x3 * d3 + (v - d1 * x1.val() - d2 * x2.val() - d3 * x3.val())
}

/// Common screening quantities (corresponding to Screen_Info in MESA rates/private/screen.f90)
struct ScreenCtx<T> {
    t: T,
    ntot: T,
    a_e: T,
    abar: T,
}

impl<T: Real> ScreenCtx<T> {
    fn new(t: T, rho: T, abar: T, zbar: T) -> Self {
        let ntot = rho / (abar * M_U);
        let a_e = (ntot * zbar * (4.0 * PI) / 3.0).recip().cbrt();
        Self { t, ntot, a_e, abar }
    }

    /// Screening factor of Chugunov, DeWitt & Yakovlev (2007).
    /// Ported from MESA rates/private/screen_chugunov.f90 (derivatives are computed automatically by Dual).
    fn screen(&self, z1: f64, z2: f64, _a1: f64, _a2: f64) -> T {
        const GAMFITLIM: f64 = 600.0;
        const G0: f64 = 590.0;
        const TP2: f64 = 0.2;
        const TP1: f64 = 0.1;
        const C_A1: f64 = 2.7822;
        const C_A2: f64 = 98.34;
        let c_a3 = 3f64.sqrt() - C_A1 / C_A2.sqrt();
        const C_B1: f64 = -1.7476;
        const C_B2: f64 = 66.07;
        const C_B3: f64 = 1.12;
        const C_B4: f64 = 65.0;
        const ALFA: f64 = 0.022;

        let mav = self.abar * M_U;
        let a1 = self.a_e * z1.cbrt();
        let a2 = self.a_e * z2.cbrt();
        let a_av = (a1 + a2) * 0.5;
        let z1z2 = z1 * z2;
        let wp = (self.ntot * (4.0 * PI * z1z2 * QE * QE) / mav).sqrt();
        let tp = wp * (HBAR / K_B);
        let tn = self.t / tp;
        // at low temperature (where quantum effects are strong) a constant multiple of T_p replaces the temperature, joined smoothly in between
        let tk = if tn.val() <= TP1 {
            tp * TP1
        } else if tn.val() <= TP2 {
            let alpha = (T::cst(1.0) - ((tn - TP1) * (PI / (TP2 - TP1))).cos()) * 0.5;
            tp * TP1 * (T::cst(1.0) - alpha) + tp * TP2 * alpha
        } else {
            self.t
        };
        let u = tp * tp * (4.0 / 3.0) / (tk * tk * (PI * PI));
        let zeta = u.cbrt();
        let mut gam = (a_av * tk * K_B).recip() * (z1z2 * QE * QE);
        if gam.val() >= GAMFITLIM {
            gam = T::cst(GAMFITLIM);
        } else if gam.val() >= G0 {
            let alpha = (T::cst(1.0) - ((gam - G0) * (PI / (GAMFITLIM - G0))).cos()) * 0.5;
            gam = gam * (T::cst(1.0) - alpha) + alpha * GAMFITLIM;
        }
        let beta = T::cst(0.41) - gam.recip() * 0.6;
        let gama = gam.recip() * 2.2 + 0.06;
        let zeta2 = zeta * zeta;
        let uu = zeta * ALFA + beta * zeta2 + gama * zeta2 * zeta + 1.0;
        let gamtild = gam * uu.powf(-1.0 / 3.0);
        let gamtild2 = gamtild * gamtild;
        let a = gamtild * gamtild.sqrt();
        let b = (gamtild + C_A2).sqrt().recip() * C_A1;
        let c = (gamtild + 1.0).recip() * c_a3;
        let t1 = a * (b + c);
        let t2 = gamtild2 * C_B1 / (gamtild + C_B2);
        let t3 = gamtild2 * C_B3 / (gamtild2 + C_B4);
        let mut h = t1 + t2 + t3;
        if h.val() > 300.0 {
            h = T::cst(300.0);
        }
        h.exp()
    }
}

/// Mixing-length theory (formulation of Kippenhahn & Weigert).
/// Returns (actual temperature gradient ∇, convective velocity [cm/s]). If ∇_rad ≤ ∇_ad, radiative equilibrium with ∇ = ∇_rad.
#[allow(clippy::too_many_arguments)]
/// Width over which the kink of MLT is smoothed (relative to ∇_ad)
pub const MLT_SMOOTH: f64 = 0.01;

pub fn mlt<T: Real>(
    grad_rad: T,
    grad_ad: T,
    t: T,
    rho: T,
    p: T,
    cp: T,
    delta: T,
    kap: T,
    grav: T,
    alpha_mlt: f64,
) -> (T, f64) {
    // At the convective/radiative boundary (W = ∇_rad − ∇_ad = 0), the derivative of ∇ with respect to W
    // jumps from 1 (radiative) to nearly 0 (efficient convection). At this kink the Newton method can oscillate between the two states
    // (this actually happened in the H ionization layer of pre-main-sequence massive stars). So ∇ = ∇_rad − g(W) is written,
    // and the convective reduction g is evaluated with softplus_δ(W) = δ ln(1 + e^{W/δ}) in place of W.
    // In deep radiative layers (W ≪ −δ) g → 0; in convective layers (W ≫ δ) it agrees with the original MLT. δ = 0.01 ∇_ad.
    let ds = MLT_SMOOTH * grad_ad.val().abs().max(1e-3);
    let z = (grad_rad.val() - grad_ad.val()) / ds;
    if z < -40.0 {
        return (grad_rad, 0.0);
    }
    let w_raw = grad_rad - grad_ad;
    let w = if z > 40.0 { w_raw } else { ((w_raw * (1.0 / ds)).exp() + 1.0).ln() * ds };
    let hp = p / (rho * grav);
    let l = hp * alpha_mlt;
    // U = 3acT³/(c_P ρ² κ l²) · sqrt(8 H_P/(g δ))
    let u = t.powi(3) * (3.0 * A_RAD * C) / (cp * rho * rho * kap * l * l) * (hp * 8.0 / (grav * delta)).sqrt();
    // rewriting (ξ-U)³ + (8U/9)(ξ² - U² - W) = 0 in terms of y = ξ - U ≥ 0 gives
    //   y³ + (8U/9) y² + (16U²/9) y - (8U/9) W = 0
    // All coefficients (except the constant term) are positive, so there is exactly one positive root and ξ² - U² suffers no cancellation.
    // ∇ - ∇_ad = ξ² - U² = y² + 2Uy. The root is found in f64, and one final Newton step with Dual gives the derivatives.
    let (uv, wv) = (u.val(), w.val());
    let (c2, c1, c0) = (8.0 * uv / 9.0, 16.0 * uv * uv / 9.0, -8.0 * uv * wv / 9.0);
    let f = |y: f64| ((y + c2) * y + c1) * y + c0;
    let fp = |y: f64| (3.0 * y + 2.0 * c2) * y + c1;
    // upper bound of the root, from both y³ ≤ -c0 and c1·y ≤ -c0
    let mut hi = (-c0).cbrt().min(if c1 > 0.0 { -c0 / c1 } else { f64::INFINITY }) * (1.0 + 1e-12) + 1e-300;
    let mut lo = 0.0;
    let mut y = 0.5 * hi;
    for _ in 0..100 {
        let fy = f(y);
        if fy > 0.0 {
            hi = y
        } else {
            lo = y
        }
        let yn = y - fy / fp(y);
        let ynew = if yn > lo && yn < hi { yn } else { 0.5 * (lo + hi) };
        let done = (ynew - y).abs() <= 1e-14 * ynew.abs() || hi - lo <= 1e-15 * hi;
        y = ynew;
        if done {
            break;
        }
    }
    let y0 = T::cst(y);
    let c2d = u * (8.0 / 9.0);
    let c1d = u * u * (16.0 / 9.0);
    let c0d = -(u * w) * (8.0 / 9.0);
    let fd = ((y0 + c2d) * y0 + c1d) * y0 + c0d;
    let fpd = (y0 * 3.0 + c2d * 2.0) * y0 + c1d;
    let yd = y0 - fd / fpd;
    // ∇ = ∇_rad − [W − (y² + 2Uy)] (W is the smoothed one)
    let grad = grad_rad - (w - (yd * yd + u * yd * 2.0));
    // convective velocity: v² = g δ (∇ - ∇_e) l² / (8 H_P),  ∇ - ∇_e = 2U(ξ - U) = 2U y
    let dg = 2.0 * uv * y;
    let v2 = grav.val() * delta.val() * dg * l.val() * l.val() / (8.0 * hp.val());
    (grad, v2.max(0.0).sqrt())
}

/// Effective temperature from luminosity L and radius R
pub fn teff<T: Real>(l: T, r: T) -> T {
    (l / (r * r * (4.0 * PI * SIGMA_SB))).powf(0.25)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual::Dual;

    /// The MLT solution is continuous in its inputs and the Dual derivatives match numerical derivatives (including inefficient convection U ≫ 1)
    #[test]
    fn mlt_smooth() {
        for &kap in &[0.1, 1.0, 1e2, 1e4] {
            let call = |gr: f64| {
                let g = Dual::<1>::var(gr, 0);
                mlt(g, Dual::constant(0.3), Dual::constant(8e3), Dual::constant(1e-7), Dual::constant(5e4),
                    Dual::constant(2e8), Dual::constant(1.5), Dual::constant(kap), Dual::constant(2.7e4), 2.0).0
            };
            let g0 = 0.9;
            let h = 1e-7;
            let r = call(g0);
            let num = (call(g0 + h).v - call(g0 - h).v) / (2.0 * h);
            assert!((r.d[0] - num).abs() < 1e-5 * num.abs().max(1.0), "kap={kap}: {} vs {}", r.d[0], num);
            assert!(r.v > 0.3 && r.v < 0.9);
        }
    }

    /// Solar-like microphysics tables: looked up in the environment variable STELLAR_TABLES, then data/tables.
    /// If none is found, the tests that use the tables are skipped
    fn micro() -> Option<Micro> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut dirs: Vec<std::path::PathBuf> = std::env::var("STELLAR_TABLES").map(|d| vec![d.into()]).unwrap_or_default();
        dirs.push(root.join("data/tables"));
        dirs.iter().find_map(|d| Micro::load_dir(d).ok())
    }

    /// EOS, opacity and ε_nuc take reasonable values under conditions near the solar center
    #[test]
    fn solar_center() {
        let Some(m) = micro() else { return };
        let (t, rho) = (1.57e7f64, 150.0f64);
        let e = m.eos(t.ln(), rho.ln(), 0.34, 0.014);
        // ideal gas P = ρkT/(μ m_u), μ≈0.85 (X=0.34)
        let mu = 1.0 / (2.0 * 0.34 + 0.75 * 0.646 + 0.5 * 0.014);
        let pid = rho * K_B * t / (mu * M_U);
        assert!((e.p / pid - 1.0).abs() < 0.05, "P/P_ideal = {}", e.p / pid);
        assert!((e.grad_ad - 0.4).abs() < 0.01, "grad_ad={}", e.grad_ad);
        let k = m.kappa(t.ln(), rho.ln(), 0.34, 0.014);
        assert!((0.8..2.0).contains(&k), "kappa={k}");
        let mut x = [0.0; NSPEC];
        x[H1] = 0.34;
        x[HE4] = 0.646;
        x[N14] = 0.008;
        x[O16] = 0.006;
        let b = m.burn(t.ln(), rho.ln(), &x);
        // ε_nuc at the solar center is about 15–20 erg/g/s
        assert!((5.0..40.0).contains(&b.eps_nuc), "eps={}", b.eps_nuc);
    }

    /// Thermal neutrinos: 1–10³ erg/g/s in the degenerate He core of a red giant (logT 7.9, logρ 5.8) (6.6 in MESA),
    /// negligible at the center of the main-sequence Sun. Derivatives match numerical derivatives
    #[test]
    fn neutrino_values() {
        let Some(m) = micro() else { return };
        let l10 = LN_10;
        let core = m.neutrino(7.9 * l10, 5.8 * l10, 0.014);
        assert!((1.0..1e3).contains(&core), "eps_nu(RGB core) = {core}");
        let sun = m.neutrino(1.57e7f64.ln(), 150f64.ln(), 0.014);
        assert!(sun < 1e-3, "eps_nu(Sun) = {sun}");
        let (lt, ld) = (8.9 * l10, 5.5 * l10);
        let d = m.neutrino(Dual::<2>::var(lt, 0), Dual::<2>::var(ld, 1), Dual::<2>::constant(0.5));
        let h = 1e-5;
        let num = (m.neutrino(lt + h, ld, 0.5) - m.neutrino(lt - h, ld, 0.5)) / (2.0 * h);
        assert!((d.d[0] - num).abs() < 1e-3 * num.abs(), "{} vs {}", d.d[0], num);
        eprintln!("eps_nu: RGB core {core:.3e}, C burning {:.3e}", d.v);
    }

    /// In a core after He burning (C/O-rich composition) the pressure is lower than if it were taken as pure He (fewer ions)
    #[test]
    fn metal_layers() {
        let Some(m) = micro() else { return };
        assert!(m.has_metal_layers());
        let (lt, ld) = (8.2 * LN_10, 3.5 * LN_10);
        let p_he = m.eos(lt, ld, 0.0, 0.014).p;
        let p_co = m.eos(lt, ld, 0.0, 0.8).p;
        assert!(p_co < 0.97 * p_he && p_co > 0.7 * p_he, "P(C/O)/P(He) = {}", p_co / p_he);
        let d = m.eos(Dual::<1>::constant(lt), Dual::<1>::constant(ld), Dual::<1>::constant(0.0), Dual::<1>::var(0.5, 0));
        let h = 1e-5;
        let num = (m.eos(lt, ld, 0.0, 0.5 + h).lnp - m.eos(lt, ld, 0.0, 0.5 - h).lnp) / (2.0 * h);
        assert!((d.lnp.d[0] - num).abs() < 1e-6 + 1e-4 * num.abs(), "{} vs {}", d.lnp.d[0], num);
    }

    /// EOS derivatives through Dual match numerical derivatives
    #[test]
    fn eos_derivatives() {
        let Some(m) = micro() else { return };
        let (lt, ld) = (6.5f64 * LN_10, 0.3f64 * LN_10);
        let r = m.eos(Dual::<2>::var(lt, 0), Dual::<2>::var(ld, 1), Dual::<2>::constant(0.7), Dual::<2>::constant(0.014));
        let h = 1e-5;
        let num = (m.eos(lt + h, ld, 0.7, 0.014).lnp - m.eos(lt - h, ld, 0.7, 0.014).lnp) / (2.0 * h);
        assert!((r.lnp.d[0] - num).abs() < 1e-4, "{} vs {}", r.lnp.d[0], num);
        assert!((r.chi_t.v - r.lnp.d[0]).abs() < 2e-3, "chiT {} vs {}", r.chi_t.v, r.lnp.d[0]);
        assert!((r.chi_rho.v - r.lnp.d[1]).abs() < 2e-3, "chiRho {} vs {}", r.chi_rho.v, r.lnp.d[1]);
    }
}
