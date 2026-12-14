//! Stellar model and implicit solver (Henyey method).
//!
//! Index convention as in MESA: k = 0 is the surface cell and k = n-1 the central cell.
//! Variables of each cell k (NV = 4 + NSPEC):
//!   [ln r_k, ℓ_k, ln T_k, ln ρ_k, X_1..X_8]
//! r_k and ℓ_k (= L/L☉) are on the outer face of cell k; T, ρ and X are at the cell center.
//!
//! Equations of cell k:
//!   E0 volume:       (r_k³ - r_{k+1}³)·(4π/3)ρ_k/dm_k - 1 = 0
//!   E1 energy:       [L_k - L_{k+1} - dm_k(ε_nuc - de/dt - P d(1/ρ)/dt)] / L_scale = 0
//!   E2 hydrostatic (face k): ln P_{k-1} - ln P_k + G m_k dm̄/(4π r_k⁴ P_face) = 0
//!   E3 temperature gradient (face k): ln T_{k-1} - ln T_k - ∇_face (ln P_{k-1} - ln P_k) = 0
//!   E4.. composition: X - X_old - Δt·(burning) - Δt/dm·(difference of diffusive mixing fluxes) = 0
//! At face 0, the P and T of the atmosphere (Eddington gray atmosphere, τ = 2/3) replace those of cell k-1.
//! The equations depend only on the variables of cells k-1, k and k+1, so the Jacobian is block tridiagonal.
//! The Jacobian is assembled by automatic differentiation with Dual<3·NV>.

use crate::constants::*;
use crate::dual::{Dual, Real};
use crate::micro::{self, EosResult, Micro, NSPEC};
use crate::polytrope::LaneEmden;
use std::f64::consts::PI;

pub const NV: usize = 4 + NSPEC;
// Maximum Newton iterations. It usually converges in 3–5, so beyond this it is faster to shrink Δt and retry
const MAX_ITER: usize = 25;
// Maximum for trial steps (try_step) while adding mass. On failure the mass increment is reduced
const MAX_ITER_TRY: usize = 12;
// Maximum for the first model (solved from the polytrope guess)
const MAX_ITER_FIRST: usize = 60;
// Timestep targets (change per step)
const DT_RMS_LNT: f64 = 0.03;
const DT_RMS_LND: f64 = 0.06;
// The single-zone limits are the same as MESA's defaults (delta_lgT_limit = 0.5 dex, delta_lgRho_limit = 1 dex).
// When a convective boundary advances by one zone, that zone's composition is replaced by mixing and its density jumps regardless of Δt (second dredge-up
// on the AGB: Δln ρ ≈ 0.8). Stricter limits make Δt shrink every step until it stops
const DT_MAX_LNT: f64 = 0.5 * std::f64::consts::LN_10;
const DT_MAX_LND: f64 = 1.0 * std::f64::consts::LN_10;
const DT_DX_CENTER: f64 = 0.01;
const DT_DX_MAX: f64 = 0.5;
// Right after central H is exhausted (before He ignition), while the envelope is hot, Δt is limited to 1/DT_KH_CROSS of the thermal
// (Kelvin–Helmholtz) time GM²/RL. Active only while the nuclear luminosity deviates from the total luminosity
// by DT_KH_TOL or more (the star is out of thermal balance). At 20 M☉, skipping the few thousand years in which the intermediate
// convective zone (ICZ) above the H-burning shell grows with steps of thousands of years left the ICZ underdeveloped, and the star crossed
// all the way to a red supergiant before igniting He (MESA ignites at log Teff ≈ 4.0). 50, 100, 200 and 400 were tried;
// with 200 the ignition Teff and the He-burning track of 20 M☉ match MESA, and 200 vs 400 (15 M☉) and 200 vs a run with all Δt
// halved (20 M☉) were confirmed to agree. Not applied after the envelope has cooled (log Teff < 3.8): at the base of the red giant branch
// of 10–12 M☉ stars, Lnuc/L stays away from 1 and Δt was constrained for thousands of steps
const DT_KH_CROSS: f64 = 200.0;
const DT_KH_TOL: f64 = 0.1;
// central He abundance at which suppression of core breathing starts (see the limit on the top of the He-burning convective core)
const BREATH_YC: f64 = 0.03;
// number of zones (on each side) over which ∇μ is smoothed for the Ledoux criterion at the inner edge of the ICZ
const ICZ_LEDOUX_W: usize = 2;
/// Condition for mixing a surface radiative layer together with the convective envelope: mass of the radiative layer < this fraction × mass of the convective layer
const SURF_MIX_FRAC: f64 = 0.01;
/// Mass fraction of the H layer outside the He core at which the reference of the wind range switches from the He core to the CO core (apply_wind; only for stars with He core > 2.5 M☉)
const WIND_ENV_MIN_FRAC: f64 = 0.02;
/// Upper limit per step of the change of the surface composition exposed by winds (apply_wind)
const WIND_DX_SURF: f64 = 0.03;
// Memory of Δt failures: DT_FAIL_CAP times a Δt that failed to converge becomes the cap from then on, and
// the cap is relaxed by DT_FAIL_RELAX for each step that needed no retry. It is forgotten once the cap exceeds DT_FAIL_FORGET times Δt,
// or after DT_FAIL_FORGET_N consecutive steps without retries. In population II red giants, growing Δt by 1.5 and then
// halving it again after a failure happened every other model (relaxation of 1.01–1.1 and 10–50 steps before forgetting were tried)
const DT_FAIL_CAP: f64 = 0.8;
const DT_FAIL_RELAX: f64 = 1.02;
const DT_FAIL_FORGET: f64 = 10.0;
const DT_FAIL_FORGET_N: usize = 30;

/// Development switch (to compare before and after an improvement): STELLAR_NO_DTCAP=1 disables the memory of Δt failures. Always enabled in wasm
fn no_dt_cap() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("STELLAR_NO_DTCAP").is_ok())
}
pub const NV3: usize = 3 * NV;
/// Fraction at which the luminosity reference switches to the internal luminosity (store_old). Takes effect only when the internal maximum exceeds the reciprocal of this (100 times)
const L_SCALE_INT_FRAC: f64 = 1e-2;
pub const I_LNR: usize = 0;
pub const I_L: usize = 1;
pub const I_LNT: usize = 2;
pub const I_LND: usize = 3;
pub const I_X: usize = 4;

type D1 = Dual<NV>;
type D3 = Dual<NV3>;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub mass_msun: f64,
    /// Initial hydrogen and metal mass fractions
    pub x: f64,
    pub z: f64,
    pub alpha_mlt: f64,
    /// Exponential overshoot parameter (0 for none)
    pub ov_f: f64,
    pub ov_f0: f64,
    /// Overshoot on He-burning convective cores too (experimental; off by default; for studying the duration of the horizontal branch)
    pub ov_he_core: bool,
    /// Determine only the inner edge of convective zones above a shell (ICZ: neither the central convective core nor a convective envelope reaching the surface)
    /// with the Ledoux criterion. Enabled by default
    pub ledoux_icz: bool,
    pub n_cells: usize,
    /// Mass loss (winds.rs; same combination as MIST)
    pub wind: bool,
    /// η of the red giant wind (Reimers). By default it depends on composition (`winds::default_reimers_eta`)
    pub reimers_eta: f64,
    /// Strong L/M-dependent wind of luminous red supergiants (`winds::rsg_high_lm`, Vink & Sabhahit 2023).
    /// Off by default for now, since the iron opacity bump in the envelope cannot be resolved for 20–40 M☉ stars whose envelopes are stripped
    pub rsg_superwind: bool,
    /// MLT++ (Paxton et al. 2013 §7.2; MESA's okay_to_reduce_gradT_excess): in envelopes with large radiation pressure and L close to the Eddington
    /// luminosity, reduce the superadiabaticity ∇_T − ∇_ad of convective zones. To resolve the envelopes of stripped massive stars (iron opacity bump)
    /// Off by default, since convergence fails in yellow supergiants before stripping
    pub mlt_pp: bool,
    /// After the rebuild following stripping, place the outer boundary deeper than the iron opacity bump (`Star::set_deep_boundary`)
    pub wr_deep_bc: bool,
    /// Move the winds of hot stars smoothly from Vink to Sander & Vink 2020 as surface X goes 0.7 → 0.4 (`winds::sander_vink`).
    /// If false, switch to Nugis & Lamers at X = 0.4. Enabled by --superwind of the CLI
    pub wr_sv20: bool,
}

impl Params {
    pub fn new(mass_msun: f64, z: f64) -> Self {
        Self { mass_msun, x: 0.75 - 2.5 * z, z, alpha_mlt: 2.0, ov_f: 0.0, ov_f0: 0.0, ov_he_core: false, ledoux_icz: true, n_cells: 400, wind: true, reimers_eta: crate::winds::default_reimers_eta(z), rsg_superwind: false, mlt_pp: false, wr_deep_bc: true, wr_sv20: false }
    }
}

/// Physical quantities of one cell (T is f64 or Dual)
#[derive(Clone, Copy)]
pub struct Cell<T> {
    pub r: T,
    pub l: T,
    pub ln_t: T,
    pub t: T,
    pub ln_rho: T,
    pub rho: T,
    pub x: [T; NSPEC],
    pub eos: EosResult<T>,
    pub kap: T,
    pub eps_nuc: T,
    /// Thermal neutrino losses [erg/g/s]
    pub eps_nu: T,
    pub dxdt: [T; NSPEC],
}

pub fn eval_cell<T: Real>(micro: &Micro, v: &[T; NV]) -> Cell<T> {
    let x: [T; NSPEC] = std::array::from_fn(|i| v[I_X + i]);
    let zm = micro::metals(&x);
    let eos = micro.eos(v[I_LNT], v[I_LND], x[micro::H1], zm);
    let kap = micro.kappa(v[I_LNT], v[I_LND], x[micro::H1], zm);
    let eps_nu = micro.neutrino(v[I_LNT], v[I_LND], zm);
    let burn = micro.burn(v[I_LNT], v[I_LND], &x);
    Cell {
        r: v[I_LNR].exp(),
        l: v[I_L] * LSUN,
        ln_t: v[I_LNT],
        t: v[I_LNT].exp(),
        ln_rho: v[I_LND],
        rho: v[I_LND].exp(),
        x,
        eos,
        kap,
        eps_nuc: burn.eps_nuc,
        eps_nu,
        dxdt: burn.dxdt,
    }
}

/// Embed a Dual<4> (derivatives with respect to ln T, ln ρ, X_H, Zm) at the proper positions of a Dual<NV>.
/// Since Zm = 1 − X(¹H) − X(³He) − X(⁴He), the derivative with respect to Zm enters these three composition columns with a minus sign
#[inline]
fn embed3(x: &Dual<4>) -> D1 {
    let mut d = [0.0; NV];
    d[I_LNT] = x.d[0];
    d[I_LND] = x.d[1];
    d[I_X + micro::H1] = x.d[2] - x.d[3];
    d[I_X + micro::HE3] = -x.d[3];
    d[I_X + micro::HE4] = -x.d[3];
    D1 { v: x.v, d }
}

/// Faster Dual<NV> version of eval_cell. EOS, opacity and neutrinos depend only on the four variables (ln T, ln ρ, X_H, Zm),
/// so they are computed with Dual<4> and then embedded (faster than carrying the derivatives for 12 variables).
pub fn eval_cell_d1(micro: &Micro, v: &[f64; NV]) -> Cell<D1> {
    let lt = Dual::<4>::var(v[I_LNT], 0);
    let ld = Dual::<4>::var(v[I_LND], 1);
    let xh = Dual::<4>::var(v[I_X + micro::H1], 2);
    let xs: [f64; NSPEC] = std::array::from_fn(|i| v[I_X + i]);
    let zm = Dual::<4>::var(micro::metals(&xs), 3);
    let e3 = micro.eos(lt, ld, xh, zm);
    let k3 = micro.kappa(lt, ld, xh, zm);
    let nu3 = micro.neutrino(lt, ld, zm);
    let vd: [D1; NV] = std::array::from_fn(|i| D1::var(v[i], i));
    let x: [D1; NSPEC] = std::array::from_fn(|i| vd[I_X + i]);
    let burn = micro.burn(vd[I_LNT], vd[I_LND], &x);
    let eos = EosResult {
        p: embed3(&e3.p),
        lnp: embed3(&e3.lnp),
        prad: embed3(&e3.prad),
        e: embed3(&e3.e),
        chi_rho: embed3(&e3.chi_rho),
        chi_t: embed3(&e3.chi_t),
        cp: embed3(&e3.cp),
        grad_ad: embed3(&e3.grad_ad),
        delta: embed3(&e3.delta),
    };
    Cell {
        r: vd[I_LNR].exp(),
        l: vd[I_L] * LSUN,
        ln_t: vd[I_LNT],
        t: vd[I_LNT].exp(),
        ln_rho: vd[I_LND],
        rho: vd[I_LND].exp(),
        x,
        eos,
        kap: embed3(&k3),
        eps_nuc: burn.eps_nuc,
        eps_nu: embed3(&nu3),
        dxdt: burn.dxdt,
    }
}

/// Number type for evaluating the equations: Dual<3NV> when building the Jacobian (cell quantities are lifted from Dual<NV>),
/// f64 when only residual values are needed at line-search trial points (saves the cost of automatic differentiation)
trait EqNum: Real {
    /// Type of the cell quantities
    type C: Real;
    /// Whether derivatives are carried
    const DERIV: bool;
    /// Turn cell quantities into quantities with respect to the variables of the three adjacent cells (slot 0: outer, 1: self, 2: inner)
    fn up(x: &Self::C, slot: usize) -> Self;
}
impl EqNum for D3 {
    type C = D1;
    const DERIV: bool = true;
    #[inline]
    fn up(x: &D1, slot: usize) -> Self {
        D3::lift(x, slot * NV)
    }
}
impl EqNum for f64 {
    type C = f64;
    const DERIV: bool = false;
    #[inline]
    fn up(x: &f64, _slot: usize) -> Self {
        *x
    }
}

/// Linear system of one Newton iteration
struct System {
    a: Vec<[[f64; NV]; NV]>,
    b: Vec<[[f64; NV]; NV]>,
    c: Vec<[[f64; NV]; NV]>,
    f: Vec<[f64; NV]>,
    fmax: f64,
    norm: f64,
}

/// Solver statistics
#[derive(Clone, Debug, Default)]
pub struct StepInfo {
    pub iters: usize,
    pub retries: usize,
    /// Number of equation assemblies in this step (including retries and line searches; a measure of the computational work)
    pub assembles: usize,
    /// Number of residual-only evaluations
    pub residuals: usize,
}

#[derive(Clone)]
pub struct Star {
    pub p: Params,
    pub n: usize,
    pub m_total: f64,
    /// Cell masses [g]
    pub dm: Vec<f64>,
    /// Mass inside face k [g]
    pub m_face: Vec<f64>,
    pub v: Vec<[f64; NV]>,
    pub v_old: Vec<[f64; NV]>,
    /// Mixing coefficient at face k σ_k = (4πr²ρ)² D / dm̄ [g/s] (the value of the previous step is used)
    sigma: Vec<f64>,
    /// Diffusion coefficient D at face k [cm²/s] (for display and diagnostics)
    pub d_mix: Vec<f64>,
    /// Whether face k is inside a convective zone
    pub conv: Vec<bool>,
    /// ∇_rad, ∇_ad and actual ∇ at face k (for display; computed when mixing is updated)
    pub grad_rad: Vec<f64>,
    pub grad_ad: Vec<f64>,
    pub grad_t: Vec<f64>,
    pub age: f64,
    pub dt: f64,
    pub model: usize,
    l_scale: f64,
    /// Maximum internal luminosity × L_SCALE_INT_FRAC [L☉] (updated in store_old; lower bound for l_scale and the size of corrections)
    l_int_ref: f64,
    /// Mesh adjustment (None keeps the zones fixed)
    pub mesh: Option<crate::remesh::MeshCtrl>,
    /// Freeze the composition (no burning or mixing). Used to relax only the structure when rebuilding a ZAHB model
    pub freeze_comp: bool,
    /// Mass-loss rate of the previous step [M☉/yr]
    pub mdot: f64,
    /// Temperature log T_b of the outer boundary (None for the τ = 2/3 gray atmosphere). Set by `set_deep_boundary`
    pub bc_logt: Option<f64>,
    /// Mass [g] that should have been lost to winds but was carried over to the next step because of the limit on surface composition change (WIND_DX_SURF)
    wind_debt: f64,
    /// Mass at the top of the central convective core in the previous step [g] (0 means no convective core; used to limit its growth after He burning)
    core_top: f64,
    /// Mass allowed for the top of the convective core [g]. While the growth limit is active, the allowed growth accumulates across steps
    core_lim: f64,
    /// Cap on Δt [s] determined from Δt values that failed to converge (∞ if none)
    dt_fail_cap: f64,
    /// Number of steps without retries since the cap was set
    dt_fail_ok: usize,
    /// Strength of MLT++ (0 = none, 1 = full). Determined from the structure at the start of a step and kept fixed during the iterations
    pub gradt_excess_alpha: f64,
    /// Cumulative number of equation assemblies
    pub n_assemble: std::cell::Cell<usize>,
    /// Cumulative number of residual-only evaluations (line-search trial points)
    pub n_resid: std::cell::Cell<usize>,
}

impl Star {
    /// Change the mass. The mass of every zone is scaled by the same ratio f, keeping the mass coordinate q = m/M, and the structure
    /// is moved by the homologous transformation that keeps the central temperature (r ∝ f, ρ ∝ f⁻², T constant, L ∝ f²). This state is then
    /// stored again as "the state of the previous step". Otherwise the −T ds/dt term of the energy equation
    /// picks up the difference from the structure with the old mass, jumps strongly, and the Newton method does not converge.
    pub fn rescale_mass(&mut self, m_new_msun: f64, micro: &Micro) {
        let f = m_new_msun * MSUN / self.m_total;
        self.dm.iter_mut().for_each(|x| *x *= f);
        self.m_face.iter_mut().for_each(|x| *x *= f);
        self.m_total *= f;
        self.p.mass_msun = m_new_msun;
        let lf = f.ln();
        for v in self.v.iter_mut() {
            v[I_LNR] += lf;
            v[I_LND] -= 2.0 * lf;
            v[I_L] *= f * f;
        }
        self.store_old(micro);
    }

    /// Pre-MS initial model of any mass.
    /// For massive stars, the polytrope guess and the surface boundary condition disagree strongly, and the Newton method does not converge.
    /// So a model is built at a mass that converges (M_SEED), and the mass is increased by at most 10% per step
    /// up to the target mass (a continuation method with the same idea as MESA's relax_mass). Finally the age and model number are reset to 0.
    pub fn pre_ms_auto(p: Params, tc_guess: f64, micro: &Micro) -> Result<Self, String> {
        const M_SEED: f64 = 5.0;
        const SEED_TC: f64 = 8e6;
        if p.mass_msun <= M_SEED {
            return Ok(Self::pre_ms(p, tc_guess));
        }
        let target = p.mass_msun;
        // the seed is made compact with a high central temperature (8×10⁶ K). Adding mass to an inflated pre-main-sequence star at 1.5×10⁶ K
        // makes the Newton method fail in the H ionization layer of the radiation-pressure-dominated envelope (15 M☉ and above).
        // Massive stars are indeed born with hardly any of this inflated phase.
        let _ = tc_guess;
        // winds and mesh adjustment are turned off during the continuation (the mass is rewritten from outside, and both would interfere)
        let mut s = Self::pre_ms(Params { mass_msun: M_SEED, wind: false, ..p }, SEED_TC);
        let mesh = s.mesh.take();
        let dt_cap = 1e3 * SECYER;
        for _ in 0..5 {
            s.step(micro).map_err(|e| format!("relaxation of the initial model: {e}"))?;
            s.dt = s.dt.min(dt_cap);
        }
        // on failure, restore the state and halve the mass increment (shrinking Δt makes the energy equation stiffer and is counterproductive)
        // If the increment becomes too small, advance time a few steps at that mass to let the structure settle, restore the increment and
        // retry (up to RESCUES times). For 20–40 M☉ at Z = 0.0001, the envelope right after adding mass did not match the composition,
        // and it did not converge even with reduced increments. It does not act for stars that pass with the current procedure
        const RESCUES: usize = 8;
        let mut rescues = 0;
        let mut fm: f64 = 1.1;
        while s.p.mass_msun < target {
            let backup = s.clone();
            let m = (s.p.mass_msun * fm).min(target);
            s.rescale_mass(m, micro);
            s.dt = s.dt.clamp(1.0 * SECYER, dt_cap);
            if s.try_step(micro).is_some() {
                fm = (1.0 + (fm - 1.0) * 1.5).min(1.1);
            } else {
                s = backup;
                fm = 1.0 + (fm - 1.0) * 0.5;
                if fm < 1.002 {
                    if rescues >= RESCUES {
                        return Err(format!("no convergence while increasing the mass to {m:.2} M☉"));
                    }
                    rescues += 1;
                    for _ in 0..5 {
                        s.step(micro).map_err(|e| format!("relaxation while increasing the mass to {:.2} M☉: {e}", s.p.mass_msun))?;
                        s.dt = s.dt.min(dt_cap);
                    }
                    fm = 1.02;
                }
            }
        }
        for _ in 0..3 {
            s.step(micro).map_err(|e| format!("relaxation of the initial model: {e}"))?;
        }
        s.p.wind = p.wind;
        s.mesh = mesh;
        s.age = 0.0;
        s.model = 0;
        Ok(s)
    }

    /// Build the pre-MS initial model (n = 1.5 polytrope, fully convective)
    pub fn pre_ms(p: Params, tc_guess: f64) -> Self {
        let n = p.n_cells;
        let m_total = p.mass_msun * MSUN;
        // mass coordinates of the faces: fine in q^(2/3) (≈ r²) near the center and in log(1-q) near the surface.
        // The outermost zone is 10⁻¹² M. The atmospheric boundary condition (τ = 2/3) assumes that the outer zone lies just below
        // the photosphere, so making it thicker shifts the surface temperature (with 10⁻⁹ M the Teff of 1 M☉ dropped by 0.1 dex)
        let q_out = 1.0 - 1e-12;
        let fmesh = |q: f64| 8.0 * q.powf(2.0 / 3.0) - (1.0 - q + 1e-13).log10();
        let (f0, f1) = (fmesh(0.0), fmesh(q_out));
        let mut q_face = vec![0.0; n + 1];
        for k in 0..=n {
            let target = f1 - (f1 - f0) * k as f64 / n as f64;
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if fmesh(mid) < target {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            q_face[k] = 0.5 * (lo + hi);
        }
        q_face[0] = 1.0;
        q_face[n] = 0.0;
        let m_face: Vec<f64> = (0..n).map(|k| q_face[k] * m_total).collect();
        let dm: Vec<f64> = (0..n).map(|k| (q_face[k] - q_face[k + 1]) * m_total).collect();

        // n = 1.5 polytrope
        let le = LaneEmden::solve(1.5, 1e-4);
        let mu = 1.0 / (2.0 * p.x + 0.75 * (1.0 - p.x - p.z) + 0.5 * p.z);
        // instead of P_c/ρ_c = (4π/(n+1)) G ρ_c..., determine R from P_c = W G M²/R⁴ and ρ_c = (ρc/ρ̄)·3M/(4πR³)
        // so that T_c = μ m_u P_c/(k ρ_c) holds
        let w15 = 1.0 / (4.0 * PI * (1.5 + 1.0) * le.dtheta.last().unwrap().powi(2));
        let cc = le.central_condensation();
        let r_tot = w15 * G * m_total * 4.0 * PI / (3.0 * cc) * mu * M_U / (K_B * tc_guess);
        let rho_c = cc * 3.0 * m_total / (4.0 * PI * r_tot.powi(3));
        let p_c = w15 * G * m_total * m_total / r_tot.powi(4);
        // look up ξ(q) from the table of q(ξ)
        let qs: Vec<f64> = (0..le.xi.len()).map(|i| -le.xi[i].powi(2) * le.dtheta[i] / le.omega).collect();
        let xi_of_q = |q: f64| -> (f64, f64) {
            let j = qs.partition_point(|&v| v < q).clamp(1, qs.len() - 1);
            let w = ((q - qs[j - 1]) / (qs[j] - qs[j - 1]).max(1e-300)).clamp(0.0, 1.0);
            (le.xi[j - 1] + w * (le.xi[j] - le.xi[j - 1]), le.theta[j - 1] + w * (le.theta[j] - le.theta[j - 1]))
        };
        let teff0 = 4000.0;
        let l_tot = 4.0 * PI * r_tot * r_tot * SIGMA_SB * teff0.powi(4);

        // composition (same breakdown as the MESA reference runs)
        let mut x0 = [0.0; NSPEC];
        let fz = [0.17234, 0.050517, 0.46903, 0.10425]; // fractions of C12, N14, O16, Ne20 in Z
        x0[micro::H1] = p.x;
        x0[micro::HE3] = 2.884e-5;
        x0[micro::C12] = fz[0] * p.z;
        x0[micro::N14] = fz[1] * p.z;
        x0[micro::O16] = fz[2] * p.z;
        x0[micro::NE20] = fz[3] * p.z;
        x0[micro::MG24] = p.z * (1.0 - fz.iter().sum::<f64>());
        x0[micro::HE4] = 1.0 - x0.iter().sum::<f64>();

        let mut v = vec![[0.0; NV]; n];
        for k in 0..n {
            let (xi_f, _) = xi_of_q(q_face[k]);
            let qc = 0.5 * (q_face[k] + q_face[k + 1]);
            let (_, th) = xi_of_q(qc);
            let th = th.max(1e-6);
            let rho = rho_c * th.powf(1.5);
            let pres = p_c * th.powf(2.5);
            let t = (mu * M_U * pres / (K_B * rho)).max(teff0);
            v[k][I_LNR] = (r_tot * xi_f / le.xi1).max(1e5).ln();
            v[k][I_L] = l_tot / LSUN * q_face[k];
            v[k][I_LNT] = t.ln();
            v[k][I_LND] = rho.ln();
            for i in 0..NSPEC {
                v[k][I_X + i] = x0[i];
            }
        }
        let mut s = Self {
            p,
            n,
            m_total,
            dm,
            m_face,
            v: v.clone(),
            v_old: v,
            sigma: vec![0.0; n],
            d_mix: vec![0.0; n],
            conv: vec![false; n],
            grad_rad: vec![0.0; n],
            grad_ad: vec![0.0; n],
            grad_t: vec![0.0; n],
            age: 0.0,
            dt: 1e2 * SECYER,
            model: 0,
            l_scale: l_tot,
            l_int_ref: 0.0,
            mesh: Some(crate::remesh::MeshCtrl::default()),
            freeze_comp: false,
            mdot: 0.0,
            bc_logt: None,
            wind_debt: 0.0,
            core_top: 0.0,
            core_lim: 0.0,
            dt_fail_cap: f64::INFINITY,
            dt_fail_ok: 0,
            gradt_excess_alpha: 0.0,
            n_assemble: std::cell::Cell::new(0),
            n_resid: std::cell::Cell::new(0),
        };
        s.sigma = vec![1e30; n]; // initially regarded as fully convective and mixed throughout
        s.sigma[0] = 0.0;
        s
    }

    /// Weights of the outer cell k-1 and inner cell k of face k (interpolation by dm, as in MESA)
    #[inline]
    fn face_alpha(&self, k: usize) -> f64 {
        self.dm[k] / (self.dm[k - 1] + self.dm[k])
    }

    /// Residuals of the equations of cell k (Dual<3NV>: variables are [cell k-1, cell k, cell k+1])
    fn equations<E: EqNum>(&self, micro: &Micro, cells: &[Cell<E::C>], k: usize) -> [E; NV] {
        let n = self.n;
        let up = |x: &E::C, slot: usize| E::up(x, slot);
        let c = &cells[k];
        let dt = self.dt;
        let mut res = [E::cst(0.0); NV];

        // --- E0 volume ---
        let r_k = up(&c.r, 1);
        let r_in = if k + 1 < n { up(&cells[k + 1].r, 2) } else { E::cst(0.0) };
        let rho = up(&c.rho, 1);
        res[0] = (r_k.powi(3) - r_in.powi(3)) * rho * (4.0 * PI / 3.0 / self.dm[k]) - 1.0;
        // in thin zones the difference of r³ approaches the rounding error (ulp) of ln r, and the residual has a floor of 3·ulp(ln r)/Δln r
        // (about 10⁻⁵ in the surface zones of giants). In zones where this floor exceeds 10⁻⁸, the residual is normalized by that ratio.
        // This only rescales the row, so the Newton correction is unchanged, and the convergence test respects the limit of precision
        if k + 1 < n {
            let (a, b) = (self.v[k][I_LNR], self.v[k + 1][I_LNR]);
            let floor = 3.0 * f64::EPSILON * a.abs().max(b.abs()) / (a - b).abs().max(1e-300);
            if floor > 1e-8 {
                res[0] = res[0] * (1e-8 / floor);
            }
        }

        // --- E1 energy ---
        let l_k = up(&c.l, 1);
        let l_in = if k + 1 < n { up(&cells[k + 1].l, 2) } else { E::cst(0.0) };
        let e = up(&c.eos.e, 1);
        let p_k = up(&c.eos.p, 1);
        let rho_old = self.v_old[k][I_LND].exp();
        // The previous internal energy is evaluated at "the previous T and ρ with the new composition" (e(T_old, ρ_old, X)), so that the change
        // of internal energy due to composition changes is not counted as a heat source: nuclear energy release is already in ε_nuc through Q values,
        // and mixing only moves heat between zones. Counting it made (e − e_old)/Δt grow inversely with Δt when a zone at a convective boundary
        // had its composition replaced, getting worse as Δt shrank until convergence failed (late core He burning of 6 and 8 M☉).
        // A first-order expansion e_old + ∂e/∂X·ΔX left second-order errors in zones where mixing changes Zm by as much as 0.3, with the same breakdown
        let xo = &self.v_old[k];
        let (xh_v, zm_v) =
            (c.x[micro::H1].val(), 1.0 - c.x[micro::H1].val() - c.x[micro::HE3].val() - c.x[micro::HE4].val());
        let e_old = if E::DERIV {
            let eo = micro
                .eos(
                    Dual::<4>::constant(xo[I_LNT]),
                    Dual::<4>::constant(xo[I_LND]),
                    Dual::<4>::var(xh_v, 2),
                    Dual::<4>::var(zm_v, 3),
                )
                .e;
            let zm_new = up(&c.x[micro::H1], 1) * -1.0 - up(&c.x[micro::HE3], 1) - up(&c.x[micro::HE4], 1) + 1.0;
            (up(&c.x[micro::H1], 1) - xh_v) * eo.d[2] + (zm_new - zm_v) * eo.d[3] + eo.v
        } else {
            E::cst(micro.eos(xo[I_LNT], xo[I_LND], xh_v, zm_v).e)
        };
        let eps_grav = -(e - e_old) / dt - p_k * (rho.recip() - 1.0 / rho_old) / dt;
        let eps = up(&c.eps_nuc, 1) - up(&c.eps_nu, 1) + eps_grav;
        res[1] = (l_k - l_in - eps * self.dm[k]) / self.l_scale;

        // --- E2, E3 hydrostatic equilibrium and temperature gradient (face k) ---
        let m = if k == 0 { self.m_total } else { self.m_face[k] };
        let lnp_k = up(&c.eos.lnp, 1);
        let lnt_k = up(&c.ln_t, 1);
        let (lnp_out, lnt_out, p_f, t_f, rho_f, kap_f, cp_f, gad_f, del_f, dm_bar) = if k == 0 {
            // atmosphere: T = Teff at τ = 2/3, P = (2/3) g / κ (Eddington gray atmosphere, κ fixed at the value of the surface cell)
            let kap = up(&c.kap, 1);
            let grav = r_k.powi(2).recip() * (G * m);
            let (lnp_s, lnt_s) = if let Some(tb) = self.bc_logt {
                // deep boundary: fix the boundary temperature at T_b and replace the layers outside it with a gray atmosphere
                // T⁴ = ¾ T★⁴ (τ + ⅔) (T★ is the temperature from the boundary radius and luminosity) and hydrostatic equilibrium dP/dτ = g/κ.
                // τ_b = (4/3)(T_b/T★)⁴ − ⅔, P_b = τ_b g/κ + P_rad(τ = 0) (P_rad(0) = (2/3) L/(4π r² c))
                let t_star = micro::teff(l_k, r_k);
                let tau_b = (t_star.recip() * 10f64.powf(tb)).powi(4) * (4.0 / 3.0) - 2.0 / 3.0;
                let tau_b = if tau_b.val() < 2.0 / 3.0 { E::cst(2.0 / 3.0) } else { tau_b };
                let p_rad0 = l_k / (r_k.powi(2) * (6.0 * PI * C));
                ((grav / kap * tau_b + p_rad0).ln(), E::cst(tb * std::f64::consts::LN_10))
            } else {
                ((grav / kap * (2.0 / 3.0)).ln(), micro::teff(l_k, r_k).ln())
            };
            (
                lnp_s,
                lnt_s,
                p_k,
                up(&c.t, 1),
                rho,
                kap,
                up(&c.eos.cp, 1),
                up(&c.eos.grad_ad, 1),
                up(&c.eos.delta, 1),
                0.5 * self.dm[0],
            )
        } else {
            let o = &cells[k - 1];
            let a = self.face_alpha(k);
            let mix = |x: &E::C, y: &E::C| up(x, 0) * a + up(y, 1) * (1.0 - a);
            (
                up(&o.eos.lnp, 0),
                up(&o.ln_t, 0),
                mix(&o.eos.p, &c.eos.p),
                mix(&o.t, &c.t),
                mix(&o.rho, &c.rho),
                mix(&o.kap, &c.kap),
                mix(&o.eos.cp, &c.eos.cp),
                mix(&o.eos.grad_ad, &c.eos.grad_ad),
                mix(&o.eos.delta, &c.eos.delta),
                0.5 * (self.dm[k - 1] + self.dm[k]),
            )
        };
        res[2] = lnp_out - lnp_k + r_k.powi(4).recip() / p_f * (G * m * dm_bar / (4.0 * PI));
        let grav = r_k.powi(2).recip() * (G * m);
        let grad_rad = kap_f * l_k * p_f * 3.0 / (t_f.powi(4) * (16.0 * PI * A_RAD * C * G * m));
        let (grad, _) = micro::mlt(grad_rad, gad_f, t_f, rho_f, p_f, cp_f, del_f, kap_f, grav, self.p.alpha_mlt);
        let grad = self.gradt_excess(grad, gad_f, t_f.val());
        res[3] = lnt_out - lnt_k - grad * (lnp_out - lnp_k);

        // --- E4.. composition ---
        let s_out = if k > 0 { self.sigma[k] } else { 0.0 };
        let s_in = if k + 1 < n { self.sigma[k + 1] } else { 0.0 };
        // in convective zones Δt·σ/dm can exceed 10²⁰, and as is, cancellation between large terms keeps
        // the residual from dropping below about 10⁻⁵. σ is constant during a step, so the whole equation
        // is divided by 1 + Δt(σ_out + σ_in)/dm to equalize magnitudes (the solution is unchanged).
        let scale = 1.0 / (1.0 + dt * (s_out + s_in) / self.dm[k]);
        if self.freeze_comp {
            for i in 0..NSPEC {
                res[I_X + i] = up(&c.x[i], 1) - self.v_old[k][I_X + i];
            }
            return res;
        }
        for i in 0..NSPEC {
            let xk = up(&c.x[i], 1);
            let xo = if k > 0 { up(&cells[k - 1].x[i], 0) } else { xk };
            let xi = if k + 1 < n { up(&cells[k + 1].x[i], 2) } else { xk };
            let flux = (xo - xk) * s_out - (xk - xi) * s_in;
            res[I_X + i] =
                (xk - self.v_old[k][I_X + i] - up(&c.dxdt[i], 1) * dt - flux * (dt / self.dm[k])) * scale;
        }
        res
    }

    /// Assemble the residuals F and the Jacobian blocks (A: outer zone, B: self, C: inner zone) at the current variables v.
    /// None if any residual is non-finite.
    fn assemble(&self, micro: &Micro) -> Option<System> {
        let n = self.n;
        self.n_assemble.set(self.n_assemble.get() + 1);
        let t_eval = Timer::start();
        // evaluate the physical quantities of each cell as Dual<NV> (with derivatives with respect to the cell's variables)
        let cells: Vec<Cell<D1>> = (0..n).map(|k| eval_cell_d1(micro, &self.v[k])).collect();
        t_eval.stop(0);
        let t_eq = Timer::start();
        let mut sys = System {
            a: vec![[[0.0; NV]; NV]; n],
            b: vec![[[0.0; NV]; NV]; n],
            c: vec![[[0.0; NV]; NV]; n],
            f: vec![[0.0; NV]; n],
            fmax: 0.0,
            norm: 0.0,
        };
        for k in 0..n {
            let eq: [D3; NV] = self.equations(micro, &cells, k);
            for i in 0..NV {
                if !eq[i].v.is_finite() {
                    if std::env::var("STELLAR_DEBUG").is_ok() {
                        let c = &cells[k];
                        eprintln!(
                            "  non-finite residual: cell {k} eq {i} = {}  v = {:?}  e {} p {} kap {} eps_nuc {} eps_nu {} v_old {:?}",
                            eq[i].v, self.v[k], c.eos.e.v, c.eos.p.v, c.kap.v, c.eps_nuc.v, c.eps_nu.v, self.v_old[k]
                        );
                    }
                    t_eq.stop(1);
                    return None;
                }
                sys.f[k][i] = eq[i].v;
                sys.fmax = sys.fmax.max(eq[i].v.abs());
                sys.norm += eq[i].v * eq[i].v;
                for j in 0..NV {
                    sys.a[k][i][j] = eq[i].d[j];
                    sys.b[k][i][j] = eq[i].d[NV + j];
                    sys.c[k][i][j] = eq[i].d[2 * NV + j];
                }
            }
        }
        t_eq.stop(1);
        Some(sys)
    }

    /// Compute only the sum of squares and maximum of the residuals at the current variables v (for line-search trial points; several times faster
    /// than assemble since there is no automatic differentiation). None if any residual is non-finite
    fn residual(&self, micro: &Micro) -> Option<(f64, f64)> {
        let n = self.n;
        self.n_resid.set(self.n_resid.get() + 1);
        let cells: Vec<Cell<f64>> = (0..n).map(|k| eval_cell(micro, &self.v[k])).collect();
        let (mut norm, mut fmax) = (0.0, 0.0f64);
        for k in 0..n {
            let eq: [f64; NV] = self.equations(micro, &cells, k);
            for x in eq {
                if !x.is_finite() {
                    return None;
                }
                fmax = fmax.max(x.abs());
                norm += x * x;
            }
        }
        Some((norm, fmax))
    }

    /// Solve one step with the Newton method. Some(iteration count) if it converges
    ///
    /// For a trial point accepted by the line search, the equations and Jacobian assembled to evaluate the residual
    /// are reused in the next iteration as they are (assembly dominates the time of an iteration, so this avoids doing it twice).
    fn solve_step(&mut self, micro: &Micro, max_iter: usize) -> Option<usize> {
        let n = self.n;
        let mut sys = self.assemble(micro)?;
        for iter in 1..=max_iter {
            let fmax = sys.fmax;
            // STELLAR_JACCHECK=<model>[:<iteration>] for that model only (empty means all models; the default iteration is 3)
            if let Ok(spec) = std::env::var("STELLAR_JACCHECK") {
                let mut it = spec.split(':');
                let m: Option<usize> = it.next().and_then(|x| x.parse().ok());
                let want_iter: usize = it.next().and_then(|x| x.parse().ok()).unwrap_or(3);
                if iter == want_iter && m.map_or(true, |m| m == self.model) {
                    let cells: Vec<Cell<D1>> = (0..n).map(|k| eval_cell_d1(micro, &self.v[k])).collect();
                    eprintln!("   JAC model {} iter {iter}", self.model);
                    self.jacobian_check(micro, &cells, 0);
                }
            }
            let t_lin = Timer::start();
            let dxr = solve_block_tridiag(&sys.a, &sys.b, &sys.c, &sys.f);
            t_lin.stop(2);
            let Some(dx) = dxr else {
                if std::env::var("STELLAR_DEBUG").is_ok() {
                    eprintln!("  linear solver failed (iter {iter}, |F|max={fmax:.3e})");
                }
                return None;
            };
            if std::env::var("STELLAR_LINCHECK").is_ok() {
                let mut emax: f64 = 0.0;
                for k in 0..n {
                    for i in 0..NV {
                        let mut s = -sys.f[k][i];
                        for j in 0..NV {
                            s += sys.b[k][i][j] * dx[k][j];
                            if k > 0 {
                                s += sys.a[k][i][j] * dx[k - 1][j];
                            }
                            if k + 1 < n {
                                s += sys.c[k][i][j] * dx[k + 1][j];
                            }
                        }
                        emax = emax.max(s.abs());
                    }
                }
                eprintln!("   LIN |Jδ-F|max = {emax:.3e}  (|F|max {fmax:.3e})");
            }
            // size of the corrections (absolute for ln quantities, relative to the surface luminosity for ℓ, absolute for X)
            let lsurf = self.v[0][I_L].abs().max(self.l_int_ref).max(1e-3);
            let mut corr: f64 = 0.0;
            let mut big: f64 = 0.0;
            for k in 0..n {
                for i in 0..NV {
                    let s = if i == I_L { lsurf } else { 1.0 };
                    corr = corr.max((dx[k][i] / s).abs());
                    if i == I_LNR || i == I_LNT || i == I_LND {
                        big = big.max(dx[k][i].abs());
                    }
                }
            }
            if !corr.is_finite() {
                return None;
            }
            // Convergence: the corrections are small enough and so are the residuals.
            // In extremely thin surface cells (dm ~ 1e-12 M), the difference of r³ built from radii stored as ln r
            // has a precision floor (ulp(ln r)/Δln r), and the residual levels off at 1e-6–1e-5 (higher for more massive stars).
            // Once the corrections are down at the rounding level (1e-10) nothing improves further, so residuals up to 1e-3 are allowed.
            // Also, for massive stars (L ~ 10⁵ L☉) the error floor from the condition number of the linear equations is about 1e-6,
            // and corrections and residuals can keep fluctuating there. From the fourth iteration on, both below 1e-5 count as converged
            // (comparable to MESA's default tolerance tol_correction_norm = 3e-5).
            let converged = (corr < 1e-7 && (fmax < 1e-6 || (corr < 1e-10 && fmax < 1e-3)))
                || (iter >= 4 && corr < 1e-5 && fmax < 1e-5);

            // Limit how far ln quantities can move in one correction, and halve the step if the sum of squared residuals
            // does not decrease (backtracking line search)
            let mut lambda = (0.5 / big.max(1e-30)).min(1.0);
            let v0 = self.v.clone();
            // debugging: STELLAR_LSPROBE=<model>:<iteration> prints the sum of squared residuals along the Newton direction for each λ
            // (if the Jacobian is correct, norm/norm0 ≈ (1 − λ)² for small λ)
            if let Ok(spec) = std::env::var("STELLAR_LSPROBE") {
                if let Some((m, it)) = spec.split_once(':') {
                    if m.parse::<usize>().ok() == Some(self.model) && it.parse::<usize>().ok() == Some(iter) {
                        let lsurf = self.v[0][I_L].abs().max(1e-3);
                        let mut top: Vec<(f64, usize, usize)> = Vec::new();
                        for k in 0..n {
                            for i in 0..4 {
                                let sc = if i == I_L { lsurf } else { 1.0 };
                                top.push(((dx[k][i] / sc).abs(), k, i));
                            }
                        }
                        top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                        for &(d, k, i) in top.iter().take(12) {
                            eprintln!(
                                "   PROBE dx cell {k} var {i} = {d:.3e}  (logT {:.3} logρ {:.3} L {:.4e} conv {} ∇rad {:.4} ∇ad {:.4} ∇ {:.4})",
                                v0[k][I_LNT] / std::f64::consts::LN_10, v0[k][I_LND] / std::f64::consts::LN_10, v0[k][I_L],
                                self.conv[k] as u8, self.grad_rad[k], self.grad_ad[k], self.grad_t[k]
                            );
                        }
                        let mut l = 1.0f64;
                        while l > 1e-5 {
                            for k in 0..n {
                                for i in 0..NV {
                                    self.v[k][i] = v0[k][i] - l * dx[k][i];
                                }
                            }
                            if let Some((norm, fm)) = self.residual(micro) {
                                eprintln!(
                                    "   PROBE λ={l:.3e} norm/norm0={:.6e} (1-λ)²={:.6e} |F|max={fm:.3e}",
                                    norm / sys.norm,
                                    (1.0 - l) * (1.0 - l)
                                );
                            } else {
                                eprintln!("   PROBE λ={l:.3e} non-finite");
                            }
                            l *= 0.5;
                        }
                        self.v = v0.clone();
                    }
                }
            }
            // residuals at trial points are computed in f64 (residual), and the Jacobian is assembled only at the trial point finally taken
            let mut next_ok = false;
            for _ in 0..6 {
                for k in 0..n {
                    for i in 0..NV {
                        self.v[k][i] = v0[k][i] - lambda * dx[k][i];
                    }
                }
                if converged {
                    // converged, so add the last correction and finish (no assembly needed)
                    return Some(iter);
                }
                let t_ls = Timer::start();
                let trial = self.residual(micro);
                t_ls.stop(3);
                // when the correction is small (quadratic convergence regime), the Newton step is accepted as is even if the residual grows
                let accept_anyway = corr < 1e-2 && lambda == 1.0;
                match trial {
                    Some((norm, _)) if accept_anyway || norm < sys.norm * (1.0 - 1e-4 * lambda) => {
                        next_ok = true;
                        break;
                    }
                    Some((norm, _)) => {
                        if std::env::var("STELLAR_LSDEBUG").is_ok() {
                            eprintln!("   LS lambda={lambda:.3} norm={norm:.3e} (norm0 {:.3e})", sys.norm);
                        }
                        // if all six attempts fail, continue from the last trial point (as before)
                        next_ok = true;
                        lambda *= 0.5;
                    }
                    None => {
                        next_ok = false;
                        lambda *= 0.5;
                    }
                }
            }
            if std::env::var("STELLAR_DEBUG").is_ok() {
                let (mut kf, mut ef, mut kc, mut vc, mut cm) = (0, 0, 0, 0, 0.0f64);
                for k in 0..n {
                    for i in 0..NV {
                        if sys.f[k][i].abs() >= fmax {
                            (kf, ef) = (k, i);
                        }
                        if dx[k][i].abs() > cm {
                            (kc, vc, cm) = (k, i, dx[k][i].abs());
                        }
                    }
                }
                if std::env::var("STELLAR_CELLDUMP").is_ok() && iter >= 7 {
                    for k in kf.saturating_sub(2)..(kf + 3).min(n) {
                        let r = v0[k][I_LNR];
                        let ri = if k + 1 < n { v0[k + 1][I_LNR] } else { f64::NEG_INFINITY };
                        eprintln!(
                            "     k={k} dm={:.4e} lnr={r:.10} dlnr={:.3e} lnrho={:.5} lnT={:.5} L={:.5} X={:.4} F={:?}",
                            self.dm[k], r - ri, v0[k][I_LND], v0[k][I_LNT], v0[k][I_L], v0[k][I_X],
                            sys.f[k].iter().map(|x| format!("{x:.1e}")).collect::<Vec<_>>()
                        );
                    }
                }
                eprintln!(
                    "  iter {iter:2}  |F|max={fmax:.3e} (cell {kf}, eq {ef})  |dx|max={corr:.3e} (cell {kc}, var {vc})  lambda={lambda:.2}  logT={:.3} logRho={:.3}",
                    v0[kf][I_LNT] / std::f64::consts::LN_10,
                    v0[kf][I_LND] / std::f64::consts::LN_10
                );
            }
            // assemble the Jacobian at the trial point taken (v is there). Fail if the residual at the last trial point is non-finite
            if !next_ok {
                return None;
            }
            sys = self.assemble(micro)?;
        }
        None
    }

    /// Debugging: compare the automatic-differentiation Jacobian with central differences in all cells and print the elements that deviate most
    fn jacobian_check(&self, micro: &Micro, cells: &[Cell<D1>], _center: usize) {
        let mk = |v: &[f64; NV]| {
            let vd: [D1; NV] = std::array::from_fn(|i| D1::var(v[i], i));
            eval_cell(micro, &vd)
        };
        let mut cp = cells.to_vec();
        let mut worst: Vec<(f64, String)> = Vec::new();
        // STELLAR_JACCHECK_CELLS=<first>-<last> restricts the zones examined
        let (k_lo, k_hi) = std::env::var("STELLAR_JACCHECK_CELLS")
            .ok()
            .and_then(|r| r.split_once('-').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))))
            .unwrap_or((0usize, self.n - 1));
        for kk in k_lo..=k_hi.min(self.n - 1) {
            for j in 0..NV {
                let h = 1e-7 * self.v[kk][j].abs().max(1e-4);
                let mut vp = self.v[kk];
                vp[j] += h;
                cp[kk] = mk(&vp);
                let ks: Vec<usize> = (kk.saturating_sub(1)..(kk + 2).min(self.n)).collect();
                let ep: Vec<_> = ks.iter().map(|&k| self.equations::<D3>(micro, &cp, k)).collect();
                vp[j] -= 2.0 * h;
                cp[kk] = mk(&vp);
                let em: Vec<_> = ks.iter().map(|&k| self.equations::<D3>(micro, &cp, k)).collect();
                cp[kk] = cells[kk];
                for (t, &k) in ks.iter().enumerate() {
                    let eq = self.equations::<D3>(micro, cells, k);
                    let slot = kk + 1 - k;
                    for i in 0..NV {
                        let num = (ep[t][i].v - em[t][i].v) / (2.0 * h);
                        let ana = eq[i].d[slot * NV + j];
                        let err = (num - ana).abs();
                        let scale = num.abs() + ana.abs() + 1e-30;
                        if err > 1e-3 * scale && err > 1e-6 {
                            worst.push((err, format!("cell {k} eq {i} <- cell {kk} var {j}: dual={ana:.5e} fd={num:.5e}")));
                        }
                    }
                }
            }
        }
        worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (_, m) in worst.iter().take(15) {
            eprintln!("   JAC {m}");
        }
        eprintln!("   JAC total {}", worst.len());
    }

    /// After convergence, update the mixing coefficients (convection + overshoot) used in the next step
    fn update_mixing(&mut self, micro: &Micro) {
        let n = self.n;
        let cells: Vec<Cell<f64>> = (0..n).map(|k| eval_cell(micro, &self.v[k])).collect();
        let mut d = vec![0.0; n];
        let mut conv = vec![false; n];
        let mut hp = vec![0.0; n];
        let mut rf = vec![0.0; n];
        let mut rho_face = vec![0.0; n];
        let (mut g_rad, mut g_ad, mut g_t) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut del_f = vec![1.0; n];
        for k in 1..n {
            let (o, c) = (&cells[k - 1], &cells[k]);
            let a = self.face_alpha(k);
            let mix = |x: f64, y: f64| x * a + y * (1.0 - a);
            let m = self.m_face[k];
            let r = c.r;
            let (p, t, rho, kap) = (mix(o.eos.p, c.eos.p), mix(o.t, c.t), mix(o.rho, c.rho), mix(o.kap, c.kap));
            let grav = G * m / (r * r);
            let grad_rad = 3.0 * kap * c.l * p / (t.powi(4) * 16.0 * PI * A_RAD * C * G * m);
            let (gad, cp, del) =
                (mix(o.eos.grad_ad, c.eos.grad_ad), mix(o.eos.cp, c.eos.cp), mix(o.eos.delta, c.eos.delta));
            let (gt, vc) = micro::mlt(grad_rad, gad, t, rho, p, cp, del, kap, grav, self.p.alpha_mlt);
            let gt = self.gradt_excess(gt, gad, t);
            g_rad[k] = grad_rad;
            g_ad[k] = gad;
            del_f[k] = del;
            g_t[k] = gt;
            hp[k] = p / (rho * grav);
            rf[k] = r;
            rho_face[k] = rho;
            if grad_rad > gad {
                conv[k] = true;
                d[k] = (vc * self.p.alpha_mlt * hp[k] / 3.0).max(1e2);
            }
        }
        // The inner edge of convective zones above a shell (ICZ) is determined with the Ledoux criterion. Within the hydrogen gradient
        // left behind by the receding main-sequence convective core, the Schwarzschild criterion has no stable position for the edge, and how far the ICZ
        // eats into the He core changed with timestep and mesh (solar-metallicity 15–16 M☉ stars switched between "staying red", "loop"
        // and "ignition in the gap" every time the steps changed). From the inner edge outward, faces not satisfying ∇rad > ∇ad + ∇μ/δ are removed from convection.
        // ∇μ is smoothed over ICZ_LEDOUX_W zones on each side (a difference between neighbors becomes infinitely large at the step at the edge of a mixed layer
        // and depends on the mesh; the same idea as MESA's num_cells_for_smooth_gradL_composition_term).
        // Not applied to the central convective core or to convective envelopes reaching the surface: applied at the base of the envelope,
        // the composition step at the base of the mixed envelope is always judged stable, the first dredge-up stops, and the blue loops of 6 and 9 M☉ disappeared
        if self.p.ledoux_icz {
            let lnmu: Vec<f64> = (0..n)
                .map(|k| {
                    let mut s = 0.0;
                    for i in 0..NSPEC {
                        s += self.v[k][I_X + i] * (micro::Z_ION[i] + 1.0) / micro::A_ION[i];
                    }
                    -s.max(1e-30).ln()
                })
                .collect();
            let lnp: Vec<f64> = cells.iter().map(|c| c.eos.p.ln()).collect();
            let grad_mu = |k: usize| -> f64 {
                let ko = (k - 1).saturating_sub(ICZ_LEDOUX_W - 1);
                let ki = (k + ICZ_LEDOUX_W - 1).min(n - 1);
                let dp = lnp[ki] - lnp[ko];
                if dp.abs() < 1e-12 { 0.0 } else { ((lnmu[ki] - lnmu[ko]) / dp).max(0.0) }
            };
            let mut k = 1;
            while k < n {
                if !conv[k] {
                    k += 1;
                    continue;
                }
                let ka = k;
                while k < n && conv[k] {
                    k += 1;
                }
                let kb = k - 1;
                // exclude the central convective core and convective envelopes reaching near the surface (within 1 % of the total mass)
                if kb == n - 1 || self.m_face[ka] > 0.99 * self.m_face[0] {
                    continue;
                }
                let mut j = kb;
                while j >= ka && !(g_rad[j] > g_ad[j] + grad_mu(j) / del_f[j].max(1e-3)) {
                    conv[j] = false;
                    d[j] = 0.0;
                    j -= 1;
                }
            }
        }
        // Remove small glitches in mixing (the same idea as MESA's remove_mixing_glitches).
        // (1) radiative layers thinner than 0.1 H_P sandwiched between convective zones are mixed (D is the smaller of the two sides)
        // (2) convective zones of a single face are turned back to radiative
        // In the convective zone above the H-burning shell of massive stars, a thin radiative layer opened and closed every Δt, and the shell luminosity
        // swung by more than 10 times the surface luminosity until the run stopped (40 M☉)
        {
            let mut k = 1;
            while k < n {
                if conv[k] {
                    k += 1;
                    continue;
                }
                let start = k;
                let mut thick = 0.0;
                while k < n && !conv[k] {
                    thick += (rf[k - 1].max(rf[k]) - rf[k]).abs() / hp[k].max(1.0);
                    k += 1;
                }
                if start >= 2 && conv[start - 1] && k < n && thick < 0.1 {
                    let dfill = d[start - 1].min(d[k]);
                    for j in start..k {
                        conv[j] = true;
                        d[j] = dfill;
                    }
                }
            }
            for k in 2..n - 1 {
                if conv[k] && !conv[k - 1] && !conv[k + 1] {
                    conv[k] = false;
                    d[k] = 0.0;
                }
            }
        }
        // After central H is exhausted (He burning and beyond), the advance of the top of the convective core is limited to 0.3% of the core mass
        // per step. A C/O-rich core is more opaque than its surroundings, so with the Schwarzschild criterion, mixing the layer just outside the core edge
        // makes that layer convective too and the boundary expands in a runaway (0.1 M☉ in a few thousand years at 8 M☉; fresh He entered the hot core
        // all at once and the energy equation broke down). In real stars a semiconvective layer forms here, and the core grows slowly
        // as He decreases. The core grows by nearly 1 M☉ over hundreds to a thousand steps of He burning, so ordinary growth is not hindered.
        // The following two cases are not limited, however (in low-mass stars with a rebuilt ZAHB, the convective core stayed at the central two zones, 0.001 M☉,
        // without growing; central He ran out within 10 Myr and core He burning lasted only about 60% of MIST):
        // (1) expansion is free up to layers with the same composition as the core (⁴He and ¹²C differ from the center by less than 0.01). Right after a rebuild
        //     this is the nearly pure He region, where mixing does not change the composition. In the runaway 8 M☉ case, the composition outside the core differs
        // (2) the top cannot advance if the allowed growth falls short of one zone's mass, so the growth accumulates while the limit is active
        let core_top = if conv[n - 1] {
            let mut kt = n - 1;
            while kt > 1 && conv[kt - 1] {
                kt -= 1;
            }
            let mut top = self.m_face[kt];
            let mut limited = false;
            if self.v[n - 1][I_X + micro::H1] < 1e-4 && self.core_top > 0.0 {
                let c = &self.v[n - 1];
                let (yc, cc) = (c[I_X + micro::HE4], c[I_X + micro::C12]);
                let mut kh = n - 1;
                while kh > 1 && {
                    let v = &self.v[kh - 1];
                    (v[I_X + micro::HE4] - yc).abs() < 0.01 && (v[I_X + micro::C12] - cc).abs() < 0.01
                } {
                    kh -= 1;
                }
                let base = self.core_lim.max(self.core_top);
                // Suppression of core breathing pulses: once central He is nearly exhausted (Yc < BREATH_YC), the core
                // is not expanded beyond its previous top. Taking in outside He raises Yc and restarts burning;
                // solar-metallicity 15.5 and 15.7 M☉ stars went back from Yc 0.004 to 0.08 and made another round trip on the HR diagram.
                // Their size is set by numerical treatment, and star counts in globular clusters argue against breathing pulses
                // (Constantino et al. 2016). Expansion by He abundance difference (1) is also stopped
                let lim = if yc < BREATH_YC {
                    base
                } else {
                    (base + (3e-3 * self.core_top).max(1e-4 * MSUN)).max(self.m_face[kh])
                };
                if top > lim {
                    let mut k = kt;
                    while k < n && self.m_face[k] > lim {
                        conv[k] = false;
                        d[k] = 0.0;
                        k += 1;
                    }
                    top = if k < n { self.m_face[k] } else { 0.0 };
                    self.core_lim = lim;
                    limited = true;
                }
            }
            if !limited {
                self.core_lim = top;
            }
            top
        } else {
            self.core_lim = 0.0;
            0.0
        };
        self.core_top = core_top;
        // Exponential overshoot: D0 is D at f0·H_P inside the boundary of the convective zone,
        // and beyond the boundary D = D0 exp(-2z/(f H_P)) decays (same form as MESA's exponential).
        // Applied only at "the top of a hydrogen-burning convective core" (MESA's overshoot_zone_type = 'burn_H',
        // zone_loc = 'core', bdy_loc = 'top'; the settings of MIST and of the reference runs). Applying it to He-burning convective cores too
        // lengthens core He burning (12.9 Myr vs. MESA's 9.2 Myr at 5 M☉, and a 1.6 times larger CO core)
        let h_core = self.v[n - 1][I_X + micro::H1] > 1e-4;
        if self.p.ov_f > 0.0 && (h_core || self.p.ov_he_core) {
            let base = d.clone();
            for k in 1..n - 1 {
                // outer (surface-side) boundary of a convective zone = face k convective, face k-1 radiative; only zones that continue to the center
                let top = conv[k] && !conv[k - 1] && conv[k..n].iter().all(|&c| c);
                let bot = false;
                for (is_b, dir) in [(top, -1i64), (bot, 1i64)] {
                    if !is_b {
                        continue;
                    }
                    let h = hp[k];
                    let r_b = rf[k];
                    // D0: D at the point f0 H_P inside the convective zone from the boundary
                    let r0 = r_b + dir as f64 * self.p.ov_f0 * h;
                    let mut j = k as i64;
                    while j > 0 && j < n as i64 - 1 && ((rf[j as usize] - r0) * dir as f64) < 0.0 {
                        j -= dir;
                    }
                    let d0 = base[j.clamp(1, n as i64 - 1) as usize].max(base[k]);
                    let mut j = k as i64 + dir;
                    while j >= 1 && j < n as i64 {
                        let z = (rf[j as usize] - r0).abs();
                        let dov = d0 * (-2.0 * z / (self.p.ov_f * h)).exp();
                        if dov < 1e-2 {
                            break;
                        }
                        let ju = j as usize;
                        if !conv[ju] {
                            d[ju] = d[ju].max(dov);
                        }
                        j += dir;
                    }
                }
            }
        }
        // Mix a surface radiative layer together with the convective envelope.
        // In red giants and red supergiants, the region from the top of the convective zone to the photosphere is radiative (the layer below the photosphere with low H⁻ opacity;
        // about 3×10⁻⁴ M☉ on the AGB of 1 M☉ and about 10⁻³ M☉ in red supergiants). Unless it is mixed, the first and second
        // dredge-ups do not show up in the surface composition. In real stars convective motions reach up to near the photosphere (granulation).
        // Only when the mass above the top is less than SURF_MIX_FRAC of the mass of that convective zone, mix with D near the top of the zone
        // (the conv flag for display is unchanged). Thin convective zones near the surface of massive main-sequence stars (He II and Fe opacity bumps)
        // are not mixed, since the layers outside are heavier
        if let Some(kt) = (1..n).find(|&k| conv[k]) {
            let mut kb = kt;
            while kb + 1 < n && conv[kb + 1] {
                kb += 1;
            }
            let m_above = self.m_total - self.m_face[kt];
            let m_conv = self.m_face[kt] - if kb + 1 < n { self.m_face[kb + 1] } else { 0.0 };
            if kt > 1 && m_above < SURF_MIX_FRAC * m_conv {
                let dfill = d[kt..=(kt + 10).min(kb)].iter().cloned().fold(0.0, f64::max);
                for dk in d.iter_mut().take(kt).skip(1) {
                    *dk = dk.max(dfill);
                }
            }
        }
        for k in 1..n {
            let dm_bar = 0.5 * (self.dm[k - 1] + self.dm[k]);
            let s = (4.0 * PI * rf[k] * rf[k] * rho_face[k]).powi(2) * d[k] / dm_bar;
            self.sigma[k] = s.min(1e40);
        }
        self.sigma[0] = 0.0;
        self.d_mix = d;
        self.conv = conv;
        self.grad_rad = g_rad;
        self.grad_ad = g_ad;
        self.grad_t = g_t;
    }

    /// Make the current state "the state of the previous step" (e.g. after rewriting the composition from outside; e_old is rebuilt too)
    pub fn reset_old(&mut self, micro: &Micro) {
        self.store_old(micro);
    }

    fn store_old(&mut self, micro: &Micro) {
        self.v_old = self.v.clone();
        let _ = micro;
        // Reference for the residual of the luminosity equation and the size of corrections: normally the surface luminosity. When the internal luminosity exceeds the surface by more than two orders of magnitude
        // (L_He ~ 10⁹ L☉ in He flashes and thermal pulses, 10³ L☉ at the surface), use L_SCALE_INT_FRAC times the internal maximum.
        // With the surface reference, an error of about 10⁻⁹ of the luminosity of the burning layer (noise from table interpolation) becomes a residual of 10⁻³,
        // the convergence test cannot be met, and since shrinking Δt does not reduce the error, the run stopped after repeated retries (population II 1.7 M☉,
        // L_He 10^9.2 in the weak He flash at the tip of the red giant branch)
        let lmax = self.v.iter().map(|c| c[I_L].abs()).fold(0.0, f64::max);
        self.l_int_ref = L_SCALE_INT_FRAC * lmax;
        self.l_scale = (self.v[0][I_L].abs().max(self.l_int_ref) * LSUN).max(1e-3 * LSUN);
    }

    /// Try to solve once (no retries). If it converges, accept it and return the iteration count. On failure, restore v
    pub fn try_step(&mut self, micro: &Micro) -> Option<usize> {
        if self.model == 0 {
            self.store_old(micro);
        }
        self.v = self.v_old.clone();
        match self.solve_step(micro, MAX_ITER_TRY) {
            Some(it) => {
                self.after_accept(micro);
                Some(it)
            }
            None => {
                self.v = self.v_old.clone();
                None
            }
        }
    }

    /// Advance one step. On failure, halve Δt and retry (up to 12 times)
    pub fn step(&mut self, micro: &Micro) -> Result<StepInfo, String> {
        if self.model == 0 {
            self.store_old(micro);
        }
        let mut info = StepInfo::default();
        let asm0 = self.n_assemble.get();
        let res0 = self.n_resid.get();
        loop {
            self.v = self.v_old.clone();
            // the first model is solved from the polytrope guess, so more iterations are allowed
            let max_iter = if self.model == 0 { MAX_ITER_FIRST } else { MAX_ITER };
            match self.solve_step(micro, max_iter) {
                Some(it) => {
                    info.iters = it;
                    break;
                }
                None => {
                    info.retries += 1;
                    if info.retries > 12 {
                        return Err(format!("no convergence (model {}, dt = {:.3e} yr)", self.model, self.dt / SECYER));
                    }
                    // remember the Δt that failed to converge as a cap from then on (prevents back-and-forth growing and failing)
                    if !no_dt_cap() {
                        self.dt_fail_cap = self.dt_fail_cap.min(DT_FAIL_CAP * self.dt);
                        self.dt_fail_ok = 0;
                    }
                    self.dt *= 0.5;
                }
            }
        }
        let retried = info.retries > 0;
        self.after_accept(micro);
        // memory of failures: relax the cap for each step without retries, and forget it once far enough away
        if !retried && self.dt_fail_cap.is_finite() {
            self.dt_fail_cap *= DT_FAIL_RELAX;
            self.dt_fail_ok += 1;
            if self.dt_fail_cap > DT_FAIL_FORGET * self.dt || self.dt_fail_ok >= DT_FAIL_FORGET_N {
                self.dt_fail_cap = f64::INFINITY;
            }
        }
        self.dt = self.dt.min(self.dt_fail_cap);
        info.assembles = self.n_assemble.get() - asm0;
        info.residuals = self.n_resid.get() - res0;
        Ok(info)
    }

    /// Bookkeeping after an accepted step: age, next Δt, mass loss, mixing coefficients, "previous state", mesh adjustment
    fn after_accept(&mut self, micro: &Micro) {
        let dt_used = self.dt;
        self.age += dt_used;
        self.model += 1;
        // next_dt uses the difference between v and v_old, so call it before updating v_old
        self.dt = self.next_dt(micro, dt_used);
        if self.p.wind && !self.freeze_comp {
            self.apply_wind(micro, dt_used);
        }
        self.update_mixing(micro);
        self.store_old(micro);
        // split and merge zones (if changed, rebuild the mixing coefficients and the "previous state")
        if let Some(ctrl) = self.mesh.take() {
            if self.remesh(micro, &ctrl) {
                self.update_mixing(micro);
                self.store_old(micro);
            }
            self.mesh = Some(ctrl);
        }
        self.set_gradt_excess_alpha(micro);
    }

    /// Determine the MLT++ strength α from β_min = min(P_gas/P) and λ_max = max(L_rad/L_Edd) over the whole star.
    /// Same as `set_gradT_excess_alpha` in MESA r24.08 turb_info.f90. Values are MESA's defaults for massive stars
    /// (test_suite inlist_massive_defaults: λ1 = 1, β1 = 0.35, λ2 = 0.5, β2 = 0.25, dλ = dβ = 0.1, age_fraction = 0.9)
    fn set_gradt_excess_alpha(&mut self, micro: &Micro) {
        if !self.p.mlt_pp {
            self.gradt_excess_alpha = 0.0;
            return;
        }
        let n = self.n;
        let cells: Vec<Cell<f64>> = (0..n).map(|k| eval_cell(micro, &self.v[k])).collect();
        let (mut beta, mut k_beta) = (1.0f64, 0usize);
        for (k, c) in cells.iter().enumerate() {
            let b = 1.0 - A_RAD * c.t.powi(4) / (3.0 * c.eos.p);
            if b < beta {
                beta = b;
                k_beta = k;
            }
        }
        beta *= 1.0 + self.v[n - 1][I_X + micro::H1];
        let mut lambda: f64 = 0.0;
        for k in 1..=k_beta.min(n - 1) {
            // L_rad/L_Edd at face k = −(4πr²)² (a c/3) (dT⁴/dm) / (4π G m)
            let area = 4.0 * PI * cells[k].r * cells[k].r;
            let dm_bar = 0.5 * (self.dm[k - 1] + self.dm[k]);
            let dt4 = cells[k - 1].t.powi(4) - cells[k].t.powi(4);
            let lr = -(area * area * A_RAD * C * (dt4 / dm_bar) / 3.0) / (4.0 * PI * G * self.m_face[k]);
            lambda = lambda.max(lr);
        }
        let lambda = lambda.min(1.0);
        let (l1, b1, l2, b2, dl, db) = (1.0, 0.35, 0.5, 0.25, 0.1, 0.1);
        let alpha = if lambda >= l1 {
            if beta <= b1 { 1.0 } else if beta < b1 + db { (b1 + db - beta) / db } else { 0.0 }
        } else if lambda >= l2 {
            let bl = b2 + (lambda - l2) * (b1 - b2) / (l1 - l2);
            if beta <= bl { 1.0 } else if beta < bl + db { (bl + db - beta) / db } else { 0.0 }
        } else if lambda > l2 - dl {
            if beta <= b2 { 1.0 } else if beta < b2 + db { (lambda - (l2 - dl)) / dl } else { 0.0 }
        } else {
            0.0
        };
        let mut a = if self.model > 1 { 0.1 * alpha + 0.9 * self.gradt_excess_alpha } else { alpha };
        if a < 1e-4 {
            a = 0.0;
        }
        if a > 0.9999 {
            a = 1.0;
        }
        self.gradt_excess_alpha = a;
    }

    /// Reduce the temperature gradient with MLT++ (MESA's adjust_gradT_excess). MESA sets e' = a e only at faces with ∇_T − ∇_ad = e > f1 = 10⁻⁴
    /// (a = f2 + (1 − f2)(1 − α), f2 = 10⁻²; inlist_massive_defaults), but the kink where the derivative jumps from 1 to a at f1
    /// makes the Newton method oscillate (like the kink of MLT; micro::mlt), so e' = e − (1 − a) softplus_δ(e − f1) with δ = f1
    /// is used instead. For e ≫ f1 it equals a e + (1 − a) f1, the same as MESA
    fn gradt_excess<E: Real>(&self, grad: E, gad: E, t: f64) -> E {
        let alpha = self.gradt_excess_alpha;
        if alpha <= 0.0 || t.log10() > 8.0 {
            return grad;
        }
        const F1: f64 = 1e-4;
        let e = grad - gad;
        let z = (e.val() - F1) / F1;
        if z < -40.0 {
            return grad;
        }
        let sp = if z > 40.0 { e - F1 } else { (((e - F1) * (1.0 / F1)).exp() + 1.0).ln() * F1 };
        let a = 1e-2 + (1.0 - 1e-2) * (1.0 - alpha);
        grad - sp * (1.0 - a)
    }

    /// Reduce the envelope mass by stellar winds. The masses of the zones in the outer half of the envelope are scaled by the same ratio (T and ρ of the zones unchanged;
    /// the radius is adjusted by the volume equation in the next step), and the composition is remapped by "mass measured from the surface", the same as
    /// peeling from the surface (merely scaling would leave the surface composition at its initial value, and
    /// CNO-processed or He-rich layers never appeared at the surface of stripped stars).
    /// The next Δt is limited so that no more than 2% of the envelope is lost in one step
    fn apply_wind(&mut self, micro: &Micro, dt_used: f64) {
        let _ = micro;
        let n = self.n;
        let (xs, ys) = (self.v[0][I_X + micro::H1], self.v[0][I_X + micro::HE4]);
        let c = self.v[n - 1];
        let w = crate::winds::WindInput {
            l: self.v[0][I_L].max(1e-6),
            r: self.radius() / RSUN,
            m: self.m_total / MSUN,
            teff: self.teff(),
            x_surf: xs,
            y_surf: ys,
            z: self.p.z,
            center_h1: c[I_X + micro::H1],
            center_he4: c[I_X + micro::HE4],
            reimers_eta: self.p.reimers_eta,
            rsg_superwind: self.p.rsg_superwind,
            wr_sv20: self.p.wr_sv20,
        };
        let mdot = crate::winds::mdot(&w); // M☉/yr
        self.mdot = mdot;
        if mdot <= 0.0 {
            return;
        }
        // Range where mass is reduced: the outer half of the mass outside the He core (X(¹H) < 0.1). On the main sequence this is the unburnt envelope,
        // in giants the convectively mixed envelope, so regions with composition gradients are avoided.
        // In stars whose H layer outside the He core has dropped below WIND_ENV_MIN_FRAC of the total mass (He stars that have nearly lost the envelope),
        // the He-poor core (CO core) is the reference. With the He core, the range would be the outer half of the thin H layer, and the wind cap on Δt
        // (2% of it) shrank with the H layer until Δt fell to 10⁻⁵ yr (a solar-metallicity 40 M☉ star after stripping)
        let boundary = |f: &dyn Fn(&[f64; NV]) -> bool| -> f64 {
            let mut k = n;
            while k > 0 && f(&self.v[k - 1]) {
                k -= 1;
            }
            if k == n { 0.0 } else { self.m_face[k] }
        };
        let m_he = boundary(&|x| x[I_X + micro::H1] < 0.1);
        // The CO core is used as the reference only for stars that continue as He stars after losing the envelope (He core > ENV_LOST_MAX_MHE).
        // For AGB stars, which end when the envelope drops below 0.01 M☉, switching to the CO core puts the bottom of the range inside the He core (He-burning shell).
        // Scaling down to the shell zones and remapping the composition disturbs the structure, and L kept rising far above L_nuc. The Blöcker wind (∝ L^2.7)
        // grew to 10⁻² M☉/yr, Δt stuck at 10⁻⁴ yr and the envelope stopped decreasing (population II 3.5 M☉; M_He − M_CO = 0.027 M☉)
        let he_star = m_he > crate::evolve::ENV_LOST_MAX_MHE * MSUN;
        let m_core = if !he_star || self.m_total - m_he >= WIND_ENV_MIN_FRAC * self.m_total {
            m_he
        } else {
            boundary(&|x| x[I_X + micro::H1] < 0.1 && x[I_X + micro::HE4] < 0.1)
        };
        let _ = xs;
        let m_lo = m_core + 0.5 * (self.m_total - m_core);
        let mut k_env = 0;
        while k_env + 1 < n && self.m_face[k_env + 1] > m_lo {
            k_env += 1;
        }
        let m_env: f64 = self.dm[..=k_env].iter().sum();
        // The mass peeled in one step is limited to the depth where the change of the exposed surface composition stays within WIND_DX_SURF; the rest is carried over.
        // Merely shrinking the next Δt afterward cannot restore steep layers already peeled: in a solar-metallicity 35 M☉ star after stripping,
        // in the step where surface X fell below 0.4 and the wind switched to Nugis & Lamers (4.5 times stronger), 20% of the remaining H envelope (about 0.1 M☉)
        // was peeled at once, surface X went 0.39 → 0.26, and the inflated envelope no longer converged even with smaller Δt
        let want = mdot * MSUN / SECYER * dt_used + self.wind_debt;
        let y_lim = {
            let x0: [f64; NSPEC] = std::array::from_fn(|i| self.v[0][I_X + i]);
            let mut y = 0.0;
            let mut k = 0;
            while k <= k_env
                && (0..NSPEC).all(|i| (self.v[k][I_X + i] - x0[i]).abs() <= WIND_DX_SURF)
            {
                y += self.dm[k];
                k += 1;
            }
            y
        };
        let dm_loss = want.min(0.05 * m_env).min(y_lim.max(self.dm[0]));
        // only what was cut by the composition limit is carried over (what was cut by the 5% envelope limit is discarded as before)
        self.wind_debt = (want.min(0.05 * m_env) - dm_loss).max(0.0);
        let f = 1.0 - dm_loss / m_env;
        // Remapping the composition: with mass y measured from the surface, the shrunk zone [f·y_k, f·y_{k+1}] receives the material of the original
        // [f·y_k + Δ, f·y_{k+1} + Δ] (Δ = mass lost). At the bottom of the range (y = m_env) both coincide. Each original zone is taken as uniform and averaged by mass
        let old_x: Vec<[f64; NSPEC]> = (0..=k_env).map(|k| std::array::from_fn(|i| self.v[k][I_X + i])).collect();
        let mut j = 0; // index of the original zone
        let mut y_j = 0.0; // top of original zone j (mass from the surface)
        let mut y_new = 0.0;
        let mut dx_surf: f64 = 0.0;
        for k in 0..=k_env {
            let (lo, hi) = (y_new + dm_loss, y_new + f * self.dm[k] + dm_loss);
            let mut acc = [0.0; NSPEC];
            let mut tot = 0.0;
            let mut a = lo;
            while a < hi - 1e-12 * hi && j <= k_env {
                let y_end = y_j + self.dm[j];
                if y_end <= a {
                    y_j = y_end;
                    j += 1;
                    continue;
                }
                let b = hi.min(y_end);
                let w = b - a;
                for i in 0..NSPEC {
                    acc[i] += w * old_x[j][i];
                }
                tot += w;
                a = b;
                if b >= y_end {
                    y_j = y_end;
                    j += 1;
                }
            }
            if tot > 0.0 {
                for i in 0..NSPEC {
                    let x = acc[i] / tot;
                    if k == 0 {
                        dx_surf = dx_surf.max((x - self.v[0][I_X + i]).abs());
                    }
                    self.v[k][I_X + i] = x;
                }
            }
            y_new += f * self.dm[k];
        }
        for k in 0..=k_env {
            self.dm[k] *= f;
        }
        let mut acc = 0.0;
        for k in (0..n).rev() {
            acc += self.dm[k];
            self.m_face[k] = acc;
        }
        self.m_total = acc;
        self.p.mass_msun = acc / MSUN;
        let mut dt_cap = 0.02 * m_env / (mdot * MSUN / SECYER);
        if self.wind_debt > 0.0 {
            // while something is carried over, also shrink Δt so that the amount peeled in the next step is about the same as this time
            dt_cap = dt_cap.min(dt_used * dm_loss / want);
        }
        if std::env::var("STELLAR_DTDEBUG").is_ok() {
            eprintln!(
                "WIND model {}: mdot {mdot:.3e} M☉/yr, k_env {k_env}, M_env {:.3e} M☉, Δm {:.3e} M☉, debt {:.3e} M☉, dt_cap {:.3e} yr",
                self.model, m_env / MSUN, dm_loss / MSUN, self.wind_debt / MSUN, dt_cap / SECYER
            );
        }
        self.dt = self.dt.min(dt_cap);
        // Also limit Δt by the change of the surface composition exposed by winds (next_dt, which only looks at nuclear changes, does not catch it).
        // When the remnant of the He-burning core (C/O-rich layers) of a stripped He star is exposed, steep composition layers were peeled at once
        // with Δt of 1000 yr and convergence failed (a solar-metallicity 40 M☉ star moving from WN to WC type)
        if dx_surf > WIND_DX_SURF {
            self.dt = self.dt.min(dt_used * WIND_DX_SURF / dx_surf);
        }
    }

    /// Replace the sequence of zones (called from remesh). Per-zone auxiliary arrays are only resized
    pub(crate) fn set_mesh(&mut self, v: Vec<[f64; NV]>, dm: Vec<f64>, m_face: Vec<f64>, _micro: &Micro) {
        let n = v.len();
        self.n = n;
        self.v = v.clone();
        self.v_old = v;
        self.dm = dm;
        self.m_face = m_face;
        self.sigma = vec![0.0; n];
        self.d_mix = vec![0.0; n];
        self.conv = vec![false; n];
        self.grad_rad = vec![0.0; n];
        self.grad_ad = vec![0.0; n];
        self.grad_t = vec![0.0; n];
    }

    /// Move the outer boundary to the depth where the temperature is 10^logt_b. Cooler outer zones are removed
    /// (the inflated envelope; in stripped WR stars this part is actually wind, with a mass of about 10⁻⁵ M☉).
    /// If no zones are removed, only the boundary condition changes
    pub fn set_deep_boundary(&mut self, micro: &Micro, logt_b: f64) {
        let lnt_b = logt_b * std::f64::consts::LN_10;
        let k0 = self.v.iter().take_while(|v| v[I_LNT] < lnt_b).count().min(self.n.saturating_sub(10));
        if k0 > 0 {
            let v = self.v[k0..].to_vec();
            let dm = self.dm[k0..].to_vec();
            let m_face = self.m_face[k0..].to_vec();
            self.set_mesh(v, dm, m_face, micro);
            self.m_total = self.m_face[0];
            self.p.mass_msun = self.m_total / MSUN;
        }
        self.bc_logt = Some(logt_b);
        self.store_old(micro);
        self.update_mixing(micro);
    }

    /// Determine the next Δt from the changes (a simplified version of the idea of MESA's varcontrol)
    fn next_dt(&self, micro: &Micro, dt: f64) -> f64 {
        let mut dlt: f64 = 0.0;
        let mut dld: f64 = 0.0;
        let mut dx: f64 = 0.0;
        let mut dx_c: f64 = 0.0;
        let (mut kt, mut kd, mut kx) = (0, 0, 0);
        let mut l_nuc = 0.0;
        for k in 0..self.n {
            let a = (self.v[k][I_LNT] - self.v_old[k][I_LNT]).abs();
            if a > dlt { dlt = a; kt = k; }
            let b = (self.v[k][I_LND] - self.v_old[k][I_LND]).abs();
            if b > dld { dld = b; kd = k; }
            // For composition, each zone uses the smaller of "the actual change" and "the nuclear change |dX/dt|_nuc·Δt".
            // - Edge of a convective core: X changes stepwise through mixing (large actual change), but mixing is solved implicitly,
            //   so Δt need not be limited (the nuclear change is small). Limiting it made Δt shrink to 0.01 yr every time
            //   the convective core edge of a massive star fluctuated.
            // - Center of a convective core: local burning is fast, but mixing dilutes it over the whole core, so the actual change is small.
            let x: [f64; NSPEC] = std::array::from_fn(|i| self.v[k][I_X + i]);
            let b = micro.burn(self.v[k][I_LNT], self.v[k][I_LND], &x);
            l_nuc += b.eps_nuc * self.dm[k];
            for i in 0..NSPEC {
                let actual = (self.v[k][I_X + i] - self.v_old[k][I_X + i]).abs();
                let c = actual.min((b.dxdt[i] * dt).abs());
                if c > dx { dx = c; kx = k; }
                if k == self.n - 1 {
                    dx_c = dx_c.max(c);
                }
            }
        }
        let dlnl = ((self.v[0][I_L] / self.v_old[0][I_L]).abs()).ln().abs();
        // RMS over all zones (corresponding to MESA's varcontrol). When a local front such as an ionization zone passes a zone,
        // only that zone changes strongly, so the maximum-based criterion is used as a looser cap.
        // The contribution of each zone is capped at twice the target. In shell burning, the density of zones approaching the shell rises by orders of magnitude
        // (Lagrangian coordinates). If these few dozen zones dominate the RMS, the shell takes thousands of steps to advance
        let (mut st, mut sd) = (0.0, 0.0);
        for k in 0..self.n {
            st += (self.v[k][I_LNT] - self.v_old[k][I_LNT]).abs().min(2.0 * DT_RMS_LNT).powi(2);
            sd += (self.v[k][I_LND] - self.v_old[k][I_LND]).abs().min(2.0 * DT_RMS_LND).powi(2);
        }
        let (rt, rd) = ((st / self.n as f64).sqrt(), (sd / self.n as f64).sqrt());
        let fs = [
            DT_RMS_LNT / rt.max(1e-30),
            DT_RMS_LND / rd.max(1e-30),
            DT_MAX_LNT / dlt.max(1e-30),
            DT_MAX_LND / dld.max(1e-30),
            // composition: 0.01 at the center (corresponding to MESA's delta_XH_cntr_limit etc.), a looser 0.1 in other zones.
            // In shell burning, X of zones within the shell changes 0.7 → 0, so limiting this to 0.01 would take
            // 70 steps for the shell to pass one zone
            DT_DX_CENTER / dx_c.max(1e-30),
            DT_DX_MAX / dx.max(1e-30),
            0.03 / dlnl.max(1e-30),
        ];
        let mut f = fs.into_iter().fold(f64::INFINITY, f64::min);
        // thermal transition right after hydrogen exhaustion (DT_KH_CROSS)
        let c = &self.v[self.n - 1];
        let l = self.v[0][I_L] * LSUN;
        if c[I_X + micro::H1] < 1e-3
            && c[I_X + micro::HE4] > 0.9
            && l_nuc < (1.0 - DT_KH_TOL) * l
            && self.teff().log10() > 3.8
        {
            let m = self.m_face[0];
            let t_kh = G * m * m / (self.radius() * l);
            f = f.min(t_kh / DT_KH_CROSS / dt);
        }
        if std::env::var("STELLAR_DTDEBUG").is_ok() {
            eprintln!(
                "DT model {} f=[rmsT {:.2}, rmsρ {:.2}, T {:.2} @{kt}, ρ {:.2} @{kd}, Xc {:.2}, X {:.2} @{kx}, L {:.2}] n={} dt {:.3e} yr f {:.3}",
                self.model, fs[0], fs[1], fs[2], fs[3], fs[4], fs[5], fs[6], self.n, dt / SECYER, f
            );
        }
        dt * f.clamp(0.3, 1.5)
    }

    // ---- quantities for display and comparison ----
    pub fn radius(&self) -> f64 {
        self.v[0][I_LNR].exp()
    }
    pub fn luminosity_lsun(&self) -> f64 {
        self.v[0][I_L]
    }
    pub fn teff(&self) -> f64 {
        micro::teff(self.v[0][I_L] * LSUN, self.radius())
    }
    pub fn center(&self) -> &[f64; NV] {
        &self.v[self.n - 1]
    }
    /// Nuclear luminosity [L☉]
    pub fn l_nuc(&self, micro: &Micro) -> f64 {
        (0..self.n).map(|k| eval_cell(micro, &self.v[k]).eps_nuc * self.dm[k]).sum::<f64>() / LSUN
    }
    /// Mass of the central convective core [M☉]
    pub fn conv_core_mass(&self) -> f64 {
        let mut k = self.n - 1;
        while k > 0 && self.conv[k] {
            k -= 1;
        }
        if k == self.n - 1 {
            0.0
        } else {
            self.m_face[k + 1] / MSUN
        }
    }
}

/// Solve the block tridiagonal system A_k δ_{k-1} + B_k δ_k + C_k δ_{k+1} = F_k and return δ
/// (the Newton correction is v -= δ). Forward elimination and back substitution (block Thomas algorithm).
pub fn solve_block_tridiag(
    a: &[[[f64; NV]; NV]],
    b: &[[[f64; NV]; NV]],
    c: &[[[f64; NV]; NV]],
    f: &[[f64; NV]],
) -> Option<Vec<[f64; NV]>> {
    let n = f.len();
    // G_k = B'_k⁻¹ C_k,  g_k = B'_k⁻¹ d'_k
    let mut gm = vec![[[0.0; NV]; NV]; n];
    let mut gv = vec![[0.0; NV]; n];
    for k in 0..n {
        let mut bp = b[k];
        let mut d = f[k];
        if k > 0 {
            // B'_k = B_k - A_k G_{k-1},  d'_k = F_k - A_k g_{k-1}
            for i in 0..NV {
                for j in 0..NV {
                    let mut s = 0.0;
                    for l in 0..NV {
                        s += a[k][i][l] * gm[k - 1][l][j];
                    }
                    bp[i][j] -= s;
                }
                let mut s = 0.0;
                for l in 0..NV {
                    s += a[k][i][l] * gv[k - 1][l];
                }
                d[i] -= s;
            }
        }
        // solve [B'_k | C_k | d'_k] by LU (partial pivoting)
        let mut rhs = [[0.0; NV + 1]; NV];
        for i in 0..NV {
            for j in 0..NV {
                rhs[i][j] = c[k][i][j];
            }
            rhs[i][NV] = d[i];
        }
        lu_solve(&mut bp, &mut rhs)?;
        for i in 0..NV {
            for j in 0..NV {
                gm[k][i][j] = rhs[i][j];
            }
            gv[k][i] = rhs[i][NV];
        }
    }
    let mut x = vec![[0.0; NV]; n];
    x[n - 1] = gv[n - 1];
    for k in (0..n - 1).rev() {
        for i in 0..NV {
            let mut s = gv[k][i];
            for j in 0..NV {
                s -= gm[k][i][j] * x[k + 1][j];
            }
            x[k][i] = s;
        }
    }
    Some(x)
}

/// Solve the dense system M X = R (R has NV+1 columns) by Gaussian elimination with partial pivoting, overwriting R with the solution
fn lu_solve(m: &mut [[f64; NV]; NV], r: &mut [[f64; NV + 1]; NV]) -> Option<()> {
    for col in 0..NV {
        let mut piv = col;
        for i in col + 1..NV {
            if m[i][col].abs() > m[piv][col].abs() {
                piv = i;
            }
        }
        if m[piv][col].abs() < 1e-300 || !m[piv][col].is_finite() {
            return None;
        }
        m.swap(col, piv);
        r.swap(col, piv);
        let inv = 1.0 / m[col][col];
        for i in col + 1..NV {
            let fct = m[i][col] * inv;
            if fct == 0.0 {
                continue;
            }
            for j in col..NV {
                m[i][j] -= fct * m[col][j];
            }
            for j in 0..=NV {
                r[i][j] -= fct * r[col][j];
            }
        }
    }
    for col in (0..NV).rev() {
        let inv = 1.0 / m[col][col];
        for j in 0..=NV {
            let mut s = r[col][j];
            for l in col + 1..NV {
                s -= m[col][l] * r[l][j];
            }
            r[col][j] = s * inv;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_tridiag_random() {
        // on a diagonally dominant random system, substituting the solved δ gives back the original right-hand side
        let n = 5;
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64) - 0.5
        };
        let mut a = vec![[[0.0; NV]; NV]; n];
        let mut b = vec![[[0.0; NV]; NV]; n];
        let mut c = vec![[[0.0; NV]; NV]; n];
        let mut f = vec![[0.0; NV]; n];
        for k in 0..n {
            for i in 0..NV {
                for j in 0..NV {
                    a[k][i][j] = if k > 0 { rnd() } else { 0.0 };
                    b[k][i][j] = rnd() + if i == j { 30.0 } else { 0.0 };
                    c[k][i][j] = if k + 1 < n { rnd() } else { 0.0 };
                }
                f[k][i] = rnd();
            }
        }
        let x = solve_block_tridiag(&a, &b, &c, &f).unwrap();
        for k in 0..n {
            for i in 0..NV {
                let mut s = 0.0;
                for j in 0..NV {
                    s += b[k][i][j] * x[k][j];
                    if k > 0 {
                        s += a[k][i][j] * x[k - 1][j];
                    }
                    if k + 1 < n {
                        s += c[k][i][j] * x[k + 1][j];
                    }
                }
                assert!((s - f[k][i]).abs() < 1e-10);
            }
        }
    }
}

// ---- simple profiler (printed by the cli with STELLAR_PROFILE=1) ----
// std::time::Instant panics at run time on wasm32-unknown-unknown, so it does nothing in wasm.
use std::sync::atomic::{AtomicU64, Ordering};
static PROF: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

struct Timer {
    #[cfg(not(target_arch = "wasm32"))]
    t0: std::time::Instant,
}
impl Timer {
    #[inline]
    fn start() -> Self {
        Timer {
            #[cfg(not(target_arch = "wasm32"))]
            t0: std::time::Instant::now(),
        }
    }
    #[inline]
    fn stop(&self, _i: usize) {
        #[cfg(not(target_arch = "wasm32"))]
        PROF[_i].fetch_add(self.t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}
/// Accumulated seconds of [cell evaluation, equations and derivatives, linear solver, line search]
pub fn profile_seconds() -> [f64; 4] {
    std::array::from_fn(|i| PROF[i].load(Ordering::Relaxed) as f64 * 1e-9)
}

