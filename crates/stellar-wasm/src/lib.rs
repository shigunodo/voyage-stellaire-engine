//! wasm-bindgen layer for calling stellar-core from the browser (Web Worker).
//!
//! Usage (JS side):
//! ```js
//! const tables = new Tables(eosJson, eosBin, kapJson, kapBin, ratesJson, ratesBin, neuJson, neuBin) // only once
//! const evo = new Evolution(tables, 1.0, 0.014, false)
//! for (let st = Status.Running; st === Status.Running || st === Status.Flash; st = evo.step(tables)) {
//!   const s = evo.scalars()   // Float64Array (order given by scalar_fields())
//!   const p = evo.profile()   // Float32Array (n values per quantity; order given by profile_fields())
//! }
//! ```
//! Arrays are copied out of wasm memory, so the receiver may transfer them from the Worker as they are.

use stellar_core::evolve::{self, End, Outcome};
use stellar_core::micro::Micro;
use stellar_core::snapshot::{self, Snapshot, PROFILE_FIELDS, SCALAR_FIELDS};
use stellar_core::star::Params;
use wasm_bindgen::prelude::*;

/// Microphysics tables (EOS, opacity, reaction rates). Loading them takes time, so they are built once however many stars are computed.
#[wasm_bindgen]
pub struct Tables {
    micro: Micro,
}

#[wasm_bindgen]
impl Tables {
    #[wasm_bindgen(constructor)]
    pub fn new(
        eos_json: &str,
        eos_bin: &[u8],
        kap_json: &str,
        kap_bin: &[u8],
        rates_json: &str,
        rates_bin: &[u8],
        neu_json: &str,
        neu_bin: &[u8],
    ) -> Result<Tables, JsError> {
        let micro =
            Micro::from_bytes(eos_json, eos_bin, kap_json, kap_bin, rates_json, rates_bin, Some((neu_json, neu_bin)))
                .map_err(|e| JsError::new(&e))?;
        Ok(Tables { micro })
    }
}

/// Result of step()
#[wasm_bindgen]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    /// Advanced one step. Continues.
    Running = 0,
    /// Skipped the helium flash and restarted from the ZAHB (quiet helium burning in the center). Continues.
    Flash = 1,
    /// Reached the first thermal pulse (end for low- and intermediate-mass stars; next come the planetary nebula and the white dwarf)
    ThermalPulse = 2,
    /// Central carbon exhausted (end for massive stars; the iron core collapses within a few years)
    CarbonDepleted = 3,
    /// Reached the edge of the tables (central temperature 10⁹ K)
    TableEdge = 4,
    /// Reached the maximum number of steps
    StepLimit = 5,
    /// Lost the envelope to winds before the thermal pulses (low-mass star; next comes the white dwarf)
    EnvelopeLost = 6,
    /// Skipped the phase in which strong winds strip the envelope quickly, by rebuilding the star without the envelope. Continues.
    Stripped = 7,
}

/// Evolution of one star (phase detection and the handling of the helium flash are in stellar_core::evolve)
#[wasm_bindgen]
pub struct Evolution {
    evo: evolve::Evolution,
    snap: Option<Snapshot>,
    max_models: usize,
    /// Number of equation assemblies and of residual-only evaluations in the last step (computational work; used by the UI to estimate the remaining time)
    asm: usize,
    res: usize,
}

#[wasm_bindgen]
impl Evolution {
    /// Build the pre-main-sequence initial model. If overshoot is true, exponential overshoot (f = 0.016) is applied at convective boundaries.
    /// Stars heavier than 5 M☉ are built from a 5 M☉ model by slowly adding mass, which can take a few seconds.
    /// If strong_wind is true, the experimental strong winds are used (Vink & Sabhahit 2023 for luminous red supergiants, and a blend of Vink and
    /// Sander & Vink 2020 for hot stars; the same as --superwind of the CLI).
    #[wasm_bindgen(constructor)]
    pub fn new(tables: &Tables, mass_msun: f64, z: f64, overshoot: bool, strong_wind: bool) -> Result<Evolution, JsError> {
        let mut p = Params::new(mass_msun, z);
        if strong_wind {
            p.rsg_superwind = true;
            p.wr_sv20 = true;
        }
        if overshoot {
            p.ov_f = 0.016;
            p.ov_f0 = 0.008;
        }
        let evo = evolve::Evolution::new(p, &tables.micro).map_err(|e| JsError::new(&e))?;
        Ok(Evolution { evo, snap: None, max_models: 30000, asm: 0, res: 0 })
    }

    fn take(&mut self, tables: &Tables, iters: usize, retries: usize) {
        let e = &self.evo;
        self.snap = Some(snapshot::take(&e.star, &tables.micro, iters, retries, e.phase, &e.diag));
    }

    /// Build the snapshot of the initial model (model 0)
    pub fn snapshot_initial(&mut self, tables: &Tables) {
        self.take(tables, 0, 0);
    }

    /// Advance one step and update the snapshot. Throws an exception (with a message) if it does not converge.
    pub fn step(&mut self, tables: &Tables) -> Result<Status, JsError> {
        let (a0, r0) = (self.evo.star.n_assemble.get(), self.evo.star.n_resid.get());
        let out = self.evo.step(&tables.micro).map_err(|e| JsError::new(&e))?;
        // A flash or a stripping rebuilds the star, so the counts restart (the work of that step counts as 0, and the Worker
        // excludes its time from the measured speed; the time of the rebuild is accounted for in the app's work table)
        let rebuilt = matches!(out, Outcome::Flash { .. } | Outcome::Stripped { .. });
        self.asm = if rebuilt { 0 } else { self.evo.star.n_assemble.get().saturating_sub(a0) };
        self.res = if rebuilt { 0 } else { self.evo.star.n_resid.get().saturating_sub(r0) };
        let (status, it, rt) = match out {
            Outcome::Step(i) => (Status::Running, i.iters, i.retries),
            Outcome::Stripped { .. } => (Status::Stripped, 0, 0),
            Outcome::Flash { .. } => (Status::Flash, 0, 0),
            Outcome::Ended(End::ThermalPulse) => (Status::ThermalPulse, 0, 0),
            // stars whose carbon flame stalled are shown, from here on (rest of carbon burning → iron core collapse), the same as carbon depletion
            Outcome::Ended(End::CarbonDepleted | End::CarbonStalled) => (Status::CarbonDepleted, 0, 0),
            Outcome::Ended(End::TableEdge) => (Status::TableEdge, 0, 0),
            Outcome::Ended(End::EnvelopeLost) => (Status::EnvelopeLost, 0, 0),
        };
        self.take(tables, it, rt);
        Ok(if status == Status::Running && self.evo.star.model >= self.max_models { Status::StepLimit } else { status })
    }

    /// Global quantities of the latest snapshot (order given by scalar_fields())
    pub fn scalars(&self) -> Vec<f64> {
        self.snap.as_ref().map(|s| s.scalars.clone()).unwrap_or_default()
    }

    /// Per-zone quantities of the latest snapshot (order given by profile_fields(), n values each, center → surface)
    pub fn profile(&self) -> Vec<f32> {
        self.snap.as_ref().map(|s| s.profile.clone()).unwrap_or_default()
    }

    /// Number of equation assemblies in the last step (including retries and line searches)
    #[wasm_bindgen(getter)]
    pub fn assembles(&self) -> usize {
        self.asm
    }

    /// Number of residual-only evaluations in the last step
    #[wasm_bindgen(getter)]
    pub fn residuals(&self) -> usize {
        self.res
    }

    /// Number of zones
    #[wasm_bindgen(getter)]
    pub fn cells(&self) -> usize {
        self.evo.star.n
    }
}

/// Order of scalars() (comma-separated)
#[wasm_bindgen]
pub fn scalar_fields() -> String {
    SCALAR_FIELDS.join(",")
}

/// Order of the quantities of profile() (comma-separated)
#[wasm_bindgen]
pub fn profile_fields() -> String {
    PROFILE_FIELDS.join(",")
}

#[wasm_bindgen]
pub fn engine_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}
