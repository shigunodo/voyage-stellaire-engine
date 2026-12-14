//! stellar-core: a lightweight one-dimensional stellar evolution engine after the design of MESA.
//!
//! - `micro`: EOS, opacity, nuclear reactions and MLT (using tables exported from MESA)
//! - `star`: evolution with the Henyey method
//! - `snapshot`: snapshots for display

pub mod constants;
pub mod dual;
pub mod evolve;
pub mod micro;
pub mod tables;
pub mod polytrope;
pub mod profile;
pub mod remesh;
pub mod snapshot;
pub mod star;
pub mod winds;

pub use polytrope::{eddington_standard_model, LaneEmden};
pub use profile::Profile;
