//! Physical constants (CGS). Values follow CODATA 2018 / IAU 2015 nominal values, as in MESA's const/public/const_def.f90.

pub const G: f64 = 6.67430e-8; // gravitational constant [cm^3 g^-1 s^-2]
pub const C: f64 = 2.99792458e10; // speed of light [cm s^-1]
pub const K_B: f64 = 1.380649e-16; // Boltzmann constant [erg K^-1]
pub const M_U: f64 = 1.66053906660e-24; // atomic mass unit [g]
pub const SIGMA_SB: f64 = 5.670374419e-5; // Stefan-Boltzmann constant [erg cm^-2 s^-1 K^-4]
pub const A_RAD: f64 = 4.0 * SIGMA_SB / C; // radiation constant [erg cm^-3 K^-4]

pub const MSUN: f64 = 1.988409870698051e33; // solar mass [g] (IAU 2015: GM☉ / G)
pub const RSUN: f64 = 6.957e10; // solar radius [cm] (IAU 2015 nominal)
pub const LSUN: f64 = 3.828e33; // solar luminosity [erg s^-1] (IAU 2015 nominal)
pub const SECYER: f64 = 3.1558149984e7; // one year [s]
