//! Internal structure for one step passed from the engine to the UI (snapshot).
//! All arrays run from the center to the surface and have the same length. The UI uses q (= m/M) as the abscissa.

#[derive(Debug, Clone, Default)]
pub struct Profile {
    /// age of the star [yr]
    pub age_yr: f64,
    /// total mass [M☉]
    pub mass_msun: f64,
    /// mass coordinate q = m/M
    pub q: Vec<f64>,
    /// radius [R☉]
    pub r_rsun: Vec<f64>,
    /// temperature [K]
    pub temperature: Vec<f64>,
    /// density [g cm^-3]
    pub density: Vec<f64>,
    /// pressure [dyn cm^-2]
    pub pressure: Vec<f64>,
}

impl Profile {
    pub fn len(&self) -> usize {
        self.q.len()
    }
    pub fn is_empty(&self) -> bool {
        self.q.is_empty()
    }
}
