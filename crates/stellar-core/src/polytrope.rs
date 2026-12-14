//! The Lane–Emden equation, polytropic stars and the Eddington standard model.
//!
//! Use: initial guess for the Henyey method, and the starting point for building pre-MS models.
//! MESA uses the same idea (relaxing from a polytrope) in star/private/create_initial_model and related routines.
//!
//! Lane–Emden equation:  (1/ξ²) d/dξ (ξ² dθ/dξ) = -θⁿ
//! The center ξ=0 is a singular point, so integration starts slightly away from it with the series θ ≈ 1 - ξ²/6 + nξ⁴/120.

use crate::constants::{A_RAD, G, K_B, MSUN, M_U, RSUN};
use crate::profile::Profile;
use std::f64::consts::PI;

/// Numerical solution of the Lane–Emden equation (up to the surface θ=0).
#[derive(Debug, Clone)]
pub struct LaneEmden {
    pub n: f64,
    pub xi: Vec<f64>,
    pub theta: Vec<f64>,
    /// dθ/dξ
    pub dtheta: Vec<f64>,
    /// First zero ξ₁ (surface)
    pub xi1: f64,
    /// -ξ₁² θ'(ξ₁) (dimensionless quantity ω_n proportional to the mass)
    pub omega: f64,
}

impl LaneEmden {
    /// Solve the polytrope of index n (0 ≤ n < 5) with RK4 and step size h.
    pub fn solve(n: f64, h: f64) -> Self {
        assert!((0.0..5.0).contains(&n), "n must satisfy 0 <= n < 5 (n >= 5 has no surface)");
        // θⁿ is taken as 0 where θ becomes negative (outside the surface)
        let pow = |t: f64| if t > 0.0 { t.powf(n) } else { 0.0 };
        let rhs = |xi: f64, y: [f64; 2]| -> [f64; 2] { [y[1], -pow(y[0]) - 2.0 * y[1] / xi] };

        // starting values from the series expansion
        let x0 = h;
        let mut y = [
            1.0 - x0 * x0 / 6.0 + n * x0.powi(4) / 120.0,
            -x0 / 3.0 + n * x0.powi(3) / 30.0,
        ];
        let mut x = x0;
        let (mut xs, mut ts, mut ds) = (vec![0.0, x], vec![1.0, y[0]], vec![0.0, y[1]]);

        loop {
            let k1 = rhs(x, y);
            let k2 = rhs(x + 0.5 * h, [y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]]);
            let k3 = rhs(x + 0.5 * h, [y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]]);
            let k4 = rhs(x + h, [y[0] + h * k3[0], y[1] + h * k3[1]]);
            let ynew = [
                y[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
                y[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
            ];
            let xnew = x + h;
            if ynew[0] <= 0.0 {
                // refine the zero with cubic Hermite interpolation plus Newton's method
                let xi1 = refine_root(x, y, xnew, ynew, h);
                let s = (xi1 - x) / h;
                let dth1 = y[1] + s * (ynew[1] - y[1]); // θ' is smooth, so linear interpolation is enough
                xs.push(xi1);
                ts.push(0.0);
                ds.push(dth1);
                return Self { n, xi: xs, theta: ts, dtheta: ds, xi1, omega: -xi1 * xi1 * dth1 };
            }
            x = xnew;
            y = ynew;
            xs.push(x);
            ts.push(y[0]);
            ds.push(y[1]);
        }
    }

    /// Central density / mean density
    pub fn central_condensation(&self) -> f64 {
        self.xi1.powi(3) / (3.0 * self.omega)
    }
}

/// Find the zero of θ in [x0,x1] by cubic Hermite interpolation using the values and slopes at both ends.
fn refine_root(x0: f64, y0: [f64; 2], _x1: f64, y1: [f64; 2], h: f64) -> f64 {
    let herm = |s: f64| {
        let (s2, s3) = (s * s, s * s * s);
        (2.0 * s3 - 3.0 * s2 + 1.0) * y0[0]
            + (s3 - 2.0 * s2 + s) * h * y0[1]
            + (-2.0 * s3 + 3.0 * s2) * y1[0]
            + (s3 - s2) * h * y1[1]
    };
    // bisection (the function is monotonic, so it always converges)
    let (mut a, mut b) = (0.0, 1.0);
    for _ in 0..60 {
        let m = 0.5 * (a + b);
        if herm(m) > 0.0 {
            a = m
        } else {
            b = m
        }
    }
    x0 + 0.5 * (a + b) * h
}

/// Mean molecular weight μ of a fully ionized gas (1/μ = 2X + 3Y/4 + Z/2)
pub fn mean_molecular_weight(x: f64, z: f64) -> f64 {
    let y = 1.0 - x - z;
    1.0 / (2.0 * x + 0.75 * y + 0.5 * z)
}

/// Eddington standard model: an n=3 polytrope assuming β = P_gas/P is constant throughout the star.
///
/// Given M, K is fixed, and from K, β follows from Eddington's quartic equation
///   (1-β)/β⁴ = (a/3) (μ m_u / k)⁴ K³
/// The radius R is a free parameter for n=3, so it is given from outside.
/// Returns a Profile thinned to `npts` points from the center to the surface.
pub fn eddington_standard_model(mass_msun: f64, radius_rsun: f64, x: f64, z: f64, npts: usize) -> (Profile, f64) {
    let le = LaneEmden::solve(3.0, 1.0e-3);
    let m = mass_msun * MSUN;
    let r = radius_rsun * RSUN;
    let mu = mean_molecular_weight(x, z);

    // M = 4π ω (K/(πG))^{3/2}  →  K
    let k_poly = PI * G * (m / (4.0 * PI * le.omega)).powf(2.0 / 3.0);
    let rhs = A_RAD / 3.0 * (mu * M_U / K_B).powi(4) * k_poly.powi(3);
    let beta = solve_quartic_beta(rhs);

    let rho_mean = m / (4.0 / 3.0 * PI * r.powi(3));
    let rho_c = rho_mean * le.central_condensation();

    let mut prof = Profile { age_yr: 0.0, mass_msun, ..Default::default() };
    let last = le.xi.len() - 1;
    for i in 0..npts {
        // split the indices evenly rather than uniformly in ξ, so the mass coordinate does not become coarse
        let j = ((i as f64 / (npts - 1) as f64) * last as f64).round() as usize;
        let (xi, th, dth) = (le.xi[j], le.theta[j].max(0.0), le.dtheta[j]);
        let rho = rho_c * th.powi(3);
        let p = k_poly * rho.powf(4.0 / 3.0);
        let t = if rho > 0.0 { beta * p * mu * M_U / (K_B * rho) } else { 0.0 };
        prof.q.push((-xi * xi * dth / le.omega).clamp(0.0, 1.0) + 0.0); // +0.0 removes -0
        prof.r_rsun.push(radius_rsun * xi / le.xi1);
        prof.temperature.push(t);
        prof.density.push(rho);
        prof.pressure.push(p);
    }
    (prof, beta)
}

/// Solve (1-β)/β⁴ = rhs for β∈(0,1) (the left-hand side decreases monotonically in β).
fn solve_quartic_beta(rhs: f64) -> f64 {
    let (mut a, mut b): (f64, f64) = (1.0e-6, 1.0);
    for _ in 0..100 {
        let m = 0.5 * (a + b);
        if (1.0 - m) / m.powi(4) > rhs {
            a = m
        } else {
            b = m
        }
    }
    0.5 * (a + b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        ((a - b) / b).abs() < rel
    }

    #[test]
    fn analytic_n0_n1() {
        // n=0: ξ₁=√6, n=1: ξ₁=π
        assert!(close(LaneEmden::solve(0.0, 1e-3).xi1, 6f64.sqrt(), 1e-6));
        assert!(close(LaneEmden::solve(1.0, 1e-3).xi1, PI, 1e-6));
    }

    #[test]
    fn tabulated_n3() {
        // table of Chandrasekhar (1939): ξ₁ = 6.89685, ω₃ = 2.01824, ρc/ρ̄ = 54.1825
        let le = LaneEmden::solve(3.0, 1e-3);
        assert!(close(le.xi1, 6.89685, 1e-5));
        assert!(close(le.omega, 2.01824, 1e-5));
        assert!(close(le.central_condensation(), 54.1825, 1e-5));
    }

    #[test]
    fn eddington_sun() {
        // Eddington model of the Sun (μ≈0.61): textbook values 1-β ≈ 0.003 μ⁴ (M/M☉)² ≈ 4e-4, Tc ≈ 1.2e7 K
        let (p, beta) = eddington_standard_model(1.0, 1.0, 0.70, 0.014, 200);
        assert!((3e-4..6e-4).contains(&(1.0 - beta)), "beta={beta}");
        assert!((1.1e7..1.4e7).contains(&p.temperature[0]), "Tc={}", p.temperature[0]);
        assert!((p.q[p.len() - 1] - 1.0).abs() < 1e-6);
    }
}
