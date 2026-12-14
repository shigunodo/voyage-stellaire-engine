//! Loading and interpolation of the tables exported from MESA (tools/mesa/export).
//!
//! - Two-dimensional tables (logT × logQ or logR) use bicubic Hermite interpolation. The first derivatives at the nodes
//!   are the exact partial derivatives returned by MESA; only the cross derivative f_xy is built by finite differences.
//!   Quantities without partial derivatives (the EOS partial derivatives themselves) get nodal derivatives from finite differences (Catmull–Rom style).
//!   Both keep the value and first derivatives continuous, so the Jacobian of the Newton method is smooth.
//! - The composition direction (X) is linear interpolation between two adjacent tables.
//! - For cores after He burning, layers with increased metallicity Zm at X = 0 can be held (EOS and opacity).
//!   The value is f(X, Z₀) + [g(Zm) − g(Z₀)] (g is linear interpolation in Zm over the X = 0 layers),
//!   i.e. a correction for the added metals on top of the main layers (Z₀ = 0.014 with varying X).
//! - Outside the table range, values are clamped to the edge.

use serde::Deserialize;
use std::f64::consts::LN_10;

#[derive(Deserialize, Debug, Clone, Copy)]
pub struct Axis {
    pub min: f64,
    pub step: f64,
    pub n: usize,
}

impl Axis {
    /// Index i (0..n-2) of the interval containing x and the position t∈[0,1] within it
    #[inline]
    fn locate(&self, x: f64) -> (usize, f64) {
        let s = ((x - self.min) / self.step).clamp(0.0, (self.n - 1) as f64);
        let i = (s.floor() as usize).min(self.n - 2);
        (i, s - i as f64)
    }
}

/// One quantity on one 2D grid: value f and nodal derivatives fx, fy with respect to grid coordinates (built by finite differences if absent).
struct Field {
    f: Vec<f64>,
    fx: Option<Vec<f64>>,
    fy: Option<Vec<f64>>,
}

/// Grid in (x=logT, y=logQ/logR) and the layers for each composition X.
pub struct Grid2 {
    pub x: Axis,
    pub y: Axis,
    pub xs: Vec<f64>,
    /// Metallicity Z₀ of the main layers
    pub z0: f64,
    /// Zm of the layers with increased metallicity at X = 0 (empty means no correction). Their layer indices start at xs.len()
    pub zs: Vec<f64>,
    /// fields[ifield][ilayer]
    fields: Vec<Vec<Field>>,
}

/// Interpolation result: value and partial derivatives with respect to x, y, X, Zm
#[derive(Debug, Clone, Copy)]
pub struct Interp {
    pub f: f64,
    pub dx: f64,
    pub dy: f64,
    pub dxc: f64,
    pub dzm: f64,
}

#[inline]
fn hermite(t: f64) -> ([f64; 4], [f64; 4]) {
    // h00, h10, h01, h11 and their derivatives
    let (t2, t3) = (t * t, t * t * t);
    (
        [2.0 * t3 - 3.0 * t2 + 1.0, t3 - 2.0 * t2 + t, -2.0 * t3 + 3.0 * t2, t3 - t2],
        [6.0 * t2 - 6.0 * t, 3.0 * t2 - 4.0 * t + 1.0, -6.0 * t2 + 6.0 * t, 3.0 * t2 - 2.0 * t],
    )
}

impl Grid2 {
    #[inline]
    fn idx(&self, ix: usize, iy: usize) -> usize {
        iy * self.x.n + ix
    }

    /// f, fx, fy, fxy at node (ix, iy) (per grid coordinate)
    #[inline]
    fn node(&self, fld: &Field, ix: usize, iy: usize) -> [f64; 4] {
        let (nx, ny) = (self.x.n, self.y.n);
        let f = |i: usize, j: usize| fld.f[self.idx(i, j)];
        let (xm, xp) = (ix.saturating_sub(1), (ix + 1).min(nx - 1));
        let (ym, yp) = (iy.saturating_sub(1), (iy + 1).min(ny - 1));
        let (hx, hy) = ((xp - xm) as f64 * self.x.step, (yp - ym) as f64 * self.y.step);
        let fx = match &fld.fx {
            Some(v) => v[self.idx(ix, iy)],
            None => (f(xp, iy) - f(xm, iy)) / hx,
        };
        let fy = match &fld.fy {
            Some(v) => v[self.idx(ix, iy)],
            None => (f(ix, yp) - f(ix, ym)) / hy,
        };
        let fxy = match &fld.fx {
            Some(v) => (v[self.idx(ix, yp)] - v[self.idx(ix, ym)]) / hy,
            None => (f(xp, yp) - f(xp, ym) - f(xm, yp) + f(xm, ym)) / (hx * hy),
        };
        [f(ix, iy), fx, fy, fxy]
    }

    fn eval_layer(&self, fld: &Field, x: f64, y: f64) -> (f64, f64, f64) {
        let (ix, t) = self.x.locate(x);
        let (iy, u) = self.y.locate(y);
        let (dx, dy) = (self.x.step, self.y.step);
        let (ht, dht) = hermite(t);
        let (hu, dhu) = hermite(u);
        let (mut f, mut fx, mut fy) = (0.0, 0.0, 0.0);
        for (a, b) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
            let n = self.node(fld, ix + a, iy + b);
            // corner a (x direction) uses h0a / h1a, corner b (y direction) uses h0b / h1b
            let (pa, qa) = (2 * a, 2 * a + 1);
            let (pb, qb) = (2 * b, 2 * b + 1);
            let wx = [ht[pa], ht[qa] * dx];
            let wy = [hu[pb], hu[qb] * dy];
            let dwx = [dht[pa] / dx, dht[qa]];
            let dwy = [dhu[pb] / dy, dhu[qb]];
            let c = [[n[0], n[2]], [n[1], n[3]]];
            // c[i][j]: i=0 value / i=1 x derivative, j=0 / j=1 y derivative
            for i in 0..2 {
                for j in 0..2 {
                    let v = c[i][j];
                    f += wx[i] * wy[j] * v;
                    fx += dwx[i] * wy[j] * v;
                    fy += wx[i] * dwy[j] * v;
                }
            }
        }
        (f, fx, fy)
    }

    /// Interpolate quantity ifield at (x, y, X, Zm)
    pub fn eval(&self, ifield: usize, x: f64, y: f64, xc: f64, zm: f64) -> Interp {
        let layers = &self.fields[ifield];
        let xs = &self.xs;
        let n = xs.len();
        let mut r = if n == 1 {
            let (f, dx, dy) = self.eval_layer(&layers[0], x, y);
            Interp { f, dx, dy, dxc: 0.0, dzm: 0.0 }
        } else {
            let mut k = 0;
            while k + 2 < n && xc > xs[k + 1] {
                k += 1;
            }
            let w = ((xc - xs[k]) / (xs[k + 1] - xs[k])).clamp(0.0, 1.0);
            let (f0, x0, y0) = self.eval_layer(&layers[k], x, y);
            let (f1, x1, y1) = self.eval_layer(&layers[k + 1], x, y);
            // outside the X range of the table the value is clamped, so the derivative in X is 0
            let dxc = if xc >= xs[0] && xc <= xs[n - 1] { (f1 - f0) / (xs[k + 1] - xs[k]) } else { 0.0 };
            Interp { f: f0 + w * (f1 - f0), dx: x0 + w * (x1 - x0), dy: y0 + w * (y1 - y0), dxc, dzm: 0.0 }
        };
        // metallicity correction: g(Zm) − g(Z₀). The nodes of g are [Z₀ (main layer X=0), zs...]
        // (Zm can exceed Z₀ slightly by rounding error, so an excess below 1e-8 is ignored; the correction is about 1e-7)
        if !self.zs.is_empty() && zm > self.z0 + 1e-8 {
            let nz = self.zs.len();
            let zat = |i: usize| if i == 0 { self.z0 } else { self.zs[i - 1] };
            let lay = |i: usize| if i == 0 { 0 } else { n + i - 1 };
            let mut k = 0;
            while k + 1 < nz && zm > zat(k + 1) {
                k += 1;
            }
            let (za, zb) = (zat(k), zat(k + 1));
            let w = ((zm - za) / (zb - za)).clamp(0.0, 1.0);
            let base = self.eval_layer(&layers[0], x, y);
            let ga = if k == 0 { base } else { self.eval_layer(&layers[lay(k)], x, y) };
            let gb = self.eval_layer(&layers[lay(k + 1)], x, y);
            r.f += ga.0 + w * (gb.0 - ga.0) - base.0;
            r.dx += ga.1 + w * (gb.1 - ga.1) - base.1;
            r.dy += ga.2 + w * (gb.2 - ga.2) - base.2;
            r.dzm = if zm <= zat(nz) { (gb.0 - ga.0) / (zb - za) } else { 0.0 };
        }
        r
    }
}

#[derive(Deserialize)]
struct EosMeta {
    #[serde(rename = "X")]
    x: Vec<f64>,
    #[serde(rename = "Z", default)]
    z: f64,
    #[serde(rename = "Zm", default)]
    zm: Vec<f64>,
    #[serde(rename = "logT")]
    log_t: Axis,
    #[serde(rename = "logQ")]
    log_q: Axis,
    #[serde(default)]
    dtype: Option<String>,
}

#[derive(Deserialize)]
struct KapMeta {
    #[serde(rename = "X")]
    x: Vec<f64>,
    #[serde(rename = "Z", default)]
    z: f64,
    #[serde(rename = "Zm", default)]
    zm: Vec<f64>,
    #[serde(rename = "logT")]
    log_t: Axis,
    #[serde(rename = "logR")]
    log_r: Axis,
    #[serde(default)]
    dtype: Option<String>,
}

/// Read raw table data (little-endian) as a sequence of f64.
/// dtype is "f64" (the original exported from MESA; default) or "f32" (shrunk for delivery to browsers).
pub fn read_floats(bytes: &[u8], dtype: Option<&str>) -> Result<Vec<f64>, String> {
    match dtype.unwrap_or("f64") {
        "f64" => Ok(bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()),
        "f32" => Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()),
        d => Err(format!("unsupported dtype: {d}")),
    }
}

/// Indices of the EOS quantities (ifield of Grid2::eval)
pub mod eos_field {
    pub const LN_PGAS: usize = 0;
    pub const DLNPGAS_DLND: usize = 1;
    pub const DLNPGAS_DLNT: usize = 2;
    pub const LN_EGAS: usize = 3;
    pub const DLNEGAS_DLND: usize = 4;
    pub const DLNEGAS_DLNT: usize = 5;
    pub const LN_FREE_E: usize = 6;
    pub const ETA: usize = 7;
}

/// EOS table: x = logT, y = logQ = logRho - 2 logT + 12
pub fn load_eos(json: &str, bin: &[u8]) -> Result<Grid2, String> {
    let m: EosMeta = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let raw = read_floats(bin, m.dtype.as_deref())?;
    let (nt, nq, nx) = (m.log_t.n, m.log_q.n, m.x.len() + m.zm.len());
    if raw.len() != nx * nq * nt * 8 {
        return Err(format!("eos.bin has the wrong size: {} != {}", raw.len(), nx * nq * nt * 8));
    }
    let npt = nt * nq;
    let mut fields: Vec<Vec<Field>> = (0..8).map(|_| Vec::new()).collect();
    for ix in 0..nx {
        let get = |k: usize, f: usize| raw[(ix * npt + k) * 8 + f];
        // value quantities (lnPgas, lnEgas) keep MESA's exact partial derivatives converted to derivatives in grid coordinates:
        //   since lnρ = ln10 (logQ + 2 logT - 12),
        //   ∂f/∂logT|Q = ln10 (∂f/∂lnT + 2 ∂f/∂lnρ),  ∂f/∂logQ|T = ln10 ∂f/∂lnρ
        for (fv, fd, ft) in [(0usize, 1usize, 2usize), (3, 4, 5)] {
            let f: Vec<f64> = (0..npt).map(|k| get(k, fv)).collect();
            let fx: Vec<f64> = (0..npt).map(|k| LN_10 * (get(k, ft) + 2.0 * get(k, fd))).collect();
            let fy: Vec<f64> = (0..npt).map(|k| LN_10 * get(k, fd)).collect();
            fields[fv].push(Field { f, fx: Some(fx), fy: Some(fy) });
        }
        for fi in [1usize, 2, 4, 5, 6, 7] {
            let f: Vec<f64> = (0..npt).map(|k| get(k, fi)).collect();
            fields[fi].push(Field { f, fx: None, fy: None });
        }
    }
    Ok(Grid2 { x: m.log_t, y: m.log_q, xs: m.x, z0: m.z, zs: m.zm, fields })
}

/// Opacity table: x = logT, y = logR = logRho - 3 logT + 18; the only quantity is log10 κ
pub fn load_kap(json: &str, bin: &[u8]) -> Result<Grid2, String> {
    let m: KapMeta = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let raw = read_floats(bin, m.dtype.as_deref())?;
    let (nt, nr, nx) = (m.log_t.n, m.log_r.n, m.x.len() + m.zm.len());
    if raw.len() != nx * nr * nt * 3 {
        return Err("kap.bin has the wrong size".into());
    }
    let npt = nt * nr;
    let mut layers = Vec::new();
    for ix in 0..nx {
        let get = |k: usize, f: usize| raw[(ix * npt + k) * 3 + f];
        // derivatives of log10κ: ∂log10κ/∂logT|R = dlnκ/dlnT + 3 dlnκ/dlnρ,  ∂log10κ/∂logR|T = dlnκ/dlnρ
        let f: Vec<f64> = (0..npt).map(|k| get(k, 0)).collect();
        let fx: Vec<f64> = (0..npt).map(|k| get(k, 2) + 3.0 * get(k, 1)).collect();
        let fy: Vec<f64> = (0..npt).map(|k| get(k, 1)).collect();
        layers.push(Field { f, fx: Some(fx), fy: Some(fy) });
    }
    Ok(Grid2 { x: m.log_t, y: m.log_r, xs: m.x, z0: m.z, zs: m.zm, fields: vec![layers] })
}

#[derive(Deserialize)]
struct NeuMeta {
    layers: Vec<String>,
    #[serde(rename = "logT")]
    log_t: Axis,
    #[serde(rename = "logRho")]
    log_rho: Axis,
    floor: f64,
    #[serde(default)]
    dtype: Option<String>,
}

/// Thermal neutrino table: x = logT, y = logRho; the quantity is log10(ε_ν + floor).
/// The layers are compositions (0: He, 1: C/O), and xs = [0, 1] of the returned Grid2 serves as the coordinate of their fraction.
pub fn load_neu(json: &str, bin: &[u8]) -> Result<(Grid2, f64), String> {
    let m: NeuMeta = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let raw = read_floats(bin, m.dtype.as_deref())?;
    let (nt, nd, nl) = (m.log_t.n, m.log_rho.n, m.layers.len());
    if raw.len() != nl * nd * nt * 3 {
        return Err("neu.bin has the wrong size".into());
    }
    let npt = nt * nd;
    let mut layers = Vec::new();
    for il in 0..nl {
        let get = |k: usize, f: usize| raw[(il * npt + k) * 3 + f];
        let f: Vec<f64> = (0..npt).map(|k| get(k, 0)).collect();
        let fx: Vec<f64> = (0..npt).map(|k| LN_10 * get(k, 1)).collect();
        let fy: Vec<f64> = (0..npt).map(|k| LN_10 * get(k, 2)).collect();
        layers.push(Field { f, fx: Some(fx), fy: Some(fy) });
    }
    let xs: Vec<f64> = (0..nl).map(|i| i as f64 / (nl - 1).max(1) as f64).collect();
    Ok((Grid2 { x: m.log_t, y: m.log_rho, xs, z0: 0.0, zs: vec![], fields: vec![layers] }, m.floor))
}

/// One-dimensional table (reaction rates). log10 values are interpolated with monotonicity-preserving cubic Hermite interpolation (Fritsch–Butland).
/// The rate tables stick to a floor value (10⁻³⁰⁰) at low temperatures, and ordinary finite-difference derivatives
/// overshoot strongly just before the cliff so that 10^f overflows. Taking the nodal derivative as the harmonic mean of the adjacent slopes (0 if their signs differ)
/// keeps the interpolant within the range of the original data.
pub struct Table1 {
    pub axis: Axis,
    pub v: Vec<f64>,
}

impl Table1 {
    /// Value and d/dx
    pub fn eval(&self, x: f64) -> (f64, f64) {
        let (i, t) = self.axis.locate(x);
        let n = self.axis.n;
        let h = self.axis.step;
        let sec = |k: usize| (self.v[k + 1] - self.v[k]) / h; // slope of interval [k, k+1]
        let d = |k: usize| {
            if k == 0 {
                sec(0)
            } else if k == n - 1 {
                sec(n - 2)
            } else {
                let (s0, s1) = (sec(k - 1), sec(k));
                if s0 * s1 <= 0.0 { 0.0 } else { 2.0 * s0 * s1 / (s0 + s1) }
            }
        };
        let (hh, dh) = hermite(t);
        let (y0, y1, m0, m1) = (self.v[i], self.v[i + 1], d(i), d(i + 1));
        let f = hh[0] * y0 + hh[1] * h * m0 + hh[2] * y1 + hh[3] * h * m1;
        let fx = (dh[0] * y0 + dh[2] * y1) / h + dh[1] * m0 + dh[3] * m1;
        (f, fx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The interpolant stays within the range of the data even with a cliff (-300 → -80)
    #[test]
    fn table1_monotone_no_overshoot() {
        let mut v = vec![-300.0; 10];
        for (i, x) in v.iter_mut().enumerate().skip(5) {
            *x = -80.0 + i as f64;
        }
        let t = Table1 { axis: Axis { min: 0.0, step: 1.0, n: 10 }, v };
        for k in 0..900 {
            let x = k as f64 * 0.01;
            let (f, _) = t.eval(x);
            assert!((-300.0 - 1e-9..=-70.0).contains(&f), "x={x} f={f}");
        }
    }

    /// A table built from an analytic function reproduces the function's values and derivatives
    #[test]
    fn bicubic_reproduces_smooth_function() {
        let ax = Axis { min: 0.0, step: 0.1, n: 31 };
        let ay = Axis { min: -1.0, step: 0.2, n: 21 };
        let g = |x: f64, y: f64| (x * 1.3).sin() * (y * 0.7).cos() + 0.3 * x * y;
        let gx = |x: f64, y: f64| 1.3 * (x * 1.3).cos() * (y * 0.7).cos() + 0.3 * y;
        let gy = |x: f64, y: f64| -0.7 * (x * 1.3).sin() * (y * 0.7).sin() + 0.3 * x;
        let mut f = vec![];
        let mut fx = vec![];
        let mut fy = vec![];
        for j in 0..ay.n {
            for i in 0..ax.n {
                let (x, y) = (ax.min + i as f64 * ax.step, ay.min + j as f64 * ay.step);
                f.push(g(x, y));
                fx.push(gx(x, y));
                fy.push(gy(x, y));
            }
        }
        let fld = |f: &Vec<f64>| Field { f: f.clone(), fx: Some(fx.clone()), fy: Some(fy.clone()) };
        let grid = Grid2 { x: ax, y: ay, xs: vec![0.0, 1.0], z0: 0.0, zs: vec![], fields: vec![vec![fld(&f), fld(&f)]] };
        let (x, y) = (1.234, 0.567);
        let r = grid.eval(0, x, y, 0.5, 0.0);
        assert!((r.f - g(x, y)).abs() < 1e-5, "{} {}", r.f, g(x, y));
        assert!((r.dx - gx(x, y)).abs() < 1e-3);
        assert!((r.dy - gy(x, y)).abs() < 1e-3);
    }
}
