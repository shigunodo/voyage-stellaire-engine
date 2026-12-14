//! Dual numbers `Dual<N>` for forward-mode automatic differentiation, and the numeric trait `Real` shared with f64.
//!
//! As with MESA's auto_diff, a physics formula written once yields, together with its value,
//! the partial derivatives with respect to N independent variables (one row of the Jacobian).
//! N is a const generic, so there is no heap allocation and everything is inlined.

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// Minimal set of operations for writing physics formulas for both f64 and Dual<N>.
pub trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    fn cst(v: f64) -> Self;
    fn val(&self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn powf(self, p: f64) -> Self;
    fn powi(self, p: i32) -> Self;
    fn cos(self) -> Self;
    fn sin(self) -> Self;
    fn recip(self) -> Self {
        Self::cst(1.0) / self
    }
    fn cbrt(self) -> Self {
        self.powf(1.0 / 3.0)
    }
    fn exp10(self) -> Self {
        (self * std::f64::consts::LN_10).exp()
    }
    fn log10(self) -> Self {
        self.ln() * (1.0 / std::f64::consts::LN_10)
    }
    /// Larger of the two by value (the derivatives are taken from the chosen one as they are)
    fn max_r(self, o: Self) -> Self {
        if self.val() >= o.val() {
            self
        } else {
            o
        }
    }
    fn min_r(self, o: Self) -> Self {
        if self.val() <= o.val() {
            self
        } else {
            o
        }
    }
}

impl Real for f64 {
    fn cst(v: f64) -> Self {
        v
    }
    fn val(&self) -> f64 {
        *self
    }
    fn exp(self) -> Self {
        f64::exp(self)
    }
    fn ln(self) -> Self {
        f64::ln(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn powf(self, p: f64) -> Self {
        f64::powf(self, p)
    }
    fn powi(self, p: i32) -> Self {
        f64::powi(self, p)
    }
    fn cos(self) -> Self {
        f64::cos(self)
    }
    fn sin(self) -> Self {
        f64::sin(self)
    }
}

/// Value v and the partial derivatives d with respect to N independent variables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual<const N: usize> {
    pub v: f64,
    pub d: [f64; N],
}

impl<const N: usize> Dual<N> {
    #[inline]
    pub fn constant(v: f64) -> Self {
        Self { v, d: [0.0; N] }
    }
    /// The i-th independent variable itself
    #[inline]
    pub fn var(v: f64, i: usize) -> Self {
        let mut d = [0.0; N];
        d[i] = 1.0;
        Self { v, d }
    }
    /// Build a Dual from the value v and its derivative dv/dx with respect to a quantity x, inheriting the derivatives of x by the chain rule.
    #[inline]
    pub fn chain(v: f64, dv_dx: f64, x: &Self) -> Self {
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = dv_dx * x.d[i];
        }
        Self { v, d }
    }
    /// Two-variable version: value v, ∂v/∂x, ∂v/∂y
    #[inline]
    pub fn chain2(v: f64, dvx: f64, x: &Self, dvy: f64, y: &Self) -> Self {
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = dvx * x.d[i] + dvy * y.d[i];
        }
        Self { v, d }
    }
    /// Three-variable version
    #[inline]
    pub fn chain3(v: f64, dvx: f64, x: &Self, dvy: f64, y: &Self, dvz: f64, z: &Self) -> Self {
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = dvx * x.d[i] + dvy * y.d[i] + dvz * z.d[i];
        }
        Self { v, d }
    }
    /// Lift a Dual of a smaller dimension M into N dimensions, placing it at the position starting at offset.
    #[inline]
    pub fn lift<const M: usize>(x: &Dual<M>, offset: usize) -> Self {
        let mut d = [0.0; N];
        d[offset..offset + M].copy_from_slice(&x.d);
        Self { v: x.v, d }
    }
    #[inline]
    fn map(self, f: f64, df: f64) -> Self {
        let mut d = self.d;
        for x in d.iter_mut() {
            *x *= df;
        }
        Self { v: f, d }
    }
}

impl<const N: usize> Real for Dual<N> {
    #[inline]
    fn cst(v: f64) -> Self {
        Self::constant(v)
    }
    #[inline]
    fn val(&self) -> f64 {
        self.v
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.map(e, e)
    }
    #[inline]
    fn ln(self) -> Self {
        self.map(self.v.ln(), 1.0 / self.v)
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        self.map(s, 0.5 / s)
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        let f = self.v.powf(p);
        self.map(f, p * self.v.powf(p - 1.0))
    }
    #[inline]
    fn powi(self, p: i32) -> Self {
        let f = self.v.powi(p);
        self.map(f, p as f64 * self.v.powi(p - 1))
    }
    #[inline]
    fn cos(self) -> Self {
        self.map(self.v.cos(), -self.v.sin())
    }
    #[inline]
    fn sin(self) -> Self {
        self.map(self.v.sin(), self.v.cos())
    }
}

macro_rules! dual_binop {
    ($tr:ident, $f:ident, $tra:ident, $fa:ident, |$a:ident, $b:ident| $v:expr, |$da:ident, $db:ident| $dv:expr) => {
        impl<const N: usize> $tr for Dual<N> {
            type Output = Self;
            #[inline]
            fn $f(self, o: Self) -> Self {
                let ($a, $b) = (self.v, o.v);
                let mut d = [0.0; N];
                for i in 0..N {
                    let ($da, $db) = (self.d[i], o.d[i]);
                    d[i] = $dv;
                }
                Self { v: $v, d }
            }
        }
        impl<const N: usize> $tra for Dual<N> {
            #[inline]
            fn $fa(&mut self, o: Self) {
                *self = $tr::$f(*self, o);
            }
        }
    };
}
dual_binop!(Add, add, AddAssign, add_assign, |a, b| a + b, |da, db| da + db);
dual_binop!(Sub, sub, SubAssign, sub_assign, |a, b| a - b, |da, db| da - db);
dual_binop!(Mul, mul, MulAssign, mul_assign, |a, b| a * b, |da, db| da * b + a * db);

impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        let inv = 1.0 / o.v;
        let q = self.v * inv;
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = (self.d[i] - q * o.d[i]) * inv;
        }
        Self { v: q, d }
    }
}
impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.map(-self.v, -1.0)
    }
}
impl<const N: usize> Add<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn add(self, o: f64) -> Self {
        Self { v: self.v + o, d: self.d }
    }
}
impl<const N: usize> Sub<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn sub(self, o: f64) -> Self {
        Self { v: self.v - o, d: self.d }
    }
}
impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn mul(self, o: f64) -> Self {
        self.map(self.v * o, o)
    }
}
impl<const N: usize> Div<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: f64) -> Self {
        self.map(self.v / o, 1.0 / o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f<T: Real>(x: T, y: T) -> T {
        (x * y + x.powf(1.5)).ln() / (y.exp() + 2.0) + (x / y).sqrt().cos()
    }

    #[test]
    fn matches_finite_difference() {
        let (x0, y0) = (1.3, 0.7);
        let x = Dual::<2>::var(x0, 0);
        let y = Dual::<2>::var(y0, 1);
        let r = f(x, y);
        let h = 1e-6;
        let fx = (f(x0 + h, y0) - f(x0 - h, y0)) / (2.0 * h);
        let fy = (f(x0, y0 + h) - f(x0, y0 - h)) / (2.0 * h);
        assert!((r.v - f(x0, y0)).abs() < 1e-14);
        assert!((r.d[0] - fx).abs() < 1e-8, "{} vs {}", r.d[0], fx);
        assert!((r.d[1] - fy).abs() < 1e-8);
    }
}
