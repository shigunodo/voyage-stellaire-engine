//! Mesh adjustment (splitting and merging zones).
//!
//! After the main sequence, the H-burning shell moves outward in mass coordinate, and T, L and composition change sharply within it.
//! With fixed zones, the luminosity jumps every time the shell crosses a zone, and the timestep shrinks.
//! So after each step, zones are split in two where adjacent zones differ strongly, and pairs are merged where they differ little
//! (a simplified version of the idea of MESA's mesh_adjust).
//!
//! - Split: a zone is halved in mass. Composition, ln T and ln ρ are distributed using slopes to the neighbors limited by minmod
//!   (the mass of each species is conserved). The radius of the face in between follows from the ratio of the volumes of the two halves.
//! - Merge: the masses and compositions of two zones are added; the density follows from the volume, and the temperature is the mass-weighted mean.
//! - A few zones at the surface and places with large differences in the variables are not merged. The number of zones is capped.

use crate::micro::{self, Micro, NSPEC};
use crate::star::{eval_cell, Star, I_L, I_LND, I_LNR, I_LNT, I_X, NV};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
/// Target differences between adjacent zones (split above this; merge if the result stays below 0.5 times this)
pub struct MeshCtrl {
    pub dlnp: f64,
    pub dlnt: f64,
    pub dlnd: f64,
    pub dx: f64,
    /// Difference in ln κ. In the H and He ionization zones κ changes by orders of magnitude while T changes little, and if this region is coarse the Newton method does not converge
    pub dlnk: f64,
    /// Upper weight below which merging is allowed (splitting happens above 1; the gap prevents back-and-forth splitting and merging)
    pub merge_w: f64,
    /// Luminosity produced (or lost) in one zone, as a fraction of the maximum luminosity of the star
    pub dl: f64,
    /// Mass of one zone as a fraction of the total mass
    pub dq: f64,
    /// Width of one zone in ln r (except the central zone)
    pub dlnr: f64,
    /// Upper limit of the mass ratio to the neighboring zone
    pub ratio: f64,
    /// Lower mass limit of zones split because of composition differences (fraction of the total mass; corresponds to MESA's min_dq_for_xa).
    /// A composition discontinuity does not shrink however finely it is zoned, so without a lower limit splitting would never stop
    pub dq_min_x: f64,
    /// Zones lighter than this are never split, whatever the reason
    pub dq_min: f64,
    pub n_max: usize,
    /// This many zones counted from the surface are left untouched (near the atmospheric boundary condition)
    pub n_surf: usize,
    /// This mass range from the surface (fraction of the total mass) is left untouched. The initial mesh is already fine there,
    /// and it contains the H and He ionization zones. Adding or removing zones there makes the Newton method fail to converge through interpolation errors
    pub q_surf: f64,
}

impl Default for MeshCtrl {
    fn default() -> Self {
        Self {
            dlnp: 0.25,
            dlnt: 0.08,
            dlnd: 0.3,
            dx: 0.03,
            dlnk: 0.25,
            merge_w: 0.35,
            dl: 0.05,
            dq: 0.006,
            dlnr: 0.12,
            ratio: 3.0,
            dq_min_x: 1e-4,
            dq_min: 1e-9,
            n_max: 1200,
            n_surf: 4,
            q_surf: 1e-3,
        }
    }
}

/// Lower mass limit (fraction of the total mass) for splitting envelope zones with steep ln ρ. Surface zones are originally about this fine
const DQ_MIN_DEEP: f64 = 1e-13;

/// Species whose differences are examined (trace species such as He3 and N14 are ignored)
const XS_WATCH: [usize; 5] = [micro::H1, micro::HE4, micro::C12, micro::O16, micro::NE20];

fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

impl Star {
    /// Split and merge zones. Returns true if anything changed (the caller then rebuilds the mixing coefficients and the "previous state")
    pub fn remesh(&mut self, micro: &Micro, ctrl: &MeshCtrl) -> bool {
        let n = self.n;
        if n < 8 {
            return false;
        }
        let v = &self.v;
        let cells: Vec<_> = (0..n).map(|k| eval_cell(micro, &v[k])).collect();
        let lnp: Vec<f64> = cells.iter().map(|c| c.eos.lnp).collect();
        let lnk: Vec<f64> = cells.iter().map(|c| c.kap.ln()).collect();
        let lmax = v.iter().map(|c| c[I_L].abs()).fold(1e-3, f64::max);
        let mt = self.m_total;
        // weight of face j (between zones j-1 and j)
        let face_w = |j: usize| -> f64 {
            let (a, b) = (&v[j - 1], &v[j]);
            let mut w = ((lnp[j - 1] - lnp[j]) / ctrl.dlnp).abs();
            w = w.max(((a[I_LNT] - b[I_LNT]) / ctrl.dlnt).abs());
            w = w.max(((a[I_LND] - b[I_LND]) / ctrl.dlnd).abs());
            w = w.max(((lnk[j - 1] - lnk[j]) / ctrl.dlnk).abs());
            if self.dm[j - 1].min(self.dm[j]) >= ctrl.dq_min_x * mt {
                for &i in &XS_WATCH {
                    w = w.max(((a[I_X + i] - b[I_X + i]) / ctrl.dx).abs());
                }
            }
            w
        };
        // weight of zone k (variation within the zone)
        let cell_w = |k: usize, dm: f64| -> f64 {
            let l_in = if k + 1 < n { v[k + 1][I_L] } else { 0.0 };
            let mut w = ((v[k][I_L] - l_in) / lmax / ctrl.dl).abs();
            w = w.max(dm / mt / ctrl.dq);
            // the width in ln r is ignored near the center (r ∝ m^(1/3), so splitting does not shrink the width and splitting would never stop)
            if k + 1 < n && self.m_face[k + 1] > 0.01 * mt {
                w = w.max(((v[k][I_LNR] - v[k + 1][I_LNR]) / ctrl.dlnr).abs());
            }
            w
        };
        let fw: Vec<f64> = (0..=n).map(|j| if j >= 1 && j < n { face_w(j) } else { 0.0 }).collect();
        // number of untouched envelope zones
        let n_surf = {
            let mut k = ctrl.n_surf;
            while k < n && self.m_face[k] > (1.0 - ctrl.q_surf) * mt {
                k += 1;
            }
            k
        };

        // --- zones to split ---
        // In the envelope (q > 1 − q_surf), except for the n_surf zones at the surface, split only where the ln T difference to the neighbor
        // exceeds twice the target (no merging). In the H ionization zone of yellow supergiants ln T changes by as much as 0.2 in one zone, and
        // without splitting the temperature gradient equations stopped converging (blue loop of 8 M☉, Hertzsprung gap crossing of 40 M☉). Applying the other criteria
        // to the envelope as well split zones every step at the sharp density and opacity changes near the photosphere, and the number of zones hit the cap.
        // Where log T > 5 (deeper than the photosphere and the H/He ionization zones) the ln ρ difference is also checked. In stripped He stars (WR stars) the iron opacity bump
        // (log T ≈ 5.2–5.4) lies within this range, about 10⁻⁸ M☉ below the surface, and at the base of the inflated envelope ln ρ changed by as much as 1.6 in one zone,
        // making the Newton method oscillate (a solar-metallicity 30 M☉ star after stripping).
        let deep = |k: usize| v[k][I_LNT] > 5.0 * std::f64::consts::LN_10;
        let mut split = vec![false; n];
        // splits due to steep ln ρ. The inflated envelope has very little mass, so zones lighter than dq_min are split down to DQ_MIN_DEEP
        let mut split_d = vec![false; n];
        for j in (ctrl.n_surf + 1)..n_surf.min(n) {
            let steep_t = ((v[j - 1][I_LNT] - v[j][I_LNT]) / ctrl.dlnt).abs() > 2.0;
            let steep_d = deep(j - 1) && deep(j) && ((v[j - 1][I_LND] - v[j][I_LND]) / ctrl.dlnd).abs() > 2.0;
            if steep_t || steep_d {
                if self.dm[j - 1] >= 0.67 * self.dm[j] && j - 1 >= ctrl.n_surf {
                    split[j - 1] = true;
                    split_d[j - 1] |= steep_d;
                }
                if self.dm[j] >= 0.67 * self.dm[j - 1] {
                    split[j] = true;
                    split_d[j] |= steep_d;
                }
            }
        }
        for k in n_surf..n {
            if cell_w(k, self.dm[k]) > 1.0 {
                split[k] = true;
            }
        }
        for j in (n_surf + 1)..n {
            if fw[j] > 1.0 {
                // at a face with a large difference, split the more massive zone (both if comparable)
                let (a, b) = (self.dm[j - 1], self.dm[j]);
                if a >= 0.67 * b && j - 1 >= n_surf {
                    split[j - 1] = true;
                }
                if b >= 0.67 * a {
                    split[j] = true;
                }
            }
        }
        // also split zones whose mass ratio to a neighbor is too large (keeps a smooth sequence of zones)
        for k in n_surf..n {
            let nb = [k.checked_sub(1), if k + 1 < n { Some(k + 1) } else { None }];
            for j in nb.into_iter().flatten() {
                if self.dm[k] > ctrl.ratio * self.dm[j] {
                    split[k] = true;
                }
            }
        }
        for k in 0..n {
            let lim = if split_d[k] { DQ_MIN_DEEP } else { ctrl.dq_min };
            if self.dm[k] < 2.0 * lim * mt {
                split[k] = false;
            }
        }
        let mut n_split = split.iter().filter(|&&s| s).count();
        if n + n_split > ctrl.n_max {
            // if over the cap, keep the ones with the largest weights first
            let mut idx: Vec<usize> = (0..n).filter(|&k| split[k]).collect();
            idx.sort_by(|&a, &b| {
                let wa = cell_w(a, self.dm[a]).max(fw[a]).max(fw[a + 1]);
                let wb = cell_w(b, self.dm[b]).max(fw[b]).max(fw[b + 1]);
                wb.partial_cmp(&wa).unwrap()
            });
            let keep = ctrl.n_max.saturating_sub(n);
            for &k in idx.iter().skip(keep) {
                split[k] = false;
            }
            n_split = keep.min(idx.len());
        }

        // --- pairs (k, k+1) to merge ---
        let mut merge = vec![false; n]; // merge[k]: merge zones k and k+1
        let mut k = n_surf;
        while k + 1 < n {
            let ok = !split[k]
                && !split[k + 1]
                && fw[k + 1] < ctrl.merge_w
                && fw[k].max(if k + 2 <= n { fw[k + 2] } else { 0.0 }) < ctrl.merge_w
                && cell_w(k, self.dm[k] + self.dm[k + 1]).max(if k + 2 < n {
                    let wr = if self.m_face[k + 2] > 0.01 * mt {
                        ((v[k][I_LNR] - v[k + 2][I_LNR]) / ctrl.dlnr).abs()
                    } else {
                        0.0
                    };
                    ((v[k][I_L] - v[k + 2][I_L]) / lmax / ctrl.dl).abs().max(wr)
                } else {
                    0.0
                }) < ctrl.merge_w
                && {
                    // after merging, the mass ratio to the neighbors stays below (0.8 times) the limit; merging two equal zones gives a ratio of 2
                    let dmm = self.dm[k] + self.dm[k + 1];
                    let left = if k > 0 { self.dm[k - 1] } else { f64::INFINITY };
                    let right = if k + 2 < n { self.dm[k + 2] } else { f64::INFINITY };
                    dmm < 0.8 * ctrl.ratio * left.min(right)
                };
            if ok {
                merge[k] = true;
                k += 2;
            } else {
                k += 1;
            }
        }
        let n_merge = merge.iter().filter(|&&m| m).count();
        if std::env::var("STELLAR_MESHDEBUG").map(|v| v == "2").unwrap_or(false) {
            for k in (0..n).filter(|&k| split[k]).take(4) {
                eprintln!(
                    "  split k={k} m/M={:.3e} cell_w={:.2} fw_out={:.2} fw_in={:.2} dm/dm_out={:.2} dm/dm_in={:.2}",
                    self.m_face[k] / mt,
                    cell_w(k, self.dm[k]),
                    fw[k],
                    fw[k + 1],
                    if k > 0 { self.dm[k] / self.dm[k - 1] } else { 0.0 },
                    if k + 1 < n { self.dm[k] / self.dm[k + 1] } else { 0.0 }
                );
            }
        }
        if n_split == 0 && n_merge == 0 {
            return false;
        }

        // --- build the new sequence of zones (surface → center) ---
        let r3 = |k: usize| if k < n { (3.0 * v[k][I_LNR]).exp() } else { 0.0 };
        let mut nv: Vec<[f64; NV]> = Vec::with_capacity(n + n_split);
        let mut ndm: Vec<f64> = Vec::with_capacity(n + n_split);
        let mut k = 0;
        while k < n {
            if merge[k] {
                let (a, b) = (k, k + 1);
                let dm = self.dm[a] + self.dm[b];
                let mut c = v[a];
                for i in 0..NSPEC {
                    c[I_X + i] = (v[a][I_X + i] * self.dm[a] + v[b][I_X + i] * self.dm[b]) / dm;
                }
                let vol = 4.0 * PI / 3.0 * (r3(a) - r3(b + 1));
                c[I_LND] = (dm / vol).ln();
                c[I_LNT] = (v[a][I_LNT] * self.dm[a] + v[b][I_LNT] * self.dm[b]) / dm;
                nv.push(c);
                ndm.push(dm);
                k += 2;
            } else if split[k] {
                let dm = self.dm[k];
                // mass distance to the center of the neighboring zone
                let du = if k > 0 { 0.5 * (self.dm[k - 1] + dm) } else { f64::INFINITY };
                let dd = if k + 1 < n { 0.5 * (self.dm[k + 1] + dm) } else { f64::INFINITY };
                let slope = |i: usize| -> f64 {
                    let su = if k > 0 { (v[k - 1][i] - v[k][i]) / du } else { 0.0 };
                    let sd = if k + 1 < n { (v[k][i] - v[k + 1][i]) / dd } else { 0.0 };
                    if k == 0 {
                        sd
                    } else if k + 1 == n {
                        su
                    } else {
                        minmod(su, sd)
                    }
                };
                let mut up = v[k];
                let mut lo = v[k];
                for i in [I_LNT, I_LND].into_iter().chain((0..NSPEC).map(|i| I_X + i)) {
                    let s = slope(i) * 0.25 * dm;
                    up[i] = v[k][i] + s;
                    lo[i] = v[k][i] - s;
                }
                // face in between: luminosity is the mean of the inner and outer faces; radius from the volume ratio of the two halves
                let l_in = if k + 1 < n { v[k + 1][I_L] } else { 0.0 };
                let (vu, vl) = (1.0 / up[I_LND].exp(), 1.0 / lo[I_LND].exp());
                let frac = vl / (vu + vl);
                let (ro3, ri3) = (r3(k), r3(k + 1));
                let rm3 = ri3 + (ro3 - ri3) * frac;
                lo[I_LNR] = rm3.ln() / 3.0;
                lo[I_L] = 0.5 * (v[k][I_L] + l_in);
                // recompute the density from the volume and the mass (satisfies the volume equation exactly)
                up[I_LND] = (0.5 * dm / (4.0 * PI / 3.0 * (ro3 - rm3))).ln();
                lo[I_LND] = (0.5 * dm / (4.0 * PI / 3.0 * (rm3 - ri3))).ln();
                nv.push(up);
                ndm.push(0.5 * dm);
                nv.push(lo);
                ndm.push(0.5 * dm);
                k += 1;
            } else {
                nv.push(v[k]);
                ndm.push(self.dm[k]);
                k += 1;
            }
        }
        // renormalize the composition to sum to 1 (the split slopes shift the sum of the species slightly)
        for c in nv.iter_mut() {
            let mut s = 0.0;
            for i in 0..NSPEC {
                c[I_X + i] = c[I_X + i].max(0.0);
                s += c[I_X + i];
            }
            for i in 0..NSPEC {
                c[I_X + i] /= s;
            }
        }
        let nn = nv.len();
        let mut m_face = vec![0.0; nn];
        let mut acc = 0.0;
        for k in (0..nn).rev() {
            acc += ndm[k];
            m_face[k] = acc;
        }
        self.set_mesh(nv, ndm, m_face, micro);
        if std::env::var("STELLAR_MESHDEBUG").is_ok() {
            eprintln!("MESH model {}: {} → {} zones (split {n_split}, merge {n_merge})", self.model, n, nn);
        }
        true
    }
}
