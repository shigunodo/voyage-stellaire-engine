//! Build the grid of evolutionary tracks for star clusters.
//!
//! Resample the history (TSV) of `stellar life` so that the same "evolutionary milestone" gets the same index at every mass
//! (EEP: equivalent evolutionary phase; the same idea as Dotter 2016 and MIST). With tracks whose indices are aligned,
//! a star of an intermediate mass can be built by interpolating between points with the same index.
//!
//! Primary EEPs and the number of points placed between them:
//!   PreMS (first model) → ZAMS (nuclear burning 99% of the luminosity)   40 points, by path length on the HR diagram and in age
//!   ZAMS → TAMS (central hydrogen < 10⁻⁴)                               160 points, by central hydrogen (also usable for low-mass stars stopped midway)
//!   TAMS → helium ignition (RGB tip / Hertzsprung gap)                  120 points, by path length
//!   helium ignition → start of core helium burning (ZAHB / ZACHeB)       20 points, by path length (the flash jumps here at once;
//!                                                                         for stars without a flash, up to the luminosity minimum after ignition)
//!   core helium burning (→ central helium < 10⁻⁴)                       150 points, by central helium
//!   → end of the computation (first thermal pulse, envelope loss, carbon depletion)   100 points + end point, by path length
//!
//! Output: <out>.json (initial mass, number of points, how it ended and remnant core mass for each track) and <out>.bin (f32, per point
//! log age, log L, log Teff, mass, phase). For population II, tracks with a different red giant wind η (etaTracks) go into the same grid.

use std::path::Path;

pub const SEG_POINTS: [usize; 6] = [40, 160, 120, 20, 150, 100];
pub const EEP_NAMES: [&str; 7] = ["PreMS", "ZAMS", "TAMS", "HeIgnition", "ZACHeB", "TACHeB", "End"];

#[derive(Clone, Copy, Debug, Default)]
struct Row {
    age: f64,
    log_l: f64,
    log_teff: f64,
    xc: f64,
    yc: f64,
    phase: f64,
    mass: f64,
    mhe: f64,
    mco: f64,
}

impl Row {
    fn lerp(&self, b: &Row, u: f64) -> Row {
        let l = |x: f64, y: f64| x + (y - x) * u;
        Row {
            age: l(self.age, b.age),
            log_l: l(self.log_l, b.log_l),
            log_teff: l(self.log_teff, b.log_teff),
            xc: l(self.xc, b.xc),
            yc: l(self.yc, b.yc),
            // the phase is not interpolated (taken from the start of the interval)
            phase: if u < 1.0 { self.phase } else { b.phase },
            mass: l(self.mass, b.mass),
            mhe: l(self.mhe, b.mhe),
            mco: l(self.mco, b.mco),
        }
    }
}

struct Track {
    m: f64,
    rows: Vec<Row>,
    end: String,
    flash: bool,
}

fn read_track(tsv: &Path) -> Option<Track> {
    let text = std::fs::read_to_string(tsv).ok()?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next()?.split('\t').collect();
    let col = |n: &str| head.iter().position(|h| *h == n).unwrap_or_else(|| panic!("column {n} is missing"));
    let (ia, il, it, ix, iy, ip, im, ihe, ico) =
        (col("age_yr"), col("logL"), col("logTeff"), col("Xc"), col("Yc"), col("phase"), col("mass"), col("Mhe"), col("Mco"));
    let mut rows = Vec::new();
    for line in lines {
        let f: Vec<f64> = line.split('\t').map(|s| s.parse().unwrap_or(f64::NAN)).collect();
        if f.len() < head.len() {
            continue;
        }
        rows.push(Row { age: f[ia], log_l: f[il], log_teff: f[it], xc: f[ix], yc: f[iy], phase: f[ip], mass: f[im], mhe: f[ihe], mco: f[ico] });
    }
    let err = std::fs::read_to_string(tsv.with_extension("err")).unwrap_or_default();
    let end = err.lines().filter_map(|l| l.strip_prefix("end: ")).last().unwrap_or("").split_whitespace().next().unwrap_or("").to_string();
    let flash = err.contains("helium flash");
    let m: f64 = tsv.file_stem()?.to_str()?.parse().ok()?;
    Some(Track { m, rows, end, flash })
}

/// Row indices of the primary EEPs (None if absent; the track has nothing beyond that)
fn primary_eeps(t: &Track) -> Vec<usize> {
    let r = &t.rows;
    let first = |from: usize, p: &dyn Fn(&Row) -> bool| (from..r.len()).find(|&i| p(&r[i]));
    let mut out = vec![0];
    let Some(zams) = first(1, &|x| x.phase >= 1.0) else { return out };
    out.push(zams);
    let Some(tams) = first(zams + 1, &|x| x.phase >= 2.0) else { return out };
    out.push(tams);
    let Some(he) = first(tams + 1, &|x| x.phase >= 4.0) else { return out };
    // helium ignition: the flash (just before the rebuilt ZAHB), or where helium starts burning at the center
    let tip = if t.flash { he - 1 } else { he };
    if tip <= tams {
        return out;
    }
    out.push(tip);
    // start of core helium burning: the rebuilt ZAHB after a flash. Otherwise, the luminosity minimum before 0.1 of the central helium
    // is used (where the luminosity has dropped and settled after ignition; at 2–3 M☉ it keeps dropping until 0.05–0.2 of the central He is used.
    // Above 4 M☉ the luminosity keeps dropping until midway through burning, but that belongs to core helium burning itself and is not included.
    // For massive stars igniting in the Hertzsprung gap, the point of ignition)
    let zacheb = if t.flash {
        Some(he)
    } else {
        // around 2 M☉ a small central flash right after ignition lowers the central He by about 0.1 temporarily before it recovers,
        // so the range does not end until 0.1 % of the age has passed since ignition
        let (y0, a0) = (r[he].yc, r[he].age);
        first(he + 1, &|x| (x.yc < y0 - 0.1 && x.age > 1.001 * a0) || x.phase >= 5.0).map(|half| {
            (he..half).min_by(|&i, &j| r[i].log_l.total_cmp(&r[j].log_l)).unwrap_or(he).max(he + 1)
        })
    };
    let Some(zacheb) = zacheb else { return out };
    out.push(zacheb);
    let Some(taheb) = first(zacheb + 1, &|x| x.phase >= 5.0) else { return out };
    out.push(taheb);
    let finished = matches!(t.end.as_str(), "ThermalPulse" | "EnvelopeLost" | "CarbonDepleted" | "CarbonStalled" | "TableEdge");
    if finished && r.len() - 1 > taheb {
        out.push(r.len() - 1);
    }
    out
}

/// Points dividing the interval [a, b] into n equal parts by path length (HR diagram and age) (includes a, excludes b)
fn by_distance(r: &[Row], a: usize, b: usize, n: usize) -> Vec<Row> {
    let seg = &r[a..=b];
    let span = |f: &dyn Fn(&Row) -> f64, floor: f64| {
        let (lo, hi) = seg.iter().map(f).fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(v), h.max(v)));
        (hi - lo).max(floor)
    };
    let la = |x: &Row| x.age.max(1.0).log10();
    let (sl, st, sa) = (span(&|x| x.log_l, 0.05), span(&|x| x.log_teff, 0.01), span(&la, 0.05));
    let mut d = vec![0.0; seg.len()];
    for i in 1..seg.len() {
        let (p, q) = (&seg[i - 1], &seg[i]);
        let dd = ((q.log_l - p.log_l) / sl).powi(2) + ((q.log_teff - p.log_teff) / st).powi(2) + ((la(q) - la(p)) / sa).powi(2);
        d[i] = d[i - 1] + dd.sqrt();
    }
    let total = d[seg.len() - 1];
    let mut out = Vec::with_capacity(n);
    let mut j = 1;
    for k in 0..n {
        let target = total * k as f64 / n as f64;
        while j < seg.len() - 1 && d[j] < target {
            j += 1;
        }
        let u = if d[j] > d[j - 1] { ((target - d[j - 1]) / (d[j] - d[j - 1])).clamp(0.0, 1.0) } else { 0.0 };
        out.push(if k == 0 { seg[0] } else { seg[j - 1].lerp(&seg[j], u) });
    }
    out
}

/// Divide the interval [a, b] into n points by the central hydrogen (or helium) abundance v. v decreases from its value at a to floor
/// as (1−s)^1.5 (finely resolving the fast change near the end). For tracks that do not reach b (stopped midway),
/// only the points up to where the track reaches are returned.
fn by_abundance(r: &[Row], a: usize, b: usize, n: usize, v: &dyn Fn(&Row) -> f64, floor: f64) -> Vec<Row> {
    let v0 = v(&r[a]);
    let mut out = vec![r[a]];
    let mut j = a + 1;
    for k in 1..n {
        let s = k as f64 / n as f64;
        let target = floor + (v0 - floor) * (1.0 - s).powf(1.5);
        while j <= b && v(&r[j]) > target {
            j += 1;
        }
        if j > b {
            break;
        }
        let (p, q) = (&r[j - 1], &r[j]);
        let u = if v(p) > v(q) { ((v(p) - target) / (v(p) - v(q))).clamp(0.0, 1.0) } else { 1.0 };
        out.push(p.lerp(q, u));
    }
    out
}

/// Resample one track by EEP, append it to bin and return its metadata
fn pack_one(t: &Track, bin: &mut Vec<u8>, label: &str) -> serde_json::Value {
    let p = primary_eeps(t);
    let r = &t.rows;
    let mut pts: Vec<Row> = Vec::new();
    for s in 0..6 {
        if s + 1 >= p.len() {
            // low-mass star stopped during the main sequence: divide by central hydrogen as far as it reached
            if s == 1 && p.len() == 2 {
                pts.extend(by_abundance(r, p[1], r.len() - 1, SEG_POINTS[1], &|x| x.xc, 1e-4));
            }
            break;
        }
        let (a0, b0) = (p[s], p[s + 1]);
        let seg = match s {
            1 => by_abundance(r, a0, b0, SEG_POINTS[s], &|x| x.xc, r[b0].xc.max(1e-6)),
            4 => by_abundance(r, a0, b0, SEG_POINTS[s], &|x| x.yc, r[b0].yc.max(1e-6)),
            _ => by_distance(r, a0, b0, SEG_POINTS[s]),
        };
        // in an interval divided by a central abundance, if the abundance goes up and down and there are too few points, redivide by path length
        let seg = if seg.len() < SEG_POINTS[s] { by_distance(r, a0, b0, SEG_POINTS[s]) } else { seg };
        pts.extend(seg);
        if s + 2 == p.len() && p.len() == 7 {
            pts.push(r[b0]);
        }
    }
    // age increases monotonically (a premise of the interpolation)
    for i in 1..pts.len() {
        if pts[i].age < pts[i - 1].age {
            pts[i].age = pts[i - 1].age;
        }
    }
    let last = r[r.len() - 1];
    // core remaining as a white dwarf: for stars that ended with thermal pulses or envelope loss, the He core (the hydrogen-free part)
    let core = if last.mhe > 0.0 { last.mhe } else { last.mco };
    let end = match t.end.as_str() {
        "ThermalPulse" | "EnvelopeLost" => "wd",
        "CarbonDepleted" | "CarbonStalled" | "TableEdge" => "sn",
        _ => "alive",
    };
    eprintln!("{label:<6} {:<6} {:>5} {:>5} {:>4}  {:<15} {:.3}", t.m, r.len(), pts.len(), p.len(), t.end, core);
    for q in &pts {
        for v in [q.age.max(1.0).log10(), q.log_l, q.log_teff, q.mass, q.phase] {
            bin.extend_from_slice(&(v as f32).to_le_bytes());
        }
    }
    serde_json::json!({
        "m": t.m, "n": pts.len(), "end": end, "core": (core * 1e4).round() / 1e4, "flash": t.flash,
        // CO core mass (determines the fate of stars that reached carbon burning)
        "mco": (last.mco * 1e4).round() / 1e4,
        "lastAge": (last.age).round(),
    })
}

fn read_dir_tracks(dir: &Path) -> Vec<Track> {
    let mut tracks: Vec<Track> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "tsv"))
        .filter_map(|p| read_track(&p))
        .filter(|t| t.rows.len() > 10)
        .collect();
    tracks.sort_by(|x, y| x.m.total_cmp(&y.m));
    tracks
}

/// Pack the tracks directly under the input directory (default η) and those in subdirectories eta<η>/ (varied η; spread of the population II horizontal branch).
/// In the json, tracks holds the direct tracks and etaTracks the varied-η ones (ascending η, by mass within the same η). bin follows this order
pub fn pack_tracks(a: &[String]) {
    let inp = Path::new(a.first().expect("an input directory (*.tsv and *.err of stellar life) is required"));
    let out = Path::new(a.get(1).expect("an output name (e.g. tracks/z0140) is required"));
    let z: f64 = a.iter().position(|s| s == "--z").and_then(|i| a.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(0.014);
    let eta0 = stellar_core::winds::default_reimers_eta(z);

    let mut bin: Vec<u8> = Vec::new();
    eprintln!("η      M☉     rows  pts   EEPs  end             core[M☉]");
    let base = read_dir_tracks(inp);
    let meta: Vec<_> = base.iter().map(|t| pack_one(t, &mut bin, &format!("{eta0}"))).collect();
    let mut etas: Vec<(f64, std::path::PathBuf)> = std::fs::read_dir(inp)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .filter_map(|p| Some((p.file_name()?.to_str()?.strip_prefix("eta")?.parse().ok()?, p)))
        .collect();
    etas.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut eta_meta = Vec::new();
    for (eta, dir) in &etas {
        for t in read_dir_tracks(dir) {
            let mut m = pack_one(&t, &mut bin, &format!("{eta}"));
            m["eta"] = (*eta).into();
            eta_meta.push(m);
        }
    }
    let mut starts = vec![0usize];
    for n in SEG_POINTS {
        starts.push(starts.last().unwrap() + n);
    }
    let mut eta_grid: Vec<f64> = etas.iter().map(|e| e.0).chain(std::iter::once(eta0)).collect();
    eta_grid.sort_by(|x, y| x.total_cmp(y));
    let json = serde_json::json!({
        "z": z,
        "fields": ["logAge", "logL", "logTeff", "mass", "phase"],
        "eeps": EEP_NAMES.iter().zip(&starts).map(|(n, i)| serde_json::json!({"name": n, "index": i})).collect::<Vec<_>>(),
        "eta": eta0,
        "etaGrid": eta_grid,
        "tracks": meta,
        "etaTracks": eta_meta,
    });
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(out.with_extension("json"), serde_json::to_string_pretty(&json).unwrap()).unwrap();
    std::fs::write(out.with_extension("bin"), &bin).unwrap();
    eprintln!("{} tracks (of which {} with varied η), {:.2} MB", base.len() + eta_meta.len(), eta_meta.len(), bin.len() as f64 / 1e6);
}
