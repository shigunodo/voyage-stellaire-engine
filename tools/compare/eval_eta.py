#!/usr/bin/env python3
"""Evaluate accuracy with the whole-life runs in data/eta/ (made by tools/eta/eta_grid.sh).

Usage:
  python3 tools/compare/eval_eta.py mesa [directory of MESA runs]   # default ~/mesa-stack/runs
  python3 tools/compare/eval_eta.py mist                             # MIST isochrones in data/mist

mesa: compares with the 7 MESA reference runs the age, HR diagram position, central quantities and core masses at milestones
      (ZAMS = Lnuc/L > 0.99, Xc = 0.35, TAMS = Xc < 10⁻⁴, RGB tip, He ignition = central He 0.01 below its TAMS value,
      He depletion = Yc < 10⁻⁴, end), the main-sequence lifetime (ZAMS → TAMS) and the maximum HR difference on the main sequence (Xc = 0.7–0.01).
      Runs where MESA stopped at the helium flash (1M_late, 08M_late_pop2) are compared along the red giant branch at equal log L.
      Also prints the fraction of core He burning spent at log Teff < 3.7 (red) and > 3.9 (blue).
mist: from the MIST v1.2 (non-rotating) isochrones, invert the age and HR position at which each mass reaches the milestones
      (EEP 454 TAMS, 605 RGB tip, 631 ZACHeB, 707 TACHeB, 808 TP-AGB) and compare. Solar-like uses [Fe/H] = 0, population II
      [Fe/H] = −2.00 (Z = 1.43 × 10⁻⁴; the −2.50 isochrones lack the TAMS at old ages and are not used). MIST's TAMS is Xc < 10⁻¹²,
      so stellar-core is measured at the same value.
"""
import bisect
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
ETA = os.environ.get("ETA_DIR", os.path.join(ROOT, "data", "eta"))  # use ETA_DIR to compare another set of runs
MIST = os.path.join(ROOT, "data", "mist", "MIST_v1.2_vvcrit0.0_basic_isos")
MASSES = ["0.7", "0.75", "0.8", "0.85", "0.9", "1", "1.1", "1.2", "1.35", "1.5", "1.8", "2.2",
          "3", "4", "5", "7", "10", "15", "20", "30", "40"]
ZS = {"z0140": ("p0.00", "tracks"), "z0001": ("m2.00", "tracks_z0001")}


def read_tsv(path):
    lines = open(path).read().strip().split("\n")
    names = lines[0].split("\t")
    rows = []
    for l in lines[1:]:
        r = dict(zip(names, l.split("\t")))
        rows.append(dict(age=float(r["age_yr"]), M=float(r["mass"]), logL=float(r["logL"]),
                         logTeff=float(r["logTeff"]), logTc=float(r["logTc"]), logRhoc=float(r["logRhoc"]),
                         Xc=float(r["Xc"]), Yc=float(r["Yc"]), Mhe=float(r["Mhe"]), Mco=float(r["Mco"]),
                         fnuc=float(r.get("Lnuc_div_L", "nan"))))
    return rows


def read_mesa(path):
    lines = open(path).read().split("\n")
    names = lines[5].split()
    rows = []
    for l in lines[6:]:
        if not l.strip():
            continue
        r = dict(zip(names, map(float, l.split())))
        rows.append(dict(age=r["star_age"], M=r["star_mass"], logL=r["log_L"], logTeff=r["log_Teff"],
                         logTc=r["log_cntr_T"], logRhoc=r["log_cntr_Rho"], Xc=r["center_h1"], Yc=r["center_he4"],
                         Mhe=r["he_core_mass"], Mco=r["co_core_mass"], fnuc=10 ** r["log_Lnuc"] / 10 ** r["log_L"],
                         logLHe=r["log_LHe"]))
    clean = []  # model_number can step back on retries; keep the later rows so that the age is monotonic
    for r in rows:
        while clean and clean[-1]["age"] >= r["age"]:
            clean.pop()
        clean.append(r)
    return clean


def cross(rows, key, val, lo=0, rising=False):
    """Where key first crosses val in rows[lo:] (linear interpolation)."""
    for i in range(max(lo, 1), len(rows)):
        a, b = rows[i - 1], rows[i]
        hit = (a[key] <= val <= b[key]) if rising else (a[key] >= val >= b[key])
        if hit and a[key] != b[key]:
            t = (val - a[key]) / (b[key] - a[key])
            return {k: a[k] + t * (b[k] - a[k]) for k in a if isinstance(a[k], float)}
    return None


def milestones(rows, xc_tams=1e-4):
    m = {}
    iz = next((i for i, r in enumerate(rows) if r["fnuc"] > 0.99), 0)
    m["ZAMS"] = rows[iz]
    m["Xc=0.35"] = cross(rows, "Xc", 0.35, iz)
    it = next((i for i, r in enumerate(rows) if r["Xc"] < xc_tams), None)
    if it is None:
        return m, iz, None
    m["TAMS"] = rows[it]
    y0 = rows[it]["Yc"]
    ih = next((i for i in range(it, len(rows)) if rows[i]["Yc"] < y0 - 0.01), None)
    if ih is not None:
        tip = max(range(it, ih), key=lambda i: rows[i]["logL"])
        m["RGB tip"], m["He ignition"] = rows[tip], rows[ih]
        m["_ih"], m["_tip"] = ih, tip
        idp = next((i for i in range(ih, len(rows)) if rows[i]["Yc"] < 1e-4), None)
        if idp is not None:
            m["He depleted"] = rows[idp]
            m["_idp"] = idp
    m["end"] = rows[-1]
    return m, iz, it


def red_blue(rows, m):
    if "_idp" not in m:
        return None
    ih, idp = m["_ih"], m["_idp"]
    tot = rows[idp]["age"] - rows[ih]["age"]
    red = sum(rows[i]["age"] - rows[i - 1]["age"] for i in range(ih + 1, idp + 1) if rows[i]["logTeff"] < 3.7)
    blue = sum(rows[i]["age"] - rows[i - 1]["age"] for i in range(ih + 1, idp + 1) if rows[i]["logTeff"] > 3.9)
    return tot, red / tot, blue / tot


# (composition in eta, mass, MESA run)
MESA_RUNS = [("z0140", "1", "1M_MS"), ("z0140", "1", "1M_late"), ("z0140", "5", "5M_MS"), ("z0140", "5", "5M_late"),
             ("z0140", "20", "20M_late"), ("z0001", "1", "1M_MS_z0001"), ("z0001", "0.8", "08M_late_pop2_z0001")]


def cmd_mesa(runs):
    for z, mass, run in MESA_RUNS:
        hist = os.path.join(runs, run, "LOGS", "history.data")
        if not os.path.exists(hist):
            print(f"({run} not found)")
            continue
        o, me = read_tsv(os.path.join(ETA, z, mass + ".tsv")), read_mesa(hist)
        mo, izo, ito = milestones(o)
        mm, izm, itm = milestones(me)
        print(f"=== {z}/{mass} M☉ vs MESA {run} (each column is stellar-core − MESA; ages as ratios)")
        print(f"{'milestone':11s} {'age ours':>12s} {'MESA':>12s} {'age':>7s} {'logL':>7s} {'logTeff':>8s} {'logTc':>7s} "
              f"{'logρc':>7s} {'M':>7s} {'M_He':>7s} {'M_CO':>7s}")
        mesa_ended_ms = mm.get("end") is mm.get("TAMS")
        for k in ["ZAMS", "Xc=0.35", "TAMS", "RGB tip", "He ignition", "He depleted", "end"]:
            a, b = mo.get(k), mm.get(k)
            if not a or not b or (k == "end" and mesa_ended_ms):
                continue
            print(f"{k:11s} {a['age']:12.4e} {b['age']:12.4e} {100 * (a['age'] / b['age'] - 1):+6.2f}% "
                  f"{a['logL'] - b['logL']:+7.3f} {a['logTeff'] - b['logTeff']:+8.4f} {a['logTc'] - b['logTc']:+7.3f} "
                  f"{a['logRhoc'] - b['logRhoc']:+7.3f} {a['M'] - b['M']:+7.3f} {a['Mhe'] - b['Mhe']:+7.3f} "
                  f"{a['Mco'] - b['Mco']:+7.3f}")
        if ito is not None and itm is not None:
            lo, lm = o[ito]["age"] - o[izo]["age"], me[itm]["age"] - me[izm]["age"]
            print(f"MS lifetime: {lo / 1e9:.4f} / {lm / 1e9:.4f} Gyr ({100 * (lo / lm - 1):+.2f}%)")
        mx = 0.0
        for x in [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01]:
            a, b = cross(o, "Xc", x, izo), cross(me, "Xc", x, izm)
            if a and b:
                mx = max(mx, abs(a["logL"] - b["logL"]), abs(a["logTeff"] - b["logTeff"]))
        print(f"max HR difference on the main sequence (Xc = 0.7–0.01): {mx:.4f} dex")
        for name, rows, m in (("stellar-core", o, mo), ("MESA", me, mm)):
            rb = red_blue(rows, m)
            if rb:
                print(f"core He burning {name}: {rb[0] / 1e6:.3f} Myr (red {rb[1]:.2f}, blue {rb[2]:.2f})")
        last = me[-1]
        if last.get("logLHe", -99) > 5 and "_tip" in mo:  # MESA stopped at the flash
            rgb_o, rgb_m = o[ito:mo["_tip"] + 1], me[itm:]
            print(f"MESA stopped at the flash (log L_He = {last['logLHe']:.1f}). Comparing the red giant branch at equal log L:")
            for L in [1.0, 2.0, 3.0, 3.2]:
                a, b = cross(rgb_o, "logL", L, rising=True), cross(rgb_m, "logL", L, rising=True)
                if a and b:
                    print(f"  log L = {L}: age {100 * (a['age'] / b['age'] - 1):+.2f}%  logTeff {a['logTeff'] - b['logTeff']:+.4f}"
                          f"  M_He {a['Mhe'] - b['Mhe']:+.4f}  M {a['M'] - b['M']:+.4f}  logTc {a['logTc'] - b['logTc']:+.3f}"
                          f"  logρc {a['logRhoc'] - b['logRhoc']:+.3f}")
            t = mo["RGB tip"]
            print(f"  tip: stellar-core log L {t['logL']:.3f}, M_He {t['Mhe']:.4f}, {t['age']:.4e} yr / "
                  f"MESA stopping point {last['logL']:.3f}, {last['Mhe']:.4f}, {last['age']:.4e} yr")
        print()


def load_iso(path):
    by = {}
    for l in open(path):
        if l.startswith("#") or not l.strip():
            continue
        v = l.split()
        by.setdefault(int(v[0]), []).append((float(v[1]), float(v[2]), float(v[7]), float(v[10])))
    return by


def mist_at(by, eep, mass):
    """Age (log) at which the initial mass reaching milestone eep is exactly mass, and log L and log Teff there."""
    rows = sorted(by.get(eep, []))
    for a, b in zip(rows, rows[1:]):
        if a[0] != b[0] and a[1] != b[1] and min(a[1], b[1]) <= mass <= max(a[1], b[1]):
            t = (mass - a[1]) / (b[1] - a[1])
            return [a[k] + t * (b[k] - a[k]) for k in range(4)]
    return None


def cmd_mist():
    for z, (feh, _) in ZS.items():
        by = load_iso(os.path.join(MIST, f"MIST_v1.2_feh_{feh}_afe_p0.0_vvcrit0.0_basic.iso"))
        print(f"=== {z} vs MIST [Fe/H] = {feh} (ages as ratios, log L and log Teff as differences)")
        print(f"{'M':>5} | {'TAMS age':>9} {'logL':>6} {'logTe':>6} | {'RGB tip age':>12} {'logL':>6} | "
              f"{'TACHeB age':>11} {'logL':>6} {'logTe':>6} | {'He burning ours/MIST [Myr]':>24} | TP-AGB age")
        for ms in MASSES:
            mass = float(ms)
            rows = read_tsv(os.path.join(ETA, z, ms + ".tsv"))
            m, _, _ = milestones(rows)
            m12, _, _ = milestones(rows, xc_tams=1e-12 * 1.0001)
            if "TAMS" not in m12:  # when output rounding does not reach 10⁻¹², use the 10⁻⁴ point
                m12["TAMS"] = m.get("TAMS")
            ours = {454: m12.get("TAMS"), 605: m.get("RGB tip") if mass <= 2.2 else None,
                    707: m.get("He depleted"), 808: m.get("end")}

            def c(eep):
                a, b = ours.get(eep), mist_at(by, eep, mass)
                if not a or not b:
                    return None
                return 100 * (a["age"] / 10 ** b[0] - 1), a["logL"] - b[2], a["logTeff"] - b[3]

            def f(v, i, w, p="%+.2f%%"):
                return (p % v[i]).rjust(w) if v else "—".rjust(w)

            t, r, e, tp = c(454), c(605), c(707), c(808)
            dur = "—"
            cb, ce = mist_at(by, 631, mass), mist_at(by, 707, mass)
            if cb and ce and "He ignition" in m and "He depleted" in m:
                a = (m["He depleted"]["age"] - m["He ignition"]["age"]) / 1e6
                b = (10 ** ce[0] - 10 ** cb[0]) / 1e6
                dur = f"{a:.3g} / {b:.3g} ({a / b:.2f})"
            print(f"{ms:>5} | {f(t, 0, 9)} {f(t, 1, 6, '%+.3f')} {f(t, 2, 6, '%+.3f')} | {f(r, 0, 12)} {f(r, 1, 6, '%+.3f')} | "
                  f"{f(e, 0, 11)} {f(e, 1, 6, '%+.3f')} {f(e, 2, 6, '%+.3f')} | {dur:>24} | {f(tp, 0, 8)}")
        print()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("mesa", "mist"):
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "mesa":
        cmd_mesa(sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/mesa-stack/runs"))
    else:
        cmd_mist()
