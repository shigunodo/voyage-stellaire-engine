#!/usr/bin/env python3
"""Compare a full stellar-core evolution (TSV of stellar life) with a MESA history.data at evolutionary milestones.

Usage: python3 tools/compare/compare_life.py <ours.tsv> <mesa history.data>

Milestones (found with the same definitions for both):
  TAMS        ... first model with central X(¹H) < 10⁻⁴
  RGB tip     ... maximum luminosity before core He burning starts (low-mass stars; just before the helium flash)
  He ignition ... first model where central He has dropped by 0.01 from its TAMS value
  He depleted ... first model with central X(⁴He) < 10⁻⁴
  end         ... end of the computation (thermal pulse, carbon depletion)
Lists the age, mass, log L, log Teff, He core and CO core masses at each milestone, and the duration of core He burning.
"""
import sys


def read_ours(path):
    lines = open(path).read().strip().split("\n")
    names = lines[0].split("\t")
    out = []
    for l in lines[1:]:
        r = dict(zip(names, l.split("\t")))
        out.append(dict(age=float(r["age_yr"]), M=float(r["mass"]), logL=float(r["logL"]), logTeff=float(r["logTeff"]),
                        Xc=float(r["Xc"]), Yc=float(r["Yc"]), Mhe=float(r["Mhe"]), Mco=float(r["Mco"]),
                        logTc=float(r["logTc"])))
    return out


def read_mesa(path):
    lines = open(path).read().split("\n")
    names = lines[5].split()
    out = []
    for l in lines[6:]:
        if not l.strip():
            continue
        r = dict(zip(names, map(float, l.split())))
        out.append(dict(age=r["star_age"], M=r["star_mass"], logL=r["log_L"], logTeff=r["log_Teff"], Xc=r["center_h1"],
                        Yc=r["center_he4"], Mhe=r["he_core_mass"], Mco=r["co_core_mass"], logTc=r["log_cntr_T"]))
    # MESA can step model_number back on retries; keep the later rows so that the age is monotonic
    clean = []
    for r in out:
        while clean and clean[-1]["age"] >= r["age"]:
            clean.pop()
        clean.append(r)
    return clean


def milestones(rows):
    m = {}
    i_tams = next((i for i, r in enumerate(rows) if r["Xc"] < 1e-4), None)
    if i_tams is None:
        return m
    m["TAMS"] = rows[i_tams]
    y0 = rows[i_tams]["Yc"]
    i_he = next((i for i in range(i_tams, len(rows)) if rows[i]["Yc"] < y0 - 0.01), None)
    if i_he is not None:
        tip = max(range(i_tams, i_he), key=lambda i: rows[i]["logL"])
        m["RGB tip"] = rows[tip]
        m["He ignition"] = rows[i_he]
        i_dep = next((i for i in range(i_he, len(rows)) if rows[i]["Yc"] < 1e-4), None)
        if i_dep is not None:
            m["He depleted"] = rows[i_dep]
    m["end"] = rows[-1]
    return m


def main():
    ours, mesa = read_ours(sys.argv[1]), read_mesa(sys.argv[2])
    a, b = milestones(ours), milestones(mesa)
    print(f"{'milestone':<12} {'':>11} {'age [yr]':>12} {'M':>7} {'logL':>7} {'logTeff':>8} {'M_He':>7} {'M_CO':>7}")
    for k in ["TAMS", "RGB tip", "He ignition", "He depleted", "end"]:
        for tag, m in (("stellar-core", a), ("MESA", b)):
            if k in m:
                r = m[k]
                print(f"{k:<12} {tag:>11} {r['age']:12.5e} {r['M']:7.4f} {r['logL']:7.3f} {r['logTeff']:8.4f} {r['Mhe']:7.4f} {r['Mco']:7.4f}")
        if k in a and k in b:
            ra, rb = a[k], b[k]
            print(f"{'':<12} {'diff':>11} {100 * (ra['age'] / rb['age'] - 1):+11.2f}% {ra['M'] - rb['M']:+7.4f} "
                  f"{ra['logL'] - rb['logL']:+7.3f} {ra['logTeff'] - rb['logTeff']:+8.4f} {ra['Mhe'] - rb['Mhe']:+7.4f} {ra['Mco'] - rb['Mco']:+7.4f}")
    for tag, m in (("stellar-core", a), ("MESA", b)):
        if "He ignition" in m and "He depleted" in m:
            print(f"duration of core He burning, {tag}: {(m['He depleted']['age'] - m['He ignition']['age']) / 1e6:.2f} Myr")


if __name__ == "__main__":
    main()
