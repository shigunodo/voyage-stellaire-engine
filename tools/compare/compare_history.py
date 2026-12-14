#!/usr/bin/env python3
"""Compare a stellar-core history (TSV of stellar evolve) with a MESA history.data.

Usage: python3 tools/compare/compare_history.py <ours.tsv> <mesa history.data>

Points compared:
  ZAMS     ... first model with Lnuc/L above 0.99 (same definition for both)
  Xc=0.35  ... when central hydrogen has dropped to 0.35 (middle of the main sequence; linear interpolation)
  TAMS     ... end of the computation (central X < 1e-4)
Criteria: main-sequence lifetime within 10%, log L and log Teff within 0.05 dex
"""
import math
import sys


def read_ours(path):
    lines = open(path).read().strip().split("\n")
    names = lines[0].split("\t")
    rows = [dict(zip(names, map(float, l.split("\t")))) for l in lines[1:]]
    return [
        dict(age=r["age_yr"], logL=r["logL"], logTeff=r["logTeff"], logR=r["logR"],
             logTc=r["logTc"], logRhoc=r["logRhoc"], Xc=r["Xc"], fnuc=r["Lnuc_div_L"])
        for r in rows
    ]


def read_mesa(path):
    lines = open(path).read().split("\n")
    names = lines[5].split()
    rows = [dict(zip(names, map(float, l.split()))) for l in lines[6:] if l.strip()]
    return [
        dict(age=r["star_age"], logL=r["log_L"], logTeff=r["log_Teff"], logR=r["log_R"],
             logTc=r["log_cntr_T"], logRhoc=r["log_cntr_Rho"], Xc=r["center_h1"],
             fnuc=10 ** r["log_Lnuc"] / 10 ** r["log_L"])
        for r in rows
    ]


def at_xc(rows, x):
    for a, b in zip(rows, rows[1:]):
        if a["Xc"] >= x > b["Xc"]:
            w = (a["Xc"] - x) / (a["Xc"] - b["Xc"])
            return {k: a[k] + w * (b[k] - a[k]) for k in a}
    return rows[-1]


def main():
    ours, mesa = read_ours(sys.argv[1]), read_mesa(sys.argv[2])
    z = lambda rows: next(r for r in rows if r["fnuc"] > 0.99)
    pts = {
        "ZAMS": (z(ours), z(mesa)),
        "Xc=0.35": (at_xc(ours, 0.35), at_xc(mesa, 0.35)),
        "TAMS": (ours[-1], mesa[-1]),
    }
    keys = ["logL", "logTeff", "logR", "logTc", "logRhoc", "Xc"]
    print(f"{'point':8s} " + " ".join(f"{k:>16s}" for k in keys))
    worst_hr = 0.0
    for name, (o, m) in pts.items():
        cells = [f"{o[k]:7.4f}/{m[k]:7.4f}" for k in keys]
        print(f"{name:8s} " + " ".join(f"{c:>16s}" for c in cells))
        worst_hr = max(worst_hr, abs(o["logL"] - m["logL"]), abs(o["logTeff"] - m["logTeff"]))
    life_o = ours[-1]["age"] - z(ours)["age"]
    life_m = mesa[-1]["age"] - z(mesa)["age"]
    dl = life_o / life_m - 1
    print(f"\n (each cell is stellar-core / MESA)")
    print(f"MS lifetime: stellar-core {life_o/1e9:.4f} Gyr, MESA {life_m/1e9:.4f} Gyr, diff {100*dl:+.1f}%")
    print(f"max HR diagram difference: {worst_hr:.4f} dex")
    ok = abs(dl) <= 0.10 and worst_hr <= 0.05
    print("result:", "PASS" if ok else "FAIL", " (lifetime within ±10%, HR diagram within 0.05 dex)")
    sys.exit(0 if ok else 1)


main()
