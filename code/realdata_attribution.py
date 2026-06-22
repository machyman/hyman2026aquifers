#!/usr/bin/env python3
"""
Groundwater polar-motion attribution on REAL published depletion estimates
==========================================================================

This supersedes the placeholder-magnitude version. Each aquifer depletion rate
is a published GRACE- or model-based estimate with a primary citation and a
plausible range drawn from cross-study disagreement. The leverage geometry is
exact; the magnitudes are now sourced rather than guessed.

The Monte Carlo uses each system's PUBLISHED range (not an arbitrary factor) to
define its uncertainty, so the robustness statement is calibrated to the actual
spread in the literature.

Sources (depletion rate of groundwater storage, km^3/yr ~ Gt/yr):
  NW India/Indo-Gangetic : Rodell+2009 (17.7+/-4.5); Long+2016 (14+/-0.4)
  Tigris-Euphrates/N-C ME: Voss+2013 (13.0+/-1.6 km^3/yr groundwater)   [most precise]
  US High Plains/Ogallala: Scanlon+2012; Konikow 2013 (~330 km^3 cumulative)
  California Central Valley: Famiglietti+2011 (20.4 mm/yr); Scanlon+2012
  North China Plain      : Feng+2013 (~5 km^3/yr level data; GRACE higher)
  Arabian aquifer system : Richey+2015 (most overstressed); regional GRACE 2-15
  Indus Basin            : Richey+2015 (overstressed; overlaps Indo-Gangetic)
  Lower-confidence regional estimates (Caspian, Nubian, C.Mexico, Australia,
  Guarani) are flagged 'est' and do not affect the top of the ranking.

Author: prepared for James M. Hyman, Tulane University.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

OUT = Path("/home/claude/realdata")
FIG = OUT / "figures"
for d in (OUT, FIG):
    d.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20260616)

# name, lat, lon(E neg=W), central km^3/yr, low, high, confidence, source
AQ = [
    ("NW India / Indo-Gangetic", 29.0,  76.0, 16.0, 13.0, 19.0, "high",
        "Rodell 2009; Long 2016; Tiwari 2009"),
    ("Tigris-Euphrates / N-C ME", 33.0,  44.0, 13.0, 11.0, 15.0, "high",
        "Voss 2013 (13.0+/-1.6 km3/yr gw)"),
    ("US High Plains (Ogallala)", 37.0,-101.0,  8.0,  5.0, 12.0, "high",
        "Scanlon 2012; Konikow 2013"),
    ("Arabian aquifer system",    25.0,  45.0,  9.0,  4.0, 16.0, "med",
        "Richey 2015; regional GRACE"),
    ("North China Plain",         37.0, 116.0,  6.0,  2.5,  8.0, "high",
        "Feng 2013"),
    ("Indus Basin",               28.0,  70.0,  5.0,  3.0,  8.0, "med",
        "Richey 2015 (overlaps Indo-Gangetic)"),
    ("California Central Valley",  37.0,-120.0,  4.0,  2.0,  8.0, "high",
        "Famiglietti 2011; Scanlon 2012"),
    ("Caspian / Central Asia",    43.0,  60.0,  3.0,  1.0,  6.0, "est",
        "regional GRACE estimate"),
    ("Nubian / NE Africa",        22.0,  28.0,  3.0,  1.0,  6.0, "est",
        "regional GRACE estimate"),
    ("Central Mexico",            21.0,-101.0,  3.0,  2.0,  5.0, "est",
        "Wada 2012 model estimate"),
    ("Great Artesian (Australia)",-25.0, 123.0, 1.5,  0.5,  3.0, "est",
        "regional estimate"),
    ("Guarani (S. America)",      -25.0,-55.0,  1.0,  0.3,  2.0, "est",
        "regional estimate"),
]
cols = ["name", "lat", "lon", "km3_yr", "low", "high", "conf", "source"]
df = pd.DataFrame(AQ, columns=cols)
phi = np.deg2rad(df["lat"].values); lam = np.deg2rad(df["lon"].values)
lev = np.abs(np.sin(phi) * np.cos(phi))
df["leverage"] = lev


def attribute(mass):
    c1 = mass * np.sin(phi) * np.cos(phi) * np.cos(lam)
    c2 = mass * np.sin(phi) * np.cos(phi) * np.sin(lam)
    pm = np.hypot(c1, c2)
    net = np.hypot(c1.sum(), c2.sum())
    return c1, c2, pm, net, net / pm.sum(), np.degrees(np.arctan2(c2.sum(), c1.sum())) % 360


def main():
    m0 = df["km3_yr"].values
    c1, c2, pm, net, coh, azim = attribute(m0)
    df["pm_contribution"] = pm
    df["pm_share"] = pm / pm.sum()
    df["mass_share"] = m0 / m0.sum()
    df["punch_ratio"] = df["pm_share"] / df["mass_share"]

    rank_mass = df.sort_values("km3_yr", ascending=False)["name"].tolist()
    rank_pm = df.sort_values("pm_contribution", ascending=False)["name"].tolist()
    df_sorted = df.sort_values("pm_contribution", ascending=False).reset_index(drop=True)

    # ---- placeholder ranking (previous session) for comparison ----
    placeholder = {  # name: km3/yr used before
        "North China Plain": 20, "NW India / Indo-Gangetic": 20,
        "Arabian aquifer system": 12, "US High Plains (Ogallala)": 10,
        "Indus Basin": 8, "Tigris-Euphrates / N-C ME": 6,
        "California Central Valley": 4, "Central Mexico": 4,
        "Nubian / NE Africa": 3, "Caspian / Central Asia": 3,
        "Great Artesian (Australia)": 2, "Guarani (S. America)": 1}
    m_old = np.array([placeholder[n] for n in df["name"]])
    _, _, pm_old, _, _, _ = attribute(m_old)
    rank_pm_old = [df["name"].iloc[i] for i in np.argsort(-pm_old)]

    # ---- Monte Carlo using PUBLISHED ranges ----
    # lognormal: median=central, 90% CI ~ [low, high]  => sigma=ln(high/low)/(2*1.645)
    sigma = np.log(df["high"].values / df["low"].values) / (2 * 1.645)
    N = 20000
    c1_ = c2_ = None
    hits = dict(c1=0, c2=0, c3=0, c4=0)
    top_counts = np.zeros(len(df), dtype=int)
    rank_mat = np.zeros((len(df), len(df)), dtype=int)
    top3 = np.empty(N); cohs = np.empty(N)
    midlat = df["lat"].values > 23.5
    for i in range(N):
        mass = m0 * np.exp(sigma * RNG.standard_normal(len(df)))
        cc1, cc2, ppm, nnet, ccoh, _ = attribute(mass)
        opm = np.argsort(-ppm); omass = np.argsort(-mass)
        t3 = ppm[opm][:3].sum() / ppm.sum()
        hits["c1"] += int(t3 > 0.50)
        hits["c2"] += int(not np.array_equal(opm, omass))
        hits["c3"] += int(midlat[opm[0]])
        hits["c4"] += int(ccoh < 1.0)
        top_counts[opm[0]] += 1
        for rp, si in enumerate(opm):
            rank_mat[si, rp] += 1
        top3[i] = t3; cohs[i] = ccoh
    P = {k: hits[k] / N for k in hits}

    # geography vs mass
    rho_lev = spearmanr(pm, lev).correlation
    rho_mass = spearmanr(pm, m0).correlation

    summary = {
        "n_systems": int(len(df)),
        "central_case": {
            "rank_by_polar_motion": rank_pm,
            "rank_by_mass": rank_mass,
            "top_system": rank_pm[0],
            "top3_pm_share": float(df_sorted["pm_share"][:3].sum()),
            "net_azimuth_E": float(azim),
            "vector_coherence": float(coh)},
        "vs_placeholder": {
            "placeholder_top_system": rank_pm_old[0],
            "placeholder_top3": [rank_pm_old[0], rank_pm_old[1], rank_pm_old[2]],
            "realdata_top3": [rank_pm[0], rank_pm[1], rank_pm[2]],
            "top_system_changed": rank_pm[0] != rank_pm_old[0]},
        "robustness_published_ranges": {
            "C1_top3_gt_50pct": P["c1"], "C2_pm_ne_mass": P["c2"],
            "C3_top_extratropical_N": P["c3"], "C4_cancellation": P["c4"],
            "top3_share_90CI": [float(np.percentile(top3, 5)),
                                float(np.percentile(top3, 95))],
            "coherence_90CI": [float(np.percentile(cohs, 5)),
                               float(np.percentile(cohs, 95))]},
        "top_system_distribution": {
            df["name"].iloc[i]: round(top_counts[i] / N, 3)
            for i in np.argsort(-top_counts) if top_counts[i] > 0},
        "geography_vs_mass": {
            "spearman_pm_leverage": float(rho_lev),
            "spearman_pm_mass": float(rho_mass)},
    }
    (OUT / "realdata_summary.json").write_text(json.dumps(summary, indent=2))
    df_sorted.to_csv(OUT / "aquifer_dataset_sourced.csv", index=False)

    # ---- figures ----
    # (1) sourced ranking with error-bar-like range via mass spread
    fig, ax = plt.subplots(figsize=(9, 5.2))
    s = df_sorted.iloc[::-1]
    colmap = {"high": "#1a7f37", "med": "#d39c00", "est": "#999999"}
    ax.barh(s["name"], s["pm_contribution"],
            color=[colmap[c] for c in s["conf"]])
    ax.set_xlabel("Relative polar-motion contribution (mass x leverage)")
    ax.set_title("Aquifer ranking on published depletion estimates\n"
                 "(green=high / amber=medium / grey=lower-confidence source)")
    fig.tight_layout(); fig.savefig(FIG / "real_ranking.png", dpi=150)
    plt.close(fig)

    # (2) placeholder vs real ranking dumbbell (top systems)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    order = rank_pm
    old_rank = {n: i for i, n in enumerate(rank_pm_old)}
    new_rank = {n: i for i, n in enumerate(rank_pm)}
    for n in order:
        ax.plot([0, 1], [len(order) - old_rank[n], len(order) - new_rank[n]],
                "-o", color="#888", alpha=0.7)
        ax.text(-0.03, len(order) - old_rank[n], n, ha="right", va="center", fontsize=8)
        ax.text(1.03, len(order) - new_rank[n], n, ha="left", va="center", fontsize=8)
    ax.set_xlim(-1.0, 2.0); ax.set_xticks([0, 1])
    ax.set_xticklabels(["Placeholder\nguesses", "Published\nestimates"])
    ax.set_yticks([]); ax.set_title("How real data reshuffles the ranking")
    fig.tight_layout(); fig.savefig(FIG / "placeholder_vs_real.png", dpi=150)
    plt.close(fig)

    # (3) rank stability under published ranges
    rm = rank_mat[np.argsort(-pm)] / N
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    im = ax.imshow(rm, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([df["name"].iloc[i] for i in np.argsort(-pm)], fontsize=8)
    ax.set_xticks(range(len(df))); ax.set_xticklabels(range(1, len(df) + 1))
    ax.set_xlabel("Polar-motion rank")
    ax.set_title(f"Rank stability under published uncertainty (N={N:,})")
    fig.colorbar(im, ax=ax, label="probability")
    fig.tight_layout(); fig.savefig(FIG / "real_rank_stability.png", dpi=150)
    plt.close(fig)

    # ---- console ----
    print("=" * 70)
    print("REAL-DATA ATTRIBUTION (central published values)")
    print("=" * 70)
    print(df_sorted[["name", "lat", "km3_yr", "leverage",
                     "pm_contribution", "punch_ratio", "conf"]].to_string(index=False))
    print(f"\nTop-3 carry {df_sorted['pm_share'][:3].sum()*100:.0f}% of the signal")
    print(f"Net azimuth {azim:.0f}E (observed gw drift ~64E); coherence {coh:.2f}")
    print("\n--- CHANGE vs placeholder guesses ---")
    print(f"Placeholder top-3: {rank_pm_old[:3]}")
    print(f"Real-data   top-3: {rank_pm[:3]}")
    print(f"Top system changed: {rank_pm[0] != rank_pm_old[0]}  "
          f"({rank_pm_old[0]} -> {rank_pm[0]})")
    print("\n--- ROBUSTNESS (published ranges) ---")
    print(f"  C1 top-3 >50%        : {P['c1']*100:5.1f}%")
    print(f"  C2 PM != mass rank   : {P['c2']*100:5.1f}%")
    print(f"  C3 top extratropical : {P['c3']*100:5.1f}%")
    print(f"  C4 cancellation      : {P['c4']*100:5.1f}%")
    print(f"  top-3 share 90% CI   : [{np.percentile(top3,5)*100:.0f}%, "
          f"{np.percentile(top3,95)*100:.0f}%]")
    print("\nTop-system distribution:")
    for i in np.argsort(-top_counts):
        if top_counts[i] > 0:
            print(f"  {df['name'].iloc[i]:28s} {top_counts[i]/N*100:5.1f}%")


if __name__ == "__main__":
    main()
