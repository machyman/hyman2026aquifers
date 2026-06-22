#!/usr/bin/env python3
"""
Regenerate the hero leverage map for hyman2026aquifers from the cached, verified
conservation-leverage data (conservation_leverage/_figure_data.npz). Numbers are
identical to the committed analysis (seed 20260616); this script only redraws the
figure with decluttered, fully spelled-out aquifer labels (leader lines for the
crowded western-US and Middle-East clusters).

Coastlines come from the bundled `global-land-mask` (offline; pip install
global-land-mask). The latitude leverage field L(phi)=|sin 2phi| is analytic.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from global_land_mask import globe

FD = "/mnt/user-data/outputs/conservation_leverage/_figure_data.npz"
OUT = "/home/claude/fig_leverage_map.pdf"

plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42, "svg.fonttype": "none"})

# ---- cached verified data --------------------------------------------------
fd = np.load(FD, allow_pickle=True)
names, mass, delta = fd["names"], fd["mass"], fd["delta"]
dmap = {str(n): (float(m), float(d)) for n, m, d in zip(names, mass, delta)}
sys_name = [str(s) for s in fd["sys_name"]]
sys_lat = fd["sys_lat"].astype(float)
sys_lon = fd["sys_lon"].astype(float)            # 0..360
to180 = lambda lo: ((lo + 180.0) % 360.0) - 180.0

# ---- background: latitude leverage field |sin 2phi| ------------------------
philat = np.linspace(-90, 90, 721)
Lcol = np.abs(np.sin(2 * np.deg2rad(philat)))
Lfield = np.tile(Lcol[:, None], (1, 2))

fig, ax = plt.subplots(figsize=(11.0, 5.7))
ax.imshow(Lfield, extent=[-180, 180, -90, 90], origin="lower", cmap="YlGn",
          aspect="auto", alpha=0.90, vmin=0, vmax=1, zorder=0)

# ---- coastlines from bundled land mask -------------------------------------
glon = np.arange(-179.5, 180, 1.0)
glat = np.arange(-89.5, 90, 1.0)
LON, LAT = np.meshgrid(glon, glat)
land = globe.is_land(LAT, LON).astype(float)
ax.contour(glon, glat, land, levels=[0.5], colors="0.45", linewidths=0.6, zorder=1)

# ---- +-45 leverage-maximum guides ------------------------------------------
for y in (45, -45):
    ax.axhline(y, color="0.30", ls=(0, (5, 4)), lw=0.8, zorder=2)
ax.text(-28, 46.5, r"$\pm45^\circ$: leverage maximum", fontsize=8.5,
        color="0.15", va="bottom", ha="center", zorder=4,
        path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])

# ---- markers: area ~ depleted mass, colour = conservation leverage ---------
vabs = max(abs(float(delta.min())), abs(float(delta.max())))
norm = Normalize(-vabs, vabs)
xs = [to180(lo) for lo in sys_lon]
ys = list(sys_lat)
ds = [dmap[n][1] for n in sys_name]
ms = [dmap[n][0] for n in sys_name]
sizes = [35 + 1.05 * m for m in ms]              # visible floor; ~area-proportional
sc = ax.scatter(xs, ys, s=sizes, c=ds, cmap="RdBu", norm=norm,
                edgecolors="black", linewidths=0.7, zorder=5)

cb = fig.colorbar(sc, ax=ax, pad=0.015, shrink=0.86)
cb.set_label("drift averted if curbed (mas)", fontsize=9.5)
cb.ax.tick_params(labelsize=8.5)

# ---- decluttered labels (offset points + leader lines) ---------------------
# (dx_pt, dy_pt, ha, va) hand-tuned to separate the western-US and Mid-East clusters
LAB = {
    "California Central Valley": (  0,  22, "center", "bottom"),
    "US High Plains":           ( 16,   7, "left",   "center"),
    "Central Mexico":           ( 12, -16, "left",   "top"),
    "Indo-Gangetic / NW India": ( 22,   3, "left",   "center"),
    "Indus Basin":              ( -8, -17, "right",  "top"),
    "Iran / Persian plateau":   ( 12,  15, "left",   "bottom"),
    "Arabian aquifer":          (  2, -19, "center", "top"),
    "Tigris-Euphrates":         (-10,  16, "right",  "bottom"),
    "Caspian / Central Asia":   ( 12,   9, "left",   "bottom"),
    "Nubian / NE Africa":       ( -6, -16, "right",  "top"),
    "North China Plain":        ( 13,   5, "left",   "center"),
    "Great Artesian":           (-13,   0, "right",  "center"),
}
DISP = {  # spelled-out, journal-clean display names
    "California Central Valley": "California Central Valley",
    "US High Plains": "US High Plains",
    "Central Mexico": "Central Mexico",
    "Indo-Gangetic / NW India": "Indo-Gangetic / NW India",
    "Indus Basin": "Indus Basin",
    "Iran / Persian plateau": "Iran",
    "Arabian aquifer": "Arabian",
    "Tigris-Euphrates": "Tigris\u2013Euphrates",
    "Caspian / Central Asia": "Caspian / C. Asia",
    "Nubian / NE Africa": "Nubian / NE Africa",
    "North China Plain": "North China Plain",
    "Great Artesian": "Great Artesian",
}
halo = [pe.withStroke(linewidth=2.4, foreground="white")]
for n, x, y in zip(sys_name, xs, ys):
    dx, dy, ha, va = LAB[n]
    ax.annotate(DISP[n], xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=8.6, color="black", zorder=6,
                path_effects=halo,
                arrowprops=dict(arrowstyle="-", color="0.40", lw=0.6,
                                shrinkA=0, shrinkB=3))

# ---- axes ------------------------------------------------------------------
ax.set_xlim(-180, 180)
ax.set_ylim(-90, 90)
ax.set_xticks(range(-180, 181, 60))
ax.set_yticks(range(-90, 91, 30))
ax.set_xlabel("Longitude (\u00b0E)")
ax.set_ylabel("Latitude (\u00b0)")
ax.tick_params(labelsize=9)

fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
print("net = %.2f mas toward %.0fE | systems: %d | vabs=%.2f"
      % (float(fd["net_mag"]), float(fd["net_dir"]), len(sys_name), vabs))
