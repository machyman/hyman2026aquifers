#!/usr/bin/env python3
"""
Conservation-leverage analysis for groundwater-driven polar motion.

For each major aquifer system, quantify how much of the net polar-motion drift
would be averted if that system's depletion were curbed. Two metrics:
  - finite removal  delta_k = |chi_net| - |chi_net - chi_k|   (full counterfactual:
    "how much smaller would the net drift be had system k not depleted")
  - marginal projection  proj_k = chi_k . net_hat              (linear rate near current state)
Both can be negative: a system whose contribution opposes the net (western hemisphere)
INCREASES the net magnitude if curbed.

DATA-SWAPPABLE: set FIELD_PATH and OSF_PATH to the updated field for Phase B.
The excitation scale factors (a1,a2) are fit to the published OSF chi1/chi2 series
over the field's analysis window; refit when the field changes.
"""
import numpy as np, scipy.io as sio, io, zipfile, csv, os

# ---- inputs (Phase-B swap point) -------------------------------------------
FIELD_PATH = "/home/claude/pcr_archive/PCR_GLOBWB_Groundwater_1993_2010_Analysis_Archive/01_RAW_DATA_FROM_SEO/Groundwater_Wada_1960-2010.mat"
OSF_ZIP    = "/home/claude/pcr_archive/PCR_GLOBWB_Groundwater_1993_2010_Analysis_Archive/01_RAW_DATA_FROM_SEO/osfstorage-archive.zip"
OSF_MEMBER = "gw_x1x2.dat"
YEAR_START, YEAR_END = 1993, 2010
RADII_KM = [500.0, 600.0, 800.0]          # partition radii for sensitivity
RADIUS_PRIMARY = 600.0
OUTDIR = "/mnt/user-data/outputs/conservation_leverage"
EARTH_RADIUS_M = 6_371_000.0

# aquifer system centroids (name, lat_deg, lon_deg_0_360)
SYSTEMS = [
    ("Indo-Gangetic / NW India", 28.5,  78.0),
    ("Indus Basin",              28.0,  69.0),
    ("California Central Valley", 37.0, 240.0),
    ("Iran / Persian plateau",   32.0,  53.0),
    ("Arabian aquifer",          24.0,  45.0),
    ("North China Plain",        37.0, 116.0),
    ("US High Plains",           37.0, 258.0),
    ("Tigris-Euphrates",         33.0,  44.0),
    ("Central Mexico",           21.0, 260.0),
    ("Caspian / Central Asia",   42.0,  60.0),
    ("Nubian / NE Africa",       22.0,  28.0),
    ("Great Artesian",          -30.0, 145.0),
]

# ---- load field ------------------------------------------------------------
mat = sio.loadmat(FIELD_PATH)
storage = mat["groundwater"]                       # (nlat, nlon, ntime), kg/m^2, anomaly (neg=depletion)
grid_lat = mat["lat_origin"].ravel().astype(float)
grid_lon = mat["lon_origin"].ravel().astype(float)
times = mat["time"]; years = times[:, 0].astype(int); months = times[:, 1].astype(int)
idx_start = int(np.where((years == YEAR_START) & (months == 1))[0][0])
idx_end   = int(np.where((years == YEAR_END)   & (months == 12))[0][0])

# cell areas and degree-2/order-1 leverage kernels
dlat = np.deg2rad(0.5); dlon = np.deg2rad(0.5)
phi = np.deg2rad(grid_lat)[:, None]; lam = np.deg2rad(grid_lon)[None, :]
cell_area = (EARTH_RADIUS_M**2) * dlon * np.abs(np.sin(phi + dlat/2) - np.sin(phi - dlat/2)) * np.ones((1, len(grid_lon)))
kern_lat = np.sin(phi) * np.cos(phi)               # |sin 2phi|/2 structure -> latitude leverage
kern_x = cell_area * kern_lat * np.cos(lam)
kern_y = cell_area * kern_lat * np.sin(lam)

def project_series(weight):                        # mass-weighted reduction over time, in Gt-units
    return np.tensordot(storage, weight, axes=([0, 1], [0, 1]))

window = np.arange(idx_start, idx_end + 1)
raw_x = -((project_series(kern_x)/1e12 - project_series(kern_x)[idx_start]/1e12))[window]
raw_y = -((project_series(kern_y)/1e12 - project_series(kern_y)[idx_start]/1e12))[window]

# fit excitation scale to published OSF chi1/chi2 (refit for updated field)
with zipfile.ZipFile(OSF_ZIP) as z:
    osf = np.loadtxt(io.BytesIO(z.read(OSF_MEMBER)))
osf_chi = osf[:, 1:3]; ncommon = min(len(window), len(osf_chi))
scale_x = float(np.dot(raw_x[:ncommon], osf_chi[:ncommon, 0]) / np.dot(raw_x[:ncommon], raw_x[:ncommon]))
scale_y = float(np.dot(raw_y[:ncommon], osf_chi[:ncommon, 1]) / np.dot(raw_y[:ncommon], raw_y[:ncommon]))

# endpoint depletion field and per-cell excitation contributions (mas)
depletion = -(storage[:, :, idx_end] - storage[:, :, idx_start])       # +=depletion, kg/m^2
mass_cell_Gt = depletion * cell_area / 1e12
chi_x_cell = depletion * kern_x / 1e12 * scale_x
chi_y_cell = depletion * kern_y / 1e12 * scale_y

lat2d = np.repeat(grid_lat[:, None], len(grid_lon), axis=1)
lon2d = np.repeat(grid_lon[None, :], len(grid_lat), axis=0)
flat_lat = lat2d.ravel(); flat_lon = lon2d.ravel()
flat_mass = mass_cell_Gt.ravel(); flat_cx = chi_x_cell.ravel(); flat_cy = chi_y_cell.ravel()
depleting = np.where(flat_mass > 1e-6)[0]

def great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2); dlon_ = np.deg2rad(lon2 - lon1)
    return EARTH_RADIUS_M/1000.0 * np.arccos(np.clip(
        np.sin(p1)*np.sin(p2) + np.cos(p1)*np.cos(p2)*np.cos(dlon_), -1, 1))

# net excitation over ALL cells (unassigned cells remain in the net)
net_x = float(chi_x_cell.sum()); net_y = float(chi_y_cell.sum())
net_mag = float(np.hypot(net_x, net_y)); net_dir = np.degrees(np.arctan2(net_y, net_x)) % 360
net_hat = np.array([net_x, net_y]) / net_mag

def attribute(radius_km):
    assign = np.full(len(depleting), -1); dmin = np.full(len(depleting), 1e9)
    for k, (_, la, lo) in enumerate(SYSTEMS):
        d = great_circle_km(flat_lat[depleting], flat_lon[depleting], la, lo)
        closer = (d < dmin) & (d <= radius_km); assign[closer] = k; dmin[closer] = d[closer]
    rows = []
    for k, (name, la, lo) in enumerate(SYSTEMS):
        cells = depleting[assign == k]; mass = float(flat_mass[cells].sum())
        if mass <= 0: continue
        cx = float(flat_cx[cells].sum()); cy = float(flat_cy[cells].sum())
        mag = float(np.hypot(cx, cy)); direction = np.degrees(np.arctan2(cy, cx)) % 360
        proj = float(np.dot([cx, cy], net_hat))
        delta = net_mag - float(np.hypot(net_x - cx, net_y - cy))
        rows.append(dict(name=name, mass=mass, chi=mag, dir=direction,
                         cx=cx, cy=cy, proj=proj, delta=delta,
                         avert_per_kGt=delta / mass * 1000.0))
    return rows

# ---- primary radius result -------------------------------------------------
primary = sorted(attribute(RADIUS_PRIMARY), key=lambda r: -r["delta"])
print(f"NET (all cells): |chi| = {net_mag:.2f} mas toward {net_dir:.0f}E   "
      f"(scales a1={scale_x:.4f}, a2={scale_y:.4f})\n")
print(f"{'System':27s}{'Mass':>7}{'|chi|':>7}{'dir':>5}{'Avert':>9}{'/kGt':>8}")
print(f"{'':27s}{'(Gt)':>7}{'(mas)':>7}{'(E)':>5}{'(mas)':>9}{'(mas)':>8}")
for r in primary:
    print(f"{r['name']:27s}{r['mass']:7.0f}{r['chi']:7.2f}{r['dir']:5.0f}{r['delta']:+9.3f}{r['avert_per_kGt']:+8.2f}")

avert_pos = sum(r["delta"] for r in primary if r["delta"] > 0)
south_asia = sum(r["delta"] for r in primary if r["name"] in ("Indo-Gangetic / NW India", "Indus Basin"))
negatives = [r["name"] for r in primary if r["delta"] < 0]
print(f"\nAvertable (sum of positive delta): {avert_pos:.2f} mas of {net_mag:.2f} net")
print(f"South Asia share of avertable: {100*south_asia/avert_pos:.0f}%  (= {100*south_asia/net_mag:.0f}% of net)")
print(f"Curbing INCREASES drift for: {', '.join(negatives)}")

# ---- radius sensitivity (rank + sign stability) ----------------------------
print("\n--- radius sensitivity: avertable delta (mas) by system ---")
by_radius = {rad: {r["name"]: r["delta"] for r in attribute(rad)} for rad in RADII_KM}
names_primary = [r["name"] for r in primary]
hdr = "System".ljust(27) + "".join(f"{int(rad):>9}" for rad in RADII_KM) + "   sign-stable"
print(hdr)
all_sign_stable = True
for nm in names_primary:
    vals = [by_radius[rad].get(nm, float("nan")) for rad in RADII_KM]
    signs = {np.sign(v) for v in vals if not np.isnan(v)}
    stable = len(signs) == 1; all_sign_stable &= stable
    print(nm.ljust(27) + "".join(f"{v:+9.3f}" for v in vals) + f"   {'yes' if stable else 'NO'}")
# rank stability (Spearman of delta across radii vs primary)
from scipy.stats import spearmanr
def rank_vec(rad):
    return [by_radius[rad].get(nm, float("nan")) for nm in names_primary]
rho_500 = spearmanr(rank_vec(500.0), rank_vec(RADIUS_PRIMARY), nan_policy="omit").correlation
rho_800 = spearmanr(rank_vec(800.0), rank_vec(RADIUS_PRIMARY), nan_policy="omit").correlation
print(f"\nRank correlation of avertable ordering vs r=600: r500 rho={rho_500:.3f}, r800 rho={rho_800:.3f}")
print(f"All systems sign-stable across radii: {all_sign_stable}")

# ---- save hardened CSV -----------------------------------------------------
os.makedirs(OUTDIR, exist_ok=True)
with open(os.path.join(OUTDIR, "conservation_leverage_hardened.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["system", "mass_Gt", "chi_mas", "dir_E", "proj_mas",
                "avertable_delta_mas_r600", "avertable_per_kGt",
                "avertable_delta_r500", "avertable_delta_r800", "sign_stable"])
    for r in primary:
        nm = r["name"]
        vals = [by_radius[rad].get(nm, float("nan")) for rad in RADII_KM]
        signs = {np.sign(v) for v in vals if not np.isnan(v)}
        w.writerow([nm, f"{r['mass']:.1f}", f"{r['chi']:.3f}", f"{r['dir']:.0f}", f"{r['proj']:.3f}",
                    f"{r['delta']:.4f}", f"{r['avert_per_kGt']:.3f}",
                    f"{by_radius[500.0].get(nm, float('nan')):.4f}",
                    f"{by_radius[800.0].get(nm, float('nan')):.4f}",
                    "yes" if len(signs) == 1 else "NO"])
    w.writerow(["NET_all_cells", "", "", f"{net_dir:.0f}", "", f"{net_mag:.4f}", "", "", "", ""])
print(f"\nsaved -> {OUTDIR}/conservation_leverage_hardened.csv")

# expose arrays for the figure script
np.savez(os.path.join(OUTDIR, "_figure_data.npz"),
         names=np.array([r["name"] for r in primary]),
         mass=np.array([r["mass"] for r in primary]),
         chi=np.array([r["chi"] for r in primary]),
         direction=np.array([r["dir"] for r in primary]),
         delta=np.array([r["delta"] for r in primary]),
         net_x=net_x, net_y=net_y, net_mag=net_mag, net_dir=net_dir,
         sys_lat=np.array([s[1] for s in SYSTEMS]), sys_lon=np.array([s[2] for s in SYSTEMS]),
         sys_name=np.array([s[0] for s in SYSTEMS]))
# also save the depletion field + leverage grid for the map
np.savez(os.path.join(OUTDIR, "_map_data.npz"),
         lat=grid_lat, lon=grid_lon, depletion=depletion)
print(f"saved -> {OUTDIR}/_figure_data.npz, _map_data.npz")
