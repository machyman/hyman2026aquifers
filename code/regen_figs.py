#!/usr/bin/env python3
"""Regenerate manuscript figures as vector PDFs with the FTQ fixes.
Data are the verified values from realdata_attribution.py (seed 20260616) and the
sourced aquifer dataset; no Monte-Carlo is re-run here, so every displayed number
is identical to the committed figures. Heatmap (real_rank_stability.png, viridis,
CVD-safe) is kept as-is."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv, os

plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})
OUT = "figures"
# Okabe-Ito colorblind-safe palette
BLUE, ORANGE, GREY, RED = "#0072B2", "#E69F00", "#999999", "#D55E00"

# ---------- Figure 1: drivers (fixed constants from Sec. 5) ----------
drivers = [("Groundwater",4.34),("Greenland ice sheet",3.86),("Antarctic ice sheet",2.37),
           ("Reservoir impoundment",1.42),("Glaciers & ice caps",1.28),
           ("Snow/permafrost",0.65),("Soil moisture",0.38)]
names=[d[0] for d in drivers][::-1]; vals=[d[1] for d in drivers][::-1]
cols=[RED if n=="Groundwater" else BLUE for n in names]
fig,ax=plt.subplots(figsize=(7.2,4.0))
ax.barh(names,vals,color=cols)
for y,v in enumerate(vals): ax.text(v+0.06,y,f"{v:.2f}",va="center",fontsize=9)
ax.set_xlabel(r"Polar-motion excitation trend, 1993--2010 (cm yr$^{-1}$)")
ax.set_xlim(0,4.8)
fig.tight_layout(); fig.savefig(f"{OUT}/A_groundwater_vs_ice.pdf"); plt.close(fig)

# ---------- load sourced dataset ----------
rows=[]
with open("/home/claude/realdata/aquifer_dataset_sourced.csv") as f:
    for r in csv.DictReader(f):
        rows.append({"name":r["name"],"km3":float(r["km3_yr"]),
                     "pm":float(r["pm_contribution"]),"conf":r["conf"]})

# ---------- Figure 2a: ranking by PM contribution, CVD-safe + hatch + legend ----------
rk=sorted(rows,key=lambda d:d["pm"])           # ascending for barh
confcol={"high":BLUE,"med":ORANGE,"est":GREY}
confhatch={"high":"","med":"///","est":"xx"}
fig,ax=plt.subplots(figsize=(7.4,4.6))
for y,d in enumerate(rk):
    ax.barh(y,d["pm"],color=confcol[d["conf"]],hatch=confhatch[d["conf"]],edgecolor="white")
    ax.text(d["pm"]+0.05,y,f"{d['pm']:.1f}",va="center",fontsize=8)
ax.set_yticks(range(len(rk))); ax.set_yticklabels([d["name"] for d in rk])
ax.set_xlabel(r"Relative polar-motion contribution (mass $\times$ leverage)")
ax.set_xlim(0,7.2)
from matplotlib.patches import Patch
leg=[Patch(facecolor=BLUE,label="high-confidence source"),
     Patch(facecolor=ORANGE,hatch="///",label="medium-confidence source"),
     Patch(facecolor=GREY,hatch="xx",label="lower-confidence (regional) estimate")]
ax.legend(handles=leg,loc="lower right",fontsize=8,frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/real_ranking.pdf"); plt.close(fig)

# ---------- Figure 2b: mass-rank vs PM-rank slope chart, crossing emphasis ----------
by_mass=sorted(rows,key=lambda d:-d["km3"])
by_pm  =sorted(rows,key=lambda d:-d["pm"])
mrank={d["name"]:i for i,d in enumerate(by_mass)}
prank={d["name"]:i for i,d in enumerate(by_pm)}
# highlight only the systems that genuinely change rank (the diagnostic crossing)
highlight={"US High Plains (Ogallala)":RED,"Arabian aquifer system":ORANGE}
fig,ax=plt.subplots(figsize=(7.6,5.2))
for d in rows:
    n=d["name"]; c=highlight.get(n,GREY); lw=2.4 if n in highlight else 1.0
    z=3 if n in highlight else 1
    ax.plot([0,1],[mrank[n],prank[n]],"-o",color=c,lw=lw,alpha=0.95 if n in highlight else 0.5,zorder=z)
    ax.text(-0.02,mrank[n],n,ha="right",va="center",fontsize=8.5,
            color="black" if n in highlight else "#555")
    ax.text(1.02,prank[n],n,ha="left",va="center",fontsize=8.5,
            color="black" if n in highlight else "#555")
ax.set_xlim(-0.95,1.95); ax.set_ylim(len(rows)-0.5,-0.5)
ax.set_xticks([0,1]); ax.set_xticklabels(["Rank by\nmass","Rank by\npolar motion"])
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/B_mass_vs_geography.pdf"); plt.close(fig)

# ---------- Figure 3 bottom: conclusion robustness bars (verified values, clean labels, no "!=") ----------
con=[("Top 3 systems carry > half (C1)",84.9),
     (r"PM ranking $\neq$ mass ranking (C2)",94.6),
     ("Top contributor extratropical N (C3)",100.0),
     ("Longitudinal cancellation holds (C4)",100.0)][::-1]
fig,ax=plt.subplots(figsize=(7.6,3.0))
cl=[c[0] for c in con]; cv=[c[1] for c in con]
ax.barh(cl,cv,color=BLUE)
for y,v in enumerate(cv): ax.text(v+0.8,y,f"{v:.1f}%",va="center",fontsize=9)
ax.set_xlim(0,112); ax.set_xlabel("Probability conclusion holds (%)")
fig.tight_layout(); fig.savefig(f"{OUT}/real_conclusion_robustness.pdf"); plt.close(fig)

print("Regenerated PDFs:", [f for f in os.listdir(OUT) if f.endswith(".pdf")])
