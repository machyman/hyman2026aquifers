import xarray as xr, numpy as np, csv

EARTH_RADIUS_M = 6_371_000.0
A1, A2 = 0.0434, 0.0392          # kernel-moment -> mas (field-independent physical conversion, anchored to published amplitude)
SYSTEMS = [
    ("Indo-Gangetic / NW India",28.5,78.0),("Indus Basin",28.0,69.0),
    ("California Central Valley",37.0,240.0),("Iran / Persian plateau",32.0,53.0),
    ("Arabian aquifer",24.0,45.0),("North China Plain",37.0,116.0),
    ("US High Plains",37.0,258.0),("Tigris-Euphrates",33.0,44.0),
    ("Central Mexico",21.0,260.0),("Caspian / Central Asia",42.0,60.0),
    ("Nubian / NE Africa",22.0,28.0),("Great Artesian",-30.0,145.0)]

# ---- load full field ----
ds = xr.open_dataset("/home/claude/gldas_full/GLDAS_GWS_TWS_annual_2003_2024.nc")
years = ds["year"].values.astype(float)
gws = np.nan_to_num(np.transpose(ds["GWS_tavg"].values,(1,2,0)), nan=0.0)  # (lat,lon,yr)
grid_lat, grid_lon = ds["lat"].values.astype(float), ds["lon"].values.astype(float)
nlat,nlon,nyr = gws.shape; span = years.max()-years.min()
land = np.any(gws!=0, axis=2)

# ---- per-cell OLS secular trend (mm/yr) ----
yc = years - years.mean(); denom = float((yc**2).sum())
slope = ((gws - gws.mean(axis=2,keepdims=True)) * yc[None,None,:]).sum(axis=2)/denom  # mm/yr
depletion = -slope*span          # mm (=kg/m^2), + where GWS decreased over the period

# ---- kernels at native 0.25 deg ----
dlat=dlon=np.deg2rad(0.25)
phi=np.deg2rad(grid_lat)[:,None]; lam=np.deg2rad(grid_lon)[None,:]
cell_area=(EARTH_RADIUS_M**2)*dlon*np.abs(np.sin(phi+dlat/2)-np.sin(phi-dlat/2))*np.ones((1,nlon))
kern_lat=np.sin(phi)*np.cos(phi); kern_x=cell_area*kern_lat*np.cos(lam); kern_y=cell_area*kern_lat*np.sin(lam)
sin2=np.abs(np.sin(2*phi))*np.ones((1,nlon))

mass_cell=depletion*cell_area/1e12          # Gt cumulative change, + = lost
cx=depletion*kern_x/1e12*A1; cy=depletion*kern_y/1e12*A2     # mas (cumulative)

net_x,net_y=float(cx.sum()),float(cy.sum()); net_mag=float(np.hypot(net_x,net_y))
net_dir=np.degrees(np.arctan2(net_y,net_x))%360

print("="*70); print("GLDAS-2.2-DA 2003-2024  CONSERVATION-LEVERAGE CROSS-CHECK"); print("="*70)
print(f"\nNET EXCITATION (cumulative): |chi| = {net_mag:.2f} mas toward {net_dir:.0f}E")
print(f"  rate = {net_mag/span:.3f} mas/yr     [PCR-GLOBWB 1993-2010: 24.78 mas, 1.38 mas/yr, 64E]")

# direction with high latitudes removed (|lat|<=50)
mid=np.abs(grid_lat)<=50
nxm,nym=float(cx[mid,:].sum()),float(cy[mid,:].sum())
print(f"\nDIRECTION SENSITIVITY TO HIGH LATITUDES:")
print(f"  full field           : |{net_mag:.2f}| toward {net_dir:.0f}E")
print(f"  |lat|<=50 only        : |{np.hypot(nxm,nym):.2f}| toward {np.degrees(np.arctan2(nym,nxm))%360:.0f}E")

# ---- efficiency: mass-weighted |sin2phi| ----
w=np.abs(mass_cell)
eff_all=float((w*sin2).sum()/w.sum())
band=(np.abs(grid_lat)>=15)&(np.abs(grid_lat)<=55)
wb=w[band,:]; eff_band=float((wb*sin2[band,:]).sum()/wb.sum())
print(f"\nEFFICIENCY (mass-weighted |sin 2phi|):")
print(f"  whole field          : {eff_all:.3f}")
print(f"  mid-latitude 15-55deg : {eff_band:.3f}     [PCR-GLOBWB: 0.857]")

# ---- latitude breakdown of the loss ----
print(f"\nWHERE THE GROUNDWATER LOSS SITS (signed mass change by latitude band):")
loss_pos = mass_cell.copy(); 
bands=[("60-90 N",60,90),("45-60 N",45,60),("25-45 N",25,45),("0-25 N",0,25),
       ("0-25 S",-25,0),("25-90 S",-90,-25)]
gross=float(mass_cell[mass_cell>0].sum())
for nm,a,b in bands:
    m=(grid_lat>=a)&(grid_lat<b)
    net_b=float(mass_cell[m,:].sum()); loss_b=float(mass_cell[m,:][mass_cell[m,:]>0].sum())
    print(f"  {nm:9s}: net {net_b:+8.0f} Gt | gross loss {loss_b:7.0f} Gt ({100*loss_b/gross:4.1f}% of gross)")
print(f"  (gross loss total = {gross:.0f} Gt; irrigation belt is the 25-45 N band)")

# ---- partition -> per-aquifer chi, conservation leverage (delta), sign ----
lat2d=np.repeat(grid_lat[:,None],nlon,1); lon2d=np.repeat(grid_lon[None,:],nlat,0)
fl_lat,fl_lon=lat2d.ravel(),lon2d.ravel(); fl_m,fl_cx,fl_cy=mass_cell.ravel(),cx.ravel(),cy.ravel()
dep=np.where(fl_m>1e-6)[0]
def gc(la1,lo1,la2,lo2):
    p1,p2=np.deg2rad(la1),np.deg2rad(la2); dl=np.deg2rad(lo2-lo1)
    return EARTH_RADIUS_M/1000*np.arccos(np.clip(np.sin(p1)*np.sin(p2)+np.cos(p1)*np.cos(p2)*np.cos(dl),-1,1))
net_hat=np.array([net_x,net_y])/net_mag
def attribute(R):
    assign=np.full(len(dep),-1); dmin=np.full(len(dep),1e9)
    for k,(_,la,lo) in enumerate(SYSTEMS):
        d=gc(fl_lat[dep],fl_lon[dep],la,lo); c=(d<dmin)&(d<=R); assign[c]=k; dmin[c]=d[c]
    rows=[]
    for k,(nm,la,lo) in enumerate(SYSTEMS):
        cells=dep[assign==k]; mass=float(fl_m[cells].sum())
        if mass<=0: continue
        cxk=float(fl_cx[cells].sum()); cyk=float(fl_cy[cells].sum())
        delta=net_mag-float(np.hypot(net_x-cxk,net_y-cyk))
        rows.append(dict(name=nm,mass=mass,chi=float(np.hypot(cxk,cyk)),
                         dir=np.degrees(np.arctan2(cyk,cxk))%360,delta=delta))
    return rows
prim=sorted(attribute(600.0),key=lambda r:-r["delta"])

# PCR reference deltas
pcr={}
try:
    with open("/mnt/user-data/outputs/conservation_leverage/conservation_leverage_hardened.csv") as f:
        for row in csv.DictReader(f):
            if row["system"]!="NET_all_cells": pcr[row["system"]]=float(row["avertable_delta_mas_r600"])
except Exception as e: print("(PCR csv load:",e,")")

print(f"\nCONSERVATION LEVERAGE per aquifer  (delta>0 curbing SLOWS drift; delta<0 curbing SPEEDS it):")
print(f"{'System':27s}{'mass':>7}{'|chi|':>7}{'dir':>5}{'GLDAS d':>9}{'PCR d':>8}{'sign?':>6}")
sign_match=0; nsys=0
for r in prim:
    p=pcr.get(r["name"],float('nan')); nsys+=1
    same = (np.sign(r["delta"])==np.sign(p)) if not np.isnan(p) else None
    sign_match += 1 if same else 0
    print(f"{r['name']:27s}{r['mass']:7.0f}{r['chi']:7.2f}{r['dir']:5.0f}{r['delta']:+9.3f}{p:+8.2f}{'  yes' if same else ('  NO' if same is not None else '   -'):>6}")
print(f"\nSIGN CRITERION: {sign_match}/{nsys} aquifers match PCR leverage sign")
avert_pos=sum(r["delta"] for r in prim if r["delta"]>0)
sa=sum(r["delta"] for r in prim if r["name"] in ("Indo-Gangetic / NW India","Indus Basin"))
print(f"Avertable (sum positive delta) = {avert_pos:.2f} mas; South Asia share = {100*sa/avert_pos:.0f}%   [PCR: 68%]")
np.savez("/home/claude/gldas_results_arrays.npz",
         grid_lat=grid_lat,grid_lon=grid_lon,depletion=depletion,slope=slope,
         net_x=net_x,net_y=net_y,net_mag=net_mag,net_dir=net_dir)
print("\n(arrays saved)")
