import xarray as xr, numpy as np, scipy.io as sio
EARTH_RADIUS_M=6_371_000.0
def efficiency_field(depl, glat, glon, dlat_deg):
    phi=np.deg2rad(glat)[:,None]
    sin2=np.abs(np.sin(2*phi))*np.ones((1,len(glon)))
    dlat=dlon=np.deg2rad(dlat_deg)
    area=(EARTH_RADIUS_M**2)*dlon*np.abs(np.sin(phi+dlat/2)-np.sin(phi-dlat/2))*np.ones((1,len(glon)))
    mass=depl*area/1e12
    out={}
    for lo_,hi_ in [(15,55),(20,50),(10,60)]:
        b=(np.abs(glat)>=lo_)&(np.abs(glat)<=hi_)
        for wn,w in [("|mass|",np.abs(mass)),("loss",np.where(mass>0,mass,0.0))]:
            wb=w[b,:]; out[(lo_,hi_,wn)]=float((wb*sin2[b,:]).sum()/wb.sum())
    # whole field too
    out[("whole","|mass|")]=float((np.abs(mass)*sin2).sum()/np.abs(mass).sum())
    return out

# GLDAS
ds=xr.open_dataset("/home/claude/gldas_full/GLDAS_GWS_TWS_annual_2003_2024.nc")
yrs=ds["year"].values.astype(float); gws=np.nan_to_num(np.transpose(ds["GWS_tavg"].values,(1,2,0)),nan=0.0)
glat,glon=ds["lat"].values.astype(float),ds["lon"].values.astype(float)
yc=yrs-yrs.mean(); slope=((gws-gws.mean(axis=2,keepdims=True))*yc[None,None,:]).sum(axis=2)/float((yc**2).sum())
gld=efficiency_field(-slope*(yrs.max()-yrs.min()), glat, glon, 0.25)

# PCR (endpoint depletion 1993-2010, same as the manuscript pipeline)
mat=sio.loadmat("/mnt/user-data/uploads/Groundwater_Wada_1960-2010.mat")
st=mat["groundwater"]; plat=mat["lat_origin"].ravel().astype(float); plon=mat["lon_origin"].ravel().astype(float)
t=mat["time"]; yy=t[:,0].astype(int); mm=t[:,1].astype(int)
i0=int(np.where((yy==1993)&(mm==1))[0][0]); i1=int(np.where((yy==2010)&(mm==12))[0][0])
pcr=efficiency_field(-(st[:,:,i1]-st[:,:,i0]), plat, plon, 0.5)

print(f"{'band/weight':22s}{'GLDAS':>9}{'PCR':>9}{'|diff|':>8}")
keys=[(15,55,"|mass|"),(20,50,"|mass|"),(10,60,"|mass|"),(15,55,"loss"),(20,50,"loss"),(10,60,"loss"),("whole","|mass|")]
maxd=0
for k in keys:
    g,p=gld[k],pcr[k]; maxd=max(maxd,abs(g-p) if k!=("whole","|mass|") else 0)
    lab = f"{k[0]}-{k[1]} {k[2]}" if k[0]!="whole" else "whole-field |mass|"
    print(f"{lab:22s}{g:9.3f}{p:9.3f}{abs(g-p):8.3f}")
print(f"\nmax |GLDAS-PCR| over mid-lat bands = {maxd:.3f}")
print("=> efficiencies move TOGETHER across choices" if maxd<0.06 else "=> efficiencies DIVERGE under some choices")
