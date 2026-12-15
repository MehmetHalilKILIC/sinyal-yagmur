"""
Adim 1: Her link boyunca gauge-adjusted radar (RADadj, 15 dk birikim) yagisini cikarir.
Link uzerinde 21 esit aralikli nokta -> en yakin radar hucresi -> ortalama (yol ortalamasi).
Cikti: sonuc/radar_yol_15dk.parquet benzeri CSV (index zaman, sutun cml_id), birim mm/saat.
Kullanim: python -I radar_yol_yagisi.py <cml_nc_klasoru> <rad_nc_klasoru> <cikti_klasoru>
"""
import sys, glob, os
import numpy as np, pandas as pd, xarray as xr

cml_dir, rad_dir, out = sys.argv[1:4]
c = xr.open_dataset(sorted(glob.glob(os.path.join(cml_dir, "CML_*.nc")))[0])
# tum aylardaki link kumesi (ilk dosyada olmayan link olabilir)
links = {}
for f in sorted(glob.glob(os.path.join(cml_dir, "CML_*.nc"))):
    d = xr.open_dataset(f)
    for i, cid in enumerate(d["cml_id"].values):
        cid = str(cid)
        if cid not in links:
            links[cid] = (float(d.site_0_lat[i]), float(d.site_0_lon[i]), float(d.site_1_lat[i]), float(d.site_1_lon[i]))
    d.close()

rad_files = sorted(glob.glob(os.path.join(rad_dir, "RADadj_*.nc")))
r0 = xr.open_dataset(rad_files[0])
lat = r0["lat"].values; lon = r0["lon"].values
r0.close()
idx = {}
for cid, (a0, o0, a1, o1) in links.items():
    t = np.linspace(0, 1, 21)
    la = a0 + t * (a1 - a0); lo = o0 + t * (o1 - o0)
    ii = np.abs(lat[:, None] - la[None, :]).argmin(axis=0)
    jj = np.abs(lon[:, None] - lo[None, :]).argmin(axis=0)
    idx[cid] = (ii, jj)

parts = []
for f in rad_files:
    d = xr.open_dataset(f)
    arr = d["rainfall_amount"].values  # (time, lat, lon) mm/15dk
    tm = pd.to_datetime(d["time"].values)
    cols = {}
    for cid, (ii, jj) in idx.items():
        v = arr[:, ii, jj]  # (time, 21)
        with np.errstate(all="ignore"):
            cols[cid] = np.nanmean(v, axis=1) * 4.0  # mm/saat
    parts.append(pd.DataFrame(cols, index=tm))
    d.close()
    print(os.path.basename(f), flush=True)
df = pd.concat(parts).sort_index()
df = df[~df.index.duplicated()]
df.to_csv(os.path.join(out, "radar_yol_15dk_mm_saat.csv.gz"), compression="gzip")
print(df.shape, "max", float(np.nanmax(df.values)))
print(">=50:", int((df >= 50).sum().sum()), ">=100:", int((df >= 100).sum().sum()))
