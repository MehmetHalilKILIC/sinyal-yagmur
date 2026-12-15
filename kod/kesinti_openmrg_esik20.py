"""
OpenMRG (Goteborg, Haz-Agu 2015, 10 sn) - gercek kesinti kontrolu. Sentetik veri yok.
Durum (1 dk, alt link):
  0 normal, 1 alt sinir (RSL <= taban+1 dB ve medyandan >=15 dB asagida),
  2 bosluk (RSL ve TSL eksik), 3 RSL eksik/TSL var
Yogun yagis penceresi: en yakin sehir olcerinde (1 dk) 15 dk toplam*4 >= 50 mm/saat, olcer <=10 km.
Kullanim: python -I kesinti_openmrg.py <openmrg_klasoru> <cikti>
"""
import sys, os, json
import numpy as np, pandas as pd, xarray as xr

base, out = sys.argv[1], sys.argv[2]
d = xr.open_dataset(os.path.join(base, "cml", "cml.nc"))
T = d.sizes["time"]; S = d.sizes["sublink"]
sub_ids = d["sublink"].values
CH = 60000
mins = np.full(S, np.inf); meds = []
for s in range(0, T, CH):
    r = d["rsl"].isel(time=slice(s, s + CH)).values.astype("float32")
    with np.errstate(all="ignore"):
        mins = np.fmin(mins, np.nanmin(r, axis=0)); meds.append(np.nanmedian(r, axis=0))
    print("gecis1", s, flush=True)
med = np.nanmedian(np.vstack(meds), axis=0)

t_all = pd.to_datetime(d["time"].values)
minute = t_all.floor("1min")
umin = minute.unique()
state = np.zeros((len(umin), S), dtype="int8")
pos = pd.Index(umin)
for s in range(0, T, CH):
    sl = slice(s, s + CH)
    r = d["rsl"].isel(time=sl).values.astype("float32")
    t = d["tsl"].isel(time=sl).values.astype("float32")
    m = minute[sl]
    df_r = pd.DataFrame(r, index=m); df_t = pd.DataFrame(t, index=m)
    rmin = df_r.groupby(level=0).min()
    rnan = df_r.isna().groupby(level=0).mean()
    tnan = df_t.isna().groupby(level=0).mean()
    st = np.zeros(rmin.shape, dtype="int8")
    with np.errstate(invalid="ignore"):
        k2 = (rmin.values <= mins + 1) & ((med - rmin.values) >= 15)
    st[k2] = 1
    st[(rnan.values >= 0.5) & (tnan.values < 0.5)] = 3
    st[(rnan.values >= 0.5) & (tnan.values >= 0.5)] = 2
    idx = pos.get_indexer(rmin.index)
    state[idx] = np.maximum(state[idx], st)
    print("gecis2", s, flush=True)

meta = pd.read_csv(os.path.join(base, "cml", "cml_metadata.csv"))
meta = meta.set_index("Sublink").reindex(sub_ids)
gm = pd.read_csv(os.path.join(base, "gauges", "city", "CityGauges-metadata.csv"), encoding="utf-8-sig").set_index("Name")
g = pd.read_csv(os.path.join(base, "gauges", "city", "CityGauges-2015JJA.csv"), index_col=0, parse_dates=True)
g.index = g.index.tz_localize(None)
g15 = g.rolling("15min").sum() * 4.0  # mm/saat

def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))

counts = {"normal": 0, "alt_sinir": 0, "bosluk": 0, "rsl_eksik_tsl_var": 0}
names = {0: "normal", 1: "alt_sinir", 2: "bosluk", 3: "rsl_eksik_tsl_var"}
used = set()
st_df = pd.DataFrame(state, index=pos)
for j in range(S):
    row = meta.iloc[j]
    if pd.isna(row.get("NearLatitude_DecDeg")):
        continue
    la = (row.NearLatitude_DecDeg + row.FarLatitude_DecDeg) / 2
    lo = (row.NearLongitude_DecDeg + row.FarLongitude_DecDeg) / 2
    dist = hav(la, lo, gm.Latitude_DecDeg.values, gm.Longitude_DecDeg.values)
    k = int(np.argmin(dist))
    if dist[k] > 10:
        continue
    gname = gm.index[k]
    heavy_t = g15.index[(g15[gname] >= 20).values]
    # 15 dk pencere: o dakikayla biten 15 dk
    for ht in heavy_t[::15] if len(heavy_t) > 0 else []:
        w = st_df.iloc[:, j].loc[ht - pd.Timedelta("14min"): ht]
        if len(w) == 0:
            continue
        v = int(w.max())
        counts[names[v]] += 1
        used.add(j)

res = {"altlink": int(S), "taban_dBm_medyan": float(np.nanmedian(mins)),
       "dakika_durum_orani": {names[k]: float((state == k).mean()) for k in names},
       "yogun_yagis_pencere_durumu(olcer>=20mm/saat,<=10km)": counts,
       "ilgili_altlink": len(used),
       "olcer_1dk_15dk_toplam>=50mm_saat_dakika_sayisi": int((g15 >= 50).sum().sum()),
       "olcer_1dk_15dk_toplam>=100mm_saat_dakika_sayisi": int((g15 >= 100).sum().sum())}
with open(os.path.join(out, "openmrg_kontrol_esik20.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))
