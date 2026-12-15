"""
Kontrol analizi (yalnizca gercek veri):
 A) Alt link tabanlari (2 yillik min RSL) dagilimi -> alici duyarlilik sinirina mi yapisiyor?
 B) Veri bosluklari (RSL ve TSL birlikte eksik) yagisla iliskili mi?
    Kesinti bu veri setinde "bosluk" olarak kaydediliyor olabilir.
    Her alt link icin, sistemik olmayan bosluk olaylari cikarilip en yakin olcerle eslestirilir.
 C) Yagisli (olcer >=50 mm/saat, <=10 km) 15 dk pencerelerde linklerin durumu:
    normal veri / alt sinir (K2) / bosluk orani.
Kullanim: python -I kontrol_taban_ve_bosluk.py <cml_nc> <aws_nc> <cikti>
"""
import sys, glob, os, json
import numpy as np, pandas as pd, xarray as xr

cml_dir, aws_dir, out_dir = sys.argv[1:4]
cml_files = sorted(glob.glob(os.path.join(cml_dir, "CML_*.nc")))
aws_files = sorted(glob.glob(os.path.join(aws_dir, "AWS_*.nc")))

def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))

aws_parts, meta = [], None
for f in aws_files:
    a = xr.open_dataset(f)
    aws_parts.append(a["rainfall_amount"].to_pandas().T)
    m = pd.DataFrame({"lat": a["latitude"].values, "lon": a["longitude"].values}, index=a["id"].values)
    meta = m if meta is None else pd.concat([meta, m[~m.index.isin(meta.index)]])
    a.close()
aws = pd.concat(aws_parts).sort_index(); aws = aws[~aws.index.duplicated()]

gmin, floors = {}, []
link_near = {}
gap_events = []
heavy = {"normal": 0, "alt_sinir": 0, "bosluk": 0}
heavy_links = set()

# taban icin ilk gecis
for f in cml_files:
    d = xr.open_dataset(f)
    r = np.round(d["rsl"].values)
    with np.errstate(all="ignore"):
        mn = np.nanmin(r, axis=2)
    for i, c in enumerate(d["cml_id"].values):
        for j, s in enumerate(d["sublink_id"].values):
            if np.isfinite(mn[i, j]):
                k = (str(c), str(s)); gmin[k] = min(gmin.get(k, np.inf), mn[i, j])
    d.close()
fl = np.array(list(gmin.values()))

for f in cml_files:
    d = xr.open_dataset(f)
    r = np.round(d["rsl"].values); t = np.round(d["tsl"].values)
    times = pd.to_datetime(d["time"].values)
    ids = [str(x) for x in d["cml_id"].values]; subs = [str(x) for x in d["sublink_id"].values]
    for i, c in enumerate(ids):
        if c not in link_near:
            la = (d["site_0_lat"].values[i] + d["site_1_lat"].values[i]) / 2
            lo = (d["site_0_lon"].values[i] + d["site_1_lon"].values[i]) / 2
            dist = hav_km(la, lo, meta["lat"].values, meta["lon"].values)
            k = int(np.argmin(dist)); link_near[c] = (meta.index[k], float(dist[k]))
    gap = np.isnan(r) & np.isnan(t)
    nC, nS, nT = r.shape
    # sistemik bosluk: ayni dakikada alt linklerin >=%20'si bosluktaysa (toplam alt link sayisina gore)
    frac = gap.reshape(nC * nS, nT).mean(axis=0)
    systemic = frac >= 0.20
    with np.errstate(all="ignore"):
        med = np.nanmedian(r, axis=2)
    floor = np.array([[gmin.get((c, s), np.nan) for s in subs] for c in ids])
    with np.errstate(invalid="ignore"):
        k2 = (~np.isnan(r)) & (r <= floor[..., None] + 1) & ((med[..., None] - r) >= 15)
    tser = pd.Series(np.arange(nT), index=times)
    for i, c in enumerate(ids):
        g, gd = link_near[c]
        if gd > 10 or g not in aws.columns:
            continue
        rain = aws[g].reindex(pd.date_range(times[0].floor("15min"), times[-1].ceil("15min"), freq="15min"))
        heavy_slots = rain[rain * 4 >= 50].index
        for j in range(nS):
            # C) yogun yagis pencereleri
            for hs in heavy_slots:
                sl = (times > hs - pd.Timedelta("15min")) & (times <= hs)  # 15 dk birikim penceresi
                if not sl.any():
                    continue
                gg = gap[i, j, sl].mean(); kk = k2[i, j, sl].mean()
                if gg > 0.5:
                    heavy["bosluk"] += 1
                elif kk > 0:
                    heavy["alt_sinir"] += 1
                else:
                    heavy["normal"] += 1
                heavy_links.add(c)
            # B) sistemik olmayan bosluk olaylari
            x = gap[i, j] & ~systemic
            if not x.any():
                continue
            idx = np.flatnonzero(x)
            for grp in np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1):
                if len(grp) > 180:  # 3 saatten uzun bosluklar bakim/kopukluk; yine de say
                    pass
                st, en = times[grp[0]], times[grp[-1]]
                seg = aws.loc[st.floor("15min") - pd.Timedelta("15min"): en.ceil("15min") + pd.Timedelta("15min"), g].dropna()
                gap_events.append(dict(cml_id=c, sub=subs[j], start=st, sure_dk=int(grp[-1] - grp[0] + 1),
                                       olcer_max_mm_saat=float(seg.max() * 4) if len(seg) else np.nan,
                                       olcer_toplam_mm=float(seg.sum()) if len(seg) else np.nan))
    d.close()
    print(os.path.basename(f), len(gap_events), heavy, flush=True)

ge = pd.DataFrame(gap_events)
ge.to_csv(os.path.join(out_dir, "openrainer_bosluk_olaylari.csv"), index=False)
short = ge[ge.sure_dk <= 60]
res = {
    "A_taban_dBm": {"min": float(fl.min()), "p10": float(np.percentile(fl, 10)), "medyan": float(np.median(fl)),
                    "p90": float(np.percentile(fl, 90)), "max": float(fl.max()),
                    "en_sik_degerler": pd.Series(fl).value_counts().head(8).to_dict()},
    "B_sistemik_olmayan_bosluk_olayi_<=10km_olcer": int(len(ge)),
    "B_60dk_ve_alti": int(len(short)),
    "B_60dk_alti_olcer_>=10_mm_saat": int((short.olcer_max_mm_saat >= 10).sum()),
    "B_60dk_alti_olcer_>=50_mm_saat": int((short.olcer_max_mm_saat >= 50).sum()),
    "B_60dk_alti_olcer_0_mm": int((short.olcer_toplam_mm == 0).sum()),
    "C_yogun_yagis_15dk_pencere_altlink_durumu(olcer>=50mm/saat,<=10km)": heavy,
    "C_ilgili_link_sayisi": len(heavy_links),
}
with open(os.path.join(out_dir, "openrainer_kontrol.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
