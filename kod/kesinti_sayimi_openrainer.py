"""
SinyalYagmur 2.0 - Fizibilite testi 1: OpenRainER'da GERCEK sinyal kesintisi sayimi.
Yalnizca gercek veri kullanilir; sentetik veri YOKTUR.

Kullanim: python -I kesinti_sayimi_openrainer.py <cml_nc_klasoru> <aws_nc_klasoru> <cikti_klasoru>

Tanimlar
- Ornek (dakika) duzeyinde aday kesinti, bir alt link (sublink) icin:
    (K1) RSL eksik (NaN) ama TSL mevcut  -> alici sinyal alamiyor
    (K2) RSL, o alt linkin 2 yillik minimumuna 1 dB yakin VE o ayki medyandan en az 15 dB asagida
         -> alici alt sinirina yapismis
  Hem RSL hem TSL eksikse bu kesinti DEGIL, veri toplama boslugudur (ayri sayilir).
- Ardisik aday dakikalar (en fazla 2 dakikalik ara) tek bir OLAY olarak birlestirilir.
- Sistemik dakika: o dakikada veri olan alt linklerin >= %20'si ayni anda K1/K2 durumundaysa.
- Etiketler OLASILIKSALDIR (kesin neden degil):
    "teknik_olasi"  : olay suresinin >= %50'si sistemik dakikalarda
                      VEYA en yakin yagmur olcer(ler) <=10 km ve olay penceresinde 0 mm
    "yagis_olasi"   : sistemik degil VE <=10 km'deki en yakin olcerde olay penceresinde
                      15 dk yagis yogunlugu >= 10 mm/saat
    "belirsiz"      : diger her durum (olcer yok/uzak, veri eksik, hafif yagis)
  Nokta olcer, link boyunca yagan yagisi kacirabilir; bu nedenle "teknik_olasi" yanlis olabilir.
"""
import sys, glob, os, json
import numpy as np
import pandas as pd
import xarray as xr

cml_dir, aws_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)

cml_files = sorted(glob.glob(os.path.join(cml_dir, "CML_*.nc")))
aws_files = sorted(glob.glob(os.path.join(aws_dir, "AWS_*.nc")))

def hav_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

# ---- 1) Her alt link icin 2 yillik RSL minimumu (taban) ----
print("Gecis 1: alt link tabanlari", flush=True)
global_min = {}
for f in cml_files:
    d = xr.open_dataset(f)
    rsl = np.round(d["rsl"].values)  # README: 1 dB'e yuvarlama onerilir
    ids = d["cml_id"].values
    subs = d["sublink_id"].values
    with np.errstate(all="ignore"):
        mins = np.nanmin(rsl, axis=2)
    for i, c in enumerate(ids):
        for j, s in enumerate(subs):
            k = (str(c), str(s))
            v = mins[i, j]
            if np.isfinite(v):
                global_min[k] = min(global_min.get(k, np.inf), v)
    d.close()

# ---- AWS: tum aylari birlestir (yalnizca yagis) ----
print("AWS yukleniyor", flush=True)
aws_parts = []
aws_meta = None
for f in aws_files:
    a = xr.open_dataset(f)
    df = a["rainfall_amount"].to_pandas().T  # index time, columns id
    aws_parts.append(df)
    if aws_meta is None:
        aws_meta = pd.DataFrame({"lat": a["latitude"].values, "lon": a["longitude"].values},
                                index=a["id"].values)
    else:
        m = pd.DataFrame({"lat": a["latitude"].values, "lon": a["longitude"].values}, index=a["id"].values)
        aws_meta = pd.concat([aws_meta, m[~m.index.isin(aws_meta.index)]])
    a.close()
aws = pd.concat(aws_parts).sort_index()
aws = aws[~aws.index.duplicated()]
aws.index = pd.to_datetime(aws.index)

# ---- 2) Olay cikarimi ----
print("Gecis 2: olaylar", flush=True)
events = []
stats = {"dakika_toplam_altlink": 0, "dakika_K1": 0, "dakika_K2": 0, "dakika_veri_boslugu": 0,
         "dakika_sistemik": 0, "dakika_toplam": 0}
link_meta = {}
for f in cml_files:
    d = xr.open_dataset(f)
    rsl = np.round(d["rsl"].values)
    tsl = np.round(d["tsl"].values)
    times = pd.to_datetime(d["time"].values)
    ids = [str(x) for x in d["cml_id"].values]
    subs = [str(x) for x in d["sublink_id"].values]
    lat0, lon0 = d["site_0_lat"].values, d["site_0_lon"].values
    lat1, lon1 = d["site_1_lat"].values, d["site_1_lon"].values
    length = d["length"].values
    freq = d["frequency"].values
    for i, c in enumerate(ids):
        link_meta[c] = dict(mid_lat=float((lat0[i] + lat1[i]) / 2), mid_lon=float((lon0[i] + lon1[i]) / 2),
                            length_km=float(length[i]) / 1000.0)
    nC, nS, nT = rsl.shape
    with np.errstate(all="ignore"):
        med = np.nanmedian(rsl, axis=2)
    floor = np.full((nC, nS), np.nan)
    for i, c in enumerate(ids):
        for j, s in enumerate(subs):
            floor[i, j] = global_min.get((c, s), np.nan)
    rsl_nan = np.isnan(rsl)
    tsl_ok = ~np.isnan(tsl)
    K1 = rsl_nan & tsl_ok
    with np.errstate(invalid="ignore"):
        K2 = (~rsl_nan) & (rsl <= (floor[..., None] + 1.0)) & ((med[..., None] - rsl) >= 15.0)
    gap = rsl_nan & ~tsl_ok
    cand = K1 | K2
    has_data = ~gap
    n_data = has_data.reshape(nC * nS, nT).sum(axis=0)
    n_cand = cand.reshape(nC * nS, nT).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        systemic = (n_data > 0) & (n_cand / np.maximum(n_data, 1) >= 0.20)
    stats["dakika_toplam_altlink"] += int(has_data.sum())
    stats["dakika_K1"] += int(K1.sum())
    stats["dakika_K2"] += int(K2.sum())
    stats["dakika_veri_boslugu"] += int(gap.sum())
    stats["dakika_sistemik"] += int(systemic.sum())
    stats["dakika_toplam"] += int(nT)

    for i, c in enumerate(ids):
        for j, s in enumerate(subs):
            x = cand[i, j]
            if not x.any():
                continue
            idx = np.flatnonzero(x)
            # ardisik (<=2 dk ara) birlestir
            splits = np.flatnonzero(np.diff(idx) > 3) + 1
            for grp in np.split(idx, splits):
                st, en = grp[0], grp[-1]
                events.append(dict(
                    cml_id=c, sublink=s, start=times[st], end=times[en],
                    dakika=int(len(grp)), sure_dk=int(en - st + 1),
                    k1_dk=int(K1[i, j, grp].sum()), k2_dk=int(K2[i, j, grp].sum()),
                    sistemik_oran=float(systemic[grp].mean()),
                    frekans_mhz=float(freq[i, j]) if np.isfinite(freq[i, j]) else np.nan,
                ))
    d.close()
    print(os.path.basename(f), "olay sayisi (kumulatif):", len(events), flush=True)

ev = pd.DataFrame(events)

# ---- 3) Yagmur olcer eslestirme ----
print("Gecis 3: olcer eslestirme", flush=True)
near = {}
for c, m in link_meta.items():
    dist = hav_km(m["mid_lat"], m["mid_lon"], aws_meta["lat"].values, aws_meta["lon"].values)
    order = np.argsort(dist)[:3]
    near[c] = [(aws_meta.index[k], float(dist[k])) for k in order]

rows = []
for r in ev.itertuples(index=False):
    nlist = near[r.cml_id]
    gid, gdist = nlist[0]
    w0 = r.start.floor("15min") - pd.Timedelta("15min")
    w1 = r.end.ceil("15min") + pd.Timedelta("15min")
    seg = aws.loc[w0:w1, gid] if gid in aws.columns else pd.Series(dtype=float)
    valid = seg.dropna()
    max_mmh = float(valid.max() * 4.0) if len(valid) else np.nan
    tot_mm = float(valid.sum()) if len(valid) else np.nan
    if r.sistemik_oran >= 0.5:
        lab = "teknik_olasi"
    elif gdist <= 10 and len(valid) and tot_mm == 0.0:
        lab = "teknik_olasi"
    elif gdist <= 10 and len(valid) and max_mmh >= 10.0:
        lab = "yagis_olasi"
    else:
        lab = "belirsiz"
    rows.append(dict(olcer=gid, olcer_km=round(gdist, 2), olcer_max_mm_saat=max_mmh,
                     olcer_toplam_mm=tot_mm, etiket=lab))
ev = pd.concat([ev, pd.DataFrame(rows)], axis=1)
ev["link_km"] = ev["cml_id"].map(lambda c: link_meta[c]["length_km"])
ev.to_csv(os.path.join(out_dir, "openrainer_olaylar.csv"), index=False)

# ---- 4) Ozet ----
def summ(df):
    return dict(olay=int(len(df)),
                sure_dk_medyan=float(df["sure_dk"].median()) if len(df) else None,
                sure_dk_p90=float(df["sure_dk"].quantile(0.9)) if len(df) else None,
                olcer_max_mm_saat_medyan=float(df["olcer_max_mm_saat"].median()) if len(df) else None)

summary = {"dakika_istatistik": stats,
           "alt_link_sayisi": len(global_min),
           "etiket_dagilimi": ev["etiket"].value_counts().to_dict(),
           "yagis_olasi": summ(ev[ev.etiket == "yagis_olasi"]),
           "teknik_olasi": summ(ev[ev.etiket == "teknik_olasi"]),
           "belirsiz": summ(ev[ev.etiket == "belirsiz"])}
yo = ev[ev.etiket == "yagis_olasi"]
bins = [10, 20, 50, 100, 1e9]
summary["yagis_olasi_yogunluk_sinifi"] = pd.cut(yo["olcer_max_mm_saat"], bins=bins, right=False,
                                                labels=["10-20", "20-50", "50-100", ">=100"]).value_counts().sort_index().to_dict()
summary["yagis_olasi_sure_sinifi"] = pd.cut(yo["sure_dk"], bins=[0, 5, 15, 60, 1e9], right=True,
                                            labels=["1-5", "6-15", "16-60", ">60"]).value_counts().sort_index().to_dict()
summary["yagis_olasi_ayri_link"] = int(yo["cml_id"].nunique())
summary["yagis_olasi_ayri_gun"] = int(yo["start"].dt.date.nunique())

# Ayrica: linklere <=10 km olcerlerde 15 dk yogunlugu >=50 ve >=100 mm/saat olan ornekler (yagis firsati)
close_g = sorted({g for c in near for g, dkm in near[c] if dkm <= 10})
sub = aws[[g for g in close_g if g in aws.columns]] * 4.0
summary["yakin_olcer_15dk_ornek_ge50_mm_saat"] = int((sub >= 50).sum().sum())
summary["yakin_olcer_15dk_ornek_ge100_mm_saat"] = int((sub >= 100).sum().sum())
summary["yakin_olcer_sayisi"] = len(close_g)

with open(os.path.join(out_dir, "openrainer_ozet.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
