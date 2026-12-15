"""
Adim 2-5: (2) Kesintileri RADAR yol yagisiyla yeniden etiketle, (3) sorunlu 5 linki cikar,
(4) esik duyarlilik analizi, (5) ayni firtinadan gelen kesintileri grupla.
Yalnizca gercek veri.
Kullanim: python -I radar_etiket_duyarlilik.py <cml_nc> <sonuc_klasoru>
"""
import sys, glob, os, json, itertools
import numpy as np, pandas as pd, xarray as xr

cml_dir, out = sys.argv[1:3]
rad = pd.read_csv(os.path.join(out, "radar_yol_15dk_mm_saat.csv.gz"), index_col=0, parse_dates=True)
rad.columns = [str(c) for c in rad.columns]
files = sorted(glob.glob(os.path.join(cml_dir, "CML_*.nc")))

# --- Tum aylari bir kez yukle: alt link bazinda rsl (yuvarlanmis) ---
print("yukleniyor", flush=True)
months = []
for f in files:
    d = xr.open_dataset(f)
    months.append(dict(rsl=np.round(d["rsl"].values).astype("float32"),
                       tsl=np.round(d["tsl"].values).astype("float32"),
                       t=pd.to_datetime(d["time"].values),
                       ids=[str(x) for x in d["cml_id"].values],
                       subs=[str(x) for x in d["sublink_id"].values]))
    d.close()

def floors(year=None):
    g = {}
    for m in months:
        sel = np.ones(len(m["t"]), bool) if year is None else (m["t"].year == year)
        if not sel.any():
            continue
        with np.errstate(all="ignore"):
            mn = np.nanmin(m["rsl"][:, :, sel], axis=2)
        for i, c in enumerate(m["ids"]):
            for j, s in enumerate(m["subs"]):
                if np.isfinite(mn[i, j]):
                    g[(c, s)] = min(g.get((c, s), np.inf), mn[i, j])
    return g

def extract(gfloor, margin=1.0, drop=15.0, sysfrac=0.20):
    ev = []
    for m in months:
        rsl = m["rsl"]; nC, nS, nT = rsl.shape
        with np.errstate(all="ignore"):
            med = np.nanmedian(rsl, axis=2)
        fl = np.array([[gfloor.get((c, s), np.nan) for s in m["subs"]] for c in m["ids"]])
        with np.errstate(invalid="ignore"):
            k2 = (~np.isnan(rsl)) & (rsl <= fl[..., None] + margin) & ((med[..., None] - rsl) >= drop)
        has = ~(np.isnan(rsl) & np.isnan(m["tsl"]))
        nd = has.reshape(-1, nT).sum(0); nk = k2.reshape(-1, nT).sum(0)
        systemic = (nd > 0) & (nk / np.maximum(nd, 1) >= sysfrac)
        for i, c in enumerate(m["ids"]):
            for j in range(nS):
                x = k2[i, j]
                if not x.any():
                    continue
                idx = np.flatnonzero(x)
                for grp in np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1):
                    ev.append((c, m["subs"][j], m["t"][grp[0]], m["t"][grp[-1]], int(grp[-1] - grp[0] + 1),
                               float(systemic[grp].mean())))
    return pd.DataFrame(ev, columns=["cml_id", "sub", "start", "end", "sure_dk", "sistemik"])

def label_radar(ev, rain_thr=10.0):
    lab, rmax = [], []
    for r in ev.itertuples(index=False):
        if r.cml_id not in rad.columns:
            lab.append("belirsiz"); rmax.append(np.nan); continue
        w = rad.loc[r.start.floor("15min"): r.end.ceil("15min") + pd.Timedelta("15min"), r.cml_id].dropna()
        mx = float(w.max()) if len(w) else np.nan; rmax.append(mx)
        if r.sistemik >= 0.5:
            lab.append("teknik_olasi")
        elif len(w) and mx == 0.0:
            lab.append("teknik_olasi")
        elif len(w) and mx >= rain_thr:
            lab.append("yagis_olasi")
        else:
            lab.append("belirsiz")
    ev = ev.copy(); ev["radar_max_mm_saat"] = rmax; ev["etiket"] = lab
    return ev

res = {}
# --- Ana etiketleme (2 yillik taban, onceki tanimla ayni) ---
g_all = floors()
ev = extract(g_all)
ev = label_radar(ev)
ev.to_csv(os.path.join(out, "radar_etiketli_olaylar.csv"), index=False)
res["radar_etiket_dagilimi"] = ev["etiket"].value_counts().to_dict()
yo = ev[ev.etiket == "yagis_olasi"]
res["radar_yagis_olasi_yogunluk"] = pd.cut(yo.radar_max_mm_saat, [10, 20, 50, 100, 1e9], right=False,
                                         labels=["10-20", "20-50", "50-100", ">=100"]).value_counts().sort_index().to_dict()
res["radar_yagis_olasi_ayri_link"] = int(yo.cml_id.nunique())

# --- Onceki (olcer) etiketleriyle uyum ---
old = pd.read_csv(os.path.join(out, "openrainer_olaylar.csv"), parse_dates=["start"], dtype={"cml_id": str, "sublink": str})
m = ev.merge(old[["cml_id", "sublink", "start", "etiket"]].rename(columns={"sublink": "sub", "etiket": "olcer_etiket"}),
             on=["cml_id", "sub", "start"], how="left")
res["olcer_vs_radar_capraz_tablo"] = pd.crosstab(m.olcer_etiket, m.etiket).to_dict()

# --- (3) Sorunlu 5 link (teknik_olasi olaylarinda en cok) ---
top5 = ev[ev.etiket == "teknik_olasi"].cml_id.value_counts().head(5)
res["sorunlu_5_link"] = top5.to_dict()
f5 = ev[~ev.cml_id.isin(top5.index)]
res["sorunlu_5_cikarilinca_etiket_dagilimi"] = f5["etiket"].value_counts().to_dict()

# --- (5) Firtina gruplama: yagis_olasi olaylari zaman icinde >=3 saat ara ile ayrilan firtinalar ---
yo = ev[ev.etiket == "yagis_olasi"].sort_values("start")
storm_id = (yo.start.diff() > pd.Timedelta("3h")).cumsum()
yo = yo.assign(firtina=storm_id.values)
st = yo.groupby("firtina").agg(baslangic=("start", "min"), olay=("start", "size"),
                               link=("cml_id", "nunique"), radar_max=("radar_max_mm_saat", "max"))
st.to_csv(os.path.join(out, "firtina_gruplari.csv"))
res["firtina_sayisi"] = int(len(st))
res["firtina_radar_max_sinif"] = pd.cut(st.radar_max, [10, 20, 50, 100, 1e9], right=False,
                                       labels=["10-20", "20-50", "50-100", ">=100"]).value_counts().sort_index().to_dict()
res["firtina_basina_olay_medyan"] = float(st.olay.median())
res["en_buyuk_5_firtinanin_olay_payi"] = float(st.olay.nlargest(5).sum() / st.olay.sum())
res["firtina_yil_dagilimi"] = st.baslangic.dt.year.value_counts().sort_index().to_dict()

# --- (4) Duyarlilik: margin x drop x rain_thr (sistemik 0.2 sabit) ---
sens = []
for margin, drop in itertools.product([0.0, 1.0, 2.0], [10.0, 15.0, 20.0]):
    e = extract(g_all, margin=margin, drop=drop)
    e = label_radar(e, rain_thr=10.0)
    y = e[e.etiket == "yagis_olasi"]
    for thr in [5.0, 10.0, 20.0]:
        n = int(((e.etiket != "teknik_olasi") & (e.radar_max_mm_saat >= thr) & (e.sistemik < 0.5)).sum())
        sens.append(dict(margin_dB=margin, drop_dB=drop, yagis_esik=thr, toplam_olay=len(e),
                         yagis_olasi=n, teknik_olasi=int((e.etiket == "teknik_olasi").sum())))
    print("duyarlilik", margin, drop, flush=True)
res["duyarlilik"] = sens
pd.DataFrame(sens).to_csv(os.path.join(out, "duyarlilik.csv"), index=False)

with open(os.path.join(out, "radar_etiket_ozet.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "duyarlilik"}, ensure_ascii=False, indent=2, default=str))
print(pd.DataFrame(sens).to_string())
