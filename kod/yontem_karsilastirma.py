"""
Adim 6-9: Kesinti doldurma yontemlerinin karsilastirmasi. Egitim 2021, test 2022 (zaman ayrimi).
Taban (floor) ve ogrenilen parametreler YALNIZCA 2021'den hesaplanir (veri sizintisi onlemi).

Islem (alt link, 1 dk):
  TRSL = TSL - RSL (1 dB yuvarlanmis)
  temel cizgi = TRSL'nin geriye donuk 12 saatlik kayan medyani (en az 60 dk)
  A = max(TRSL - temel, 0) ;  ISLAK ANTEN DUZELTMESI YAPILMADI ; ISLAK/KURU SINIFLANDIRMA YAPILMADI
  R = ITU-R P.838 (pycomlink, ITU_2005) ile A'dan
  Kesinti dakikasi = RSL <= taban2021 + 1 dB ve (ay medyani - RSL) >= 15 dB
Yontemler (15 dk pencere ortalamasi, linkin iki alt linkinin ortalamasi):
  M0 "at"        : kesinti dakikalarini yok say
  M1 "alt_sinir" : kesinti dakikasinda kayitli (tabana yapismis) degeri kullan = alt sinir.
                   (Bu veri setinde Blettner vd. 2023 "aylik minimumla doldurma" yaklasimina esdeger kabul edildi.)
  M2a "carpan"   : kesinti dakikasinda R = R_alt * u   (u 2021'de ogrenilir)
  M2b "ustel"    : kesinti dakikasinda R = R_alt + mu  (sagdan sansurlu ustel kuyruk varsayimi, mu 2021'de)
Referans: link boyunca gauge-adjusted radar (RADadj) 15 dk yagisi.
Ek SENTETIK deney (ayri raporlanir): kesintisiz yogun pencerelerde A yapay olarak tavanlanir.
Kullanim: python -I yontem_karsilastirma.py <cml_nc> <sonuc>
"""
import sys, glob, os, json
import numpy as np, pandas as pd, xarray as xr
from pycomlink.processing.k_R_relation import calc_R_from_A

cml_dir, out = sys.argv[1:3]
rad = pd.read_csv(os.path.join(out, "radar_yol_15dk_mm_saat.csv.gz"), index_col=0, parse_dates=True)
rad.columns = [str(c) for c in rad.columns]
files = sorted(glob.glob(os.path.join(cml_dir, "CML_*.nc")))

# taban: yalnizca 2021
floor21 = {}
for f in files:
    if "_2021" not in os.path.basename(f):
        continue
    d = xr.open_dataset(f)
    r = np.round(d["rsl"].values)
    with np.errstate(all="ignore"):
        mn = np.nanmin(r, axis=2)
    for i, c in enumerate(d["cml_id"].values):
        for j, s in enumerate(d["sublink_id"].values):
            if np.isfinite(mn[i, j]):
                floor21[(str(c), str(s))] = min(floor21.get((str(c), str(s)), np.inf), mn[i, j])
    d.close()

def pol_code(p):
    p = str(p).strip().upper()
    return "V" if p.startswith("V") else "H"

rows = []      # pencere duzeyi kayitlar (link, zaman, radar, R_obs, R_lb_sum, n_blk, n_ok)
synth = []     # sentetik deney ham bilesenleri
for f in files:
    d = xr.open_dataset(f)
    yr = 2021 if "_2021" in os.path.basename(f) else 2022
    rsl = np.round(d["rsl"].values); tsl = np.round(d["tsl"].values)
    t = pd.to_datetime(d["time"].values)
    ids = [str(x) for x in d["cml_id"].values]; subs = [str(x) for x in d["sublink_id"].values]
    L = d["length"].values / 1000.0
    freq = d["frequency"].values / 1000.0; pol = d["polarization"].values
    with np.errstate(all="ignore"):
        med = np.nanmedian(rsl, axis=2)
    for i, c in enumerate(ids):
        if c not in rad.columns or not np.isfinite(L[i]) or L[i] <= 0:
            continue
        per_sub = []
        for j, s in enumerate(subs):
            fl = floor21.get((c, s), np.nan)
            if not np.isfinite(fl) or not np.isfinite(freq[i, j]):
                continue
            trsl = pd.Series(tsl[i, j] - rsl[i, j], index=t)
            if trsl.notna().sum() < 1000:
                continue
            base = trsl.rolling(720, min_periods=60).median()
            A = (trsl - base).clip(lower=0)
            R = pd.Series(calc_R_from_A(A.values, L[i], f_GHz=float(freq[i, j]), pol=pol_code(pol[i, j])), index=t)
            with np.errstate(invalid="ignore"):
                blk = (rsl[i, j] <= fl + 1) & ((med[i, j] - rsl[i, j]) >= 15)
            blk = pd.Series(blk, index=t)
            ok = R.notna() & ~blk
            g = pd.DataFrame({"R_ok": R.where(ok), "R_lb": R.where(blk), "n_blk": blk.astype(int),
                              "n_ok": ok.astype(int), "A": A, "R": R})
            agg = g.resample("15min", label="right", closed="right").agg(
                {"R_ok": "sum", "R_lb": "sum", "n_blk": "sum", "n_ok": "sum"})
            per_sub.append(agg)
            # sentetik: kesintisiz, radar>=20 pencereler icin dakika A serisini sakla
            if yr == 2022:
                rr = rad[c].reindex(agg.index)
                cand = agg.index[(rr >= 20).values & (agg.n_blk.values == 0) & (agg.n_ok.values >= 12)]
                for w in cand:
                    seg = g.loc[w - pd.Timedelta("15min") + pd.Timedelta("1min"): w, "A"].values
                    synth.append(dict(link=c, sub=s, zaman=w, radar=float(rr.loc[w]), A=seg.tolist(),
                                      L=float(L[i]), f=float(freq[i, j]), pol=pol_code(pol[i, j])))
        if not per_sub:
            continue
        S = sum(x[["R_ok", "R_lb", "n_blk", "n_ok"]] for x in per_sub) if len(per_sub) > 1 else per_sub[0]
        S = S.copy(); S["n_sub"] = len(per_sub)
        rr = rad[c].reindex(S.index)
        keep = (rr >= 1).values | (S.n_blk.values > 0) | ((S.R_ok / S.n_ok.replace(0, np.nan)) >= 10).fillna(False).values
        S = S[keep]; S["radar"] = rr[keep].values; S["link"] = c; S["yil"] = yr
        rows.append(S.reset_index().rename(columns={"index": "zaman", "time": "zaman"}))
    d.close()
    print(os.path.basename(f), len(rows), len(synth), flush=True)

W = pd.concat(rows, ignore_index=True)
W = W[W.radar.notna()]
W.to_csv(os.path.join(out, "pencereler.csv.gz"), index=False, compression="gzip")

def est(df, mode, u=1.0, mu=0.0):
    n = df.n_ok + df.n_blk
    if mode == "M0":
        return (df.R_ok / df.n_ok.replace(0, np.nan)).fillna(0.0)
    if mode == "M1":
        return ((df.R_ok + df.R_lb) / n.replace(0, np.nan)).fillna(0.0)
    if mode == "M2a":
        return ((df.R_ok + u * df.R_lb) / n.replace(0, np.nan)).fillna(0.0)
    if mode == "M2b":
        return ((df.R_ok + df.R_lb + mu * df.n_blk) / n.replace(0, np.nan)).fillna(0.0)

tr = W[W.yil == 2021]; te = W[W.yil == 2022]
trb = tr[(tr.n_blk > 0) & (tr.radar >= 1)]
grid_u = np.round(np.arange(1.0, 5.01, 0.1), 2); grid_mu = np.arange(0, 101, 2.0)
rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else np.nan
u_best = float(grid_u[np.argmin([rm(est(trb, "M2a", u=u), trb.radar) for u in grid_u])]) if len(trb) else 1.0
mu_best = float(grid_mu[np.argmin([rm(est(trb, "M2b", mu=m), trb.radar) for m in grid_mu])]) if len(trb) else 0.0

def metrics(df, label):
    outd = {"alt_kume": label, "n_pencere": int(len(df)), "n_link": int(df.link.nunique()) if len(df) else 0}
    for mname in ["M0", "M1", "M2a", "M2b"]:
        e = est(df, mname, u=u_best, mu=mu_best)
        outd[f"{mname}_RMSE"] = rm(e, df.radar)
        outd[f"{mname}_bias"] = float((e - df.radar).mean()) if len(df) else np.nan
    return outd

def detect(df, T):
    outd = {"esik_mm_saat": T, "olay_radar": int((df.radar >= T).sum())}
    for mname in ["M0", "M1", "M2a", "M2b"]:
        e = est(df, mname, u=u_best, mu=mu_best)
        h = int(((e >= T) & (df.radar >= T)).sum()); mi = int(((e < T) & (df.radar >= T)).sum())
        fa = int(((e >= T) & (df.radar < T)).sum())
        outd[mname] = dict(isabet=h, kacirma=mi, yanlis_alarm=fa,
                           POD=h / (h + mi) if h + mi else np.nan, FAR=fa / (h + fa) if h + fa else np.nan,
                           CSI=h / (h + mi + fa) if h + mi + fa else np.nan)
    return outd

def peaks(df):
    # link basina firtina (>=3 saat ara) tepe degerleri; yalnizca kesinti iceren firtinalar
    resl = {m: [] for m in ["M0", "M1", "M2a", "M2b"]}
    for lk, g in df.sort_values("zaman").groupby("link"):
        sid = (g.zaman.diff() > pd.Timedelta("3h")).cumsum()
        for _, s in g.groupby(sid):
            if s.n_blk.sum() == 0 or s.radar.max() < 10:
                continue
            for m in resl:
                resl[m].append(float(est(s, m, u=u_best, mu=mu_best).max() - s.radar.max()))
    return {m: dict(n=len(v), medyan_tepe_hatasi=float(np.median(v)) if v else np.nan,
                    ortalama_mutlak=float(np.mean(np.abs(v))) if v else np.nan) for m, v in resl.items()}

res = {"ogrenilen_parametreler_2021": {"u": u_best, "mu_mm_saat": mu_best, "egitim_pencere_kesintili": int(len(trb))}}
for name, df in [("2021_egitim", tr), ("2022_test", te)]:
    res[name] = {
        "kesintili_ve_radar>=10": metrics(df[(df.n_blk > 0) & (df.radar >= 10)], "kesintili, radar>=10"),
        "radar>=20_tum": metrics(df[df.radar >= 20], "radar>=20"),
        "radar>=1_tum": metrics(df[df.radar >= 1], "radar>=1"),
        "tespit_20": detect(df, 20.0), "tespit_50": detect(df, 50.0),
        "tepe_hatasi_kesintili_firtinalar": peaks(df),
    }

# ---- SENTETIK deney (ayri) ----
srows = []
for s in synth:
    A = np.array(s["A"], dtype=float)
    if np.all(~np.isfinite(A)) or np.nanmax(A) <= 0:
        continue
    cap = 0.6 * np.nanmax(A)
    clipped = A > cap
    Rf = calc_R_from_A(np.where(np.isfinite(A), A, 0), s["L"], f_GHz=s["f"], pol=s["pol"])
    Rc = calc_R_from_A(np.minimum(np.where(np.isfinite(A), A, 0), cap), s["L"], f_GHz=s["f"], pol=s["pol"])
    ok = ~clipped
    n = len(A)
    srows.append(dict(radar=s["radar"], tam=float(np.mean(Rf)),
                      M0=float(np.mean(Rc[ok])) if ok.any() else 0.0,
                      M1=float(np.mean(Rc)),
                      M2a=float((Rc[ok].sum() + u_best * Rc[clipped].sum()) / n),
                      M2b=float((Rc[ok].sum() + (Rc[clipped] + mu_best).sum()) / n),
                      kesik_dk=int(clipped.sum())))
SD = pd.DataFrame(srows)
if len(SD):
    res["SENTETIK_2022"] = {"not": "Gercek kesinti degil. Kesintisiz yogun pencerelerde A, pencere maksimumunun %60'inda tavanlandi.",
                            "n_pencere": int(len(SD)),
                            "RMSE_radara_gore": {m: rm(SD[m], SD.radar) for m in ["tam", "M0", "M1", "M2a", "M2b"]},
                            "RMSE_tavansiz_tahmine_gore": {m: rm(SD[m], SD.tam) for m in ["M0", "M1", "M2a", "M2b"]}}

with open(os.path.join(out, "yontem_karsilastirma.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
