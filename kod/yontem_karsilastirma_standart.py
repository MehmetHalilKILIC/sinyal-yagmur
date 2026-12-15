"""
TEST 3: Standart CML hattı ile kesinti doldurma yöntemlerinin karşılaştırması.
Eğitim 2021, test 2022. Taban (floor), ıslak/kuru eşiği, u ve mu YALNIZCA 2021'den.

Hat (alt link, 1 dk), Test 2'deki kaba hattan farkı:
  TRSL = TSL - RSL
  Islak/kuru: 60 dk merkezli kayan std (Schleiss & Berne 2010), eşik adayları THR; kesinti dakikası zorla ıslak
  Temel çizgi: pycomlink baseline_constant (ıslakta son kuru 5 dk ortalaması sabit)
  Islak anten: pycomlink waa_schleiss_2013 (waa_max=2.3 dB, delta_t=1, tau=15)
  A = max(TRSL - temel - WAA, 0); kuruda A = 0
  R = ITU-R P.838 (pycomlink calc_R_from_A)
Kesinti dakikası (Test 2 ile aynı): RSL <= taban2021 + 1 dB ve (ay medyanı - RSL) >= 15 dB
Yöntemler: M0 at / M1 alt sınır / M2a alt*u / M2b alt+mu (u: 0.2-5, mu: -50..100)
Referans: link boyu RADadj radar 15 dk.
Kullanım: python -I yontem_karsilastirma_standart.py <cml_nc> <sonuc>
"""
import sys, glob, os, json
import numpy as np, pandas as pd, xarray as xr
from pycomlink.processing.k_R_relation import calc_R_from_A
from pycomlink.processing.baseline import baseline_constant
from pycomlink.processing.wet_antenna import waa_schleiss_2013

THR = [0.6, 0.8, 1.2, 1.6]
WIN = 60
cml_dir, out = sys.argv[1:3]
rad = pd.read_csv(os.path.join(out, "radar_yol_15dk_mm_saat.csv.gz"), index_col=0, parse_dates=True)
rad.columns = [str(c) for c in rad.columns]
files = sorted(glob.glob(os.path.join(cml_dir, "CML_*.nc")))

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
    return "V" if str(p).strip().upper().startswith("V") else "H"

K = range(len(THR))
cols = ["n_blk"] + [f"{p}{k}" for k in K for p in ("R_ok", "R_lb", "n_ok", "n_wet")]
rows = []
for f in files:
    d = xr.open_dataset(f)
    yr = 2021 if "_2021" in os.path.basename(f) else 2022
    rsl_all = d["rsl"].values.astype(float); tsl_all = d["tsl"].values.astype(float)
    t = pd.to_datetime(d["time"].values)
    ids = [str(x) for x in d["cml_id"].values]; subs = [str(x) for x in d["sublink_id"].values]
    L = d["length"].values / 1000.0
    freq = d["frequency"].values / 1000.0; pol = d["polarization"].values
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.round(rsl_all), axis=2)
    for i, c in enumerate(ids):
        if c not in rad.columns or not np.isfinite(L[i]) or L[i] <= 0:
            continue
        per_sub = []
        for j, s in enumerate(subs):
            fl = floor21.get((c, s), np.nan)
            if not np.isfinite(fl) or not np.isfinite(freq[i, j]):
                continue
            rsl = rsl_all[i, j]; trsl = tsl_all[i, j] - rsl
            if np.isfinite(trsl).sum() < 1000:
                continue
            with np.errstate(invalid="ignore"):
                blk = (np.round(rsl) <= fl + 1) & ((med[i, j] - np.round(rsl)) >= 15)
            sd = pd.Series(trsl).rolling(WIN, center=True, min_periods=WIN // 2).std().values
            g = {"n_blk": blk.astype(int)}
            for k, th in enumerate(THR):
                with np.errstate(invalid="ignore"):
                    wet = (np.nan_to_num(sd, nan=0.0) > th) | blk
                base = baseline_constant(trsl, wet, n_average_last_dry=5)
                waa = waa_schleiss_2013(rsl=trsl, baseline=base, wet=wet, waa_max=2.3, delta_t=1, tau=15)
                A = np.clip(trsl - base - waa, 0, None)
                A = np.where(wet, A, np.where(np.isfinite(A), 0.0, np.nan))
                R = calc_R_from_A(A, L[i], f_GHz=float(freq[i, j]), pol=pol_code(pol[i, j]))
                ok = np.isfinite(R) & ~blk
                g[f"R_ok{k}"] = np.where(ok, R, 0.0); g[f"R_lb{k}"] = np.where(blk & np.isfinite(R), R, 0.0)
                g[f"n_ok{k}"] = ok.astype(int); g[f"n_wet{k}"] = wet.astype(int)
            agg = pd.DataFrame(g, index=t).resample("15min", label="right", closed="right").sum()
            per_sub.append(agg)
        if not per_sub:
            continue
        S = per_sub[0] if len(per_sub) == 1 else sum(x[cols] for x in per_sub)
        S = S.copy()
        rr = rad[c].reindex(S.index)
        est_any = np.max([(S[f"R_ok{k}"] / S[f"n_ok{k}"].replace(0, np.nan)).fillna(0).values for k in K], axis=0)
        keep = (rr >= 1).values | (S.n_blk.values > 0) | (est_any >= 5)
        S = S[keep]; S["radar"] = rr[keep].values; S["link"] = c; S["yil"] = yr
        rows.append(S.reset_index().rename(columns={"index": "zaman", "time": "zaman"}))
    d.close()
    print(os.path.basename(f), len(rows), flush=True)

W = pd.concat(rows, ignore_index=True)
W = W[W.radar.notna()]
W.to_csv(os.path.join(out, "pencereler_standart.csv.gz"), index=False, compression="gzip")

def est(df, mode, k, u=1.0, mu=0.0):
    nok, nb = df[f"n_ok{k}"], df.n_blk
    Rok, Rlb = df[f"R_ok{k}"], df[f"R_lb{k}"]
    n = (nok + nb).replace(0, np.nan)
    if mode == "M0":
        return (Rok / nok.replace(0, np.nan)).fillna(0.0)
    if mode == "M1":
        return ((Rok + Rlb) / n).fillna(0.0)
    if mode == "M2a":
        return ((Rok + u * Rlb) / n).fillna(0.0)
    if mode == "M2b":
        return ((Rok + (Rlb + mu * nb).clip(lower=0)) / n).fillna(0.0)

rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else np.nan

def csi(e, r, T):
    h = ((e >= T) & (r >= T)).sum(); mi = ((e < T) & (r >= T)).sum(); fa = ((e >= T) & (r < T)).sum()
    return h / (h + mi + fa) if h + mi + fa else 0.0

tr = W[W.yil == 2021]; te = W[W.yil == 2022]
# eşik seçimi: 2021, M0, 5 mm/saat CSI
csi_tr = {THR[k]: float(csi(est(tr, "M0", k), tr.radar, 5.0)) for k in K}
kb = int(np.argmax([csi_tr[THR[k]] for k in K]))
trb = tr[(tr.n_blk > 0) & (tr.radar >= 1)]
grid_u = np.round(np.arange(0.2, 5.01, 0.1), 2); grid_mu = np.arange(-50, 101, 2.0)
u_best = float(grid_u[np.argmin([rm(est(trb, "M2a", kb, u=u), trb.radar) for u in grid_u])])
mu_best = float(grid_mu[np.argmin([rm(est(trb, "M2b", kb, mu=m), trb.radar) for m in grid_mu])])
M = ["M0", "M1", "M2a", "M2b"]

def metrics(df):
    o = {"n_pencere": int(len(df))}
    for m in M:
        e = est(df, m, kb, u_best, mu_best)
        o[f"{m}_RMSE"] = rm(e, df.radar); o[f"{m}_bias"] = float((e - df.radar).mean()) if len(df) else np.nan
    return o

def detect(df, T):
    o = {"esik_mm_saat": T, "olay_radar": int((df.radar >= T).sum())}
    for m in M:
        e = est(df, m, kb, u_best, mu_best)
        h = int(((e >= T) & (df.radar >= T)).sum()); mi = int(((e < T) & (df.radar >= T)).sum())
        fa = int(((e >= T) & (df.radar < T)).sum())
        o[m] = dict(isabet=h, kacirma=mi, yanlis_alarm=fa, POD=h / (h + mi) if h + mi else np.nan,
                    FAR=fa / (h + fa) if h + fa else np.nan, CSI=h / (h + mi + fa) if h + mi + fa else np.nan)
    return o

def peaks(df):
    resl = {m: [] for m in M}
    for lk, g in df.sort_values("zaman").groupby("link"):
        sid = (g.zaman.diff() > pd.Timedelta("3h")).cumsum()
        for _, s in g.groupby(sid):
            if s.n_blk.sum() == 0 or s.radar.max() < 10:
                continue
            for m in M:
                resl[m].append(float(est(s, m, kb, u_best, mu_best).max() - s.radar.max()))
    return {m: dict(n=len(v), medyan_tepe_hatasi=float(np.median(v)) if v else np.nan,
                    ortalama_mutlak=float(np.mean(np.abs(v))) if v else np.nan) for m, v in resl.items()}

def bootstrap_diff(df, a, b, n=1000, seed=0):
    # fırtına (link+3 saat) bloklarıyla bootstrap: RMSE(a) - RMSE(b)
    df = df.sort_values(["link", "zaman"]).copy()
    df["blok"] = (df.groupby("link").zaman.diff() > pd.Timedelta("3h")).cumsum().astype(str) + "_" + df.link
    ea = est(df, a, kb, u_best, mu_best).values; eb = est(df, b, kb, u_best, mu_best).values; r = df.radar.values
    codes, uniq = pd.factorize(df.blok)
    rng = np.random.default_rng(seed); d = []
    idx_by = [np.flatnonzero(codes == q) for q in range(len(uniq))]
    for _ in range(n):
        sel = np.concatenate([idx_by[q] for q in rng.integers(0, len(uniq), len(uniq))])
        d.append(np.sqrt(np.mean((ea[sel] - r[sel]) ** 2)) - np.sqrt(np.mean((eb[sel] - r[sel]) ** 2)))
    return dict(n_blok=len(uniq), fark_medyan=float(np.median(d)), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])

res = {"hat": "kayan std ıslak/kuru + baseline_constant + Schleiss WAA",
       "esik_secimi_2021_CSI5_M0": csi_tr, "secilen_esik_dB": THR[kb],
       "ogrenilen_2021": {"u": u_best, "mu": mu_best, "egitim_kesintili_pencere": int(len(trb))}}
for name, df in [("2021_egitim", tr), ("2022_test", te)]:
    kes = df[(df.n_blk > 0) & (df.radar >= 10)]
    res[name] = {"kesintili_ve_radar>=10": metrics(kes), "radar>=20_tum": metrics(df[df.radar >= 20]),
                 "radar>=1_tum": metrics(df[df.radar >= 1]),
                 "tespit_5": detect(df, 5.0), "tespit_20": detect(df, 20.0), "tespit_50": detect(df, 50.0),
                 "tepe_hatasi_kesintili_firtinalar": peaks(df)}
    if name == "2022_test" and len(kes):
        res[name]["bootstrap_RMSE_farki_kesintili"] = {"M2a-M0": bootstrap_diff(kes, "M2a", "M0"),
                                                       "M1-M0": bootstrap_diff(kes, "M1", "M0")}
# test yılında tüm eşikler (şeffaflık; seçim 2021'den)
res["2022_tum_esikler_M0"] = {THR[k]: {"CSI5": float(csi(est(te, "M0", k), te.radar, 5.0)),
                                       "CSI20": float(csi(est(te, "M0", k), te.radar, 20.0))} for k in K}

with open(os.path.join(out, "yontem_karsilastirma_standart.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
