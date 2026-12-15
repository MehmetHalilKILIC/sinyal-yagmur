"""
Test 5: Komşu link doğrulaması (radarsız, sızıntısız). Bir linkin >=T alarmı,
D km içindeki en az n başka linkte aynı pencerede tahmin >= t_k ise kabul edilir.
D, t_k, n yalnızca 2021'de seçilir; 2022'de test edilir. Tamlık kuralı (>=%60) önceden uygulanır.
Kullanım: python -I komsu_dogrulama.py <cml_nc> <sonuc>
"""
import sys, glob, os, json, itertools
import numpy as np, pandas as pd, xarray as xr
cml_dir, out = sys.argv[1:3]
co = {}
for f in sorted(glob.glob(os.path.join(cml_dir, "CML_*.nc"))):
    d = xr.open_dataset(f)
    for i, c in enumerate(d["cml_id"].values):
        c = str(c)
        if c not in co:
            co[c] = ((float(d.site_0_lat[i]) + float(d.site_1_lat[i])) / 2, (float(d.site_0_lon[i]) + float(d.site_1_lon[i])) / 2)
    d.close()
ids = sorted(co); P = np.array([co[c] for c in ids])
lat = np.radians(P[:, 0]); lon = np.radians(P[:, 1])
dl = lat[:, None] - lat[None, :]; do = lon[:, None] - lon[None, :]
a = np.sin(dl / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(do / 2) ** 2
Dkm = pd.DataFrame(6371 * 2 * np.arcsin(np.sqrt(a)), index=ids, columns=ids)

W = pd.read_csv(os.path.join(out, "pencereler_standart.csv.gz"), dtype={"link": str}, parse_dates=["zaman"]); k = 3
W["e"] = (W[f"R_ok{k}"] / W[f"n_ok{k}"].replace(0, np.nan)).fillna(0)
nsub = (W[W.yil == 2021].groupby("link")[f"n_ok{k}"].max() / 15).round().clip(lower=1)
W["tam"] = W[f"n_ok{k}"] / (15 * W.link.map(nsub).fillna(2))
W.loc[W.tam < 0.6, "e"] = 0.0
E = W.pivot_table(index="zaman", columns="link", values="e", aggfunc="first")  # pencere yoksa NaN

def score(df, T=20.0):
    h = int(((df.e2 >= T) & (df.radar >= T)).sum()); f = int(((df.e2 >= T) & (df.radar < T)).sum())
    mi = int(((df.e2 < T) & (df.radar >= T)).sum())
    return dict(POD=h / (h + mi) if h + mi else np.nan, FAR=f / (h + f) if h + f else np.nan,
                CSI=h / (h + mi + f) if h + mi + f else np.nan, isabet=h, yanlis=f, kacirma=mi)

def apply(df, D, tk, n):
    cand = df[df.e >= 5].copy()
    ok = []
    for r in cand.itertuples(index=False):
        if r.link not in Dkm.index or r.zaman not in E.index:
            ok.append(False); continue
        nb = Dkm.columns[(Dkm.loc[r.link] <= D) & (Dkm.columns != r.link)]
        nb = [x for x in nb if x in E.columns]
        v = E.loc[r.zaman, nb] if nb else pd.Series(dtype=float)
        ok.append(int((v >= tk).sum()) >= n)
    df = df.copy(); df["e2"] = df.e
    df.loc[cand.index[~np.array(ok, bool)], "e2"] = 0.0
    return df

tr = W[W.yil == 2021]; te = W[W.yil == 2022]
base_tr = tr.assign(e2=tr.e); base_te = te.assign(e2=te.e)
res = {"temel_2021": score(base_tr), "temel_2022": score(base_te), "arama_2021": []}
best = None
for D, tk, n in itertools.product([5, 10, 15, 25], [0.5, 2.0, 5.0], [1, 2]):
    s = score(apply(tr, D, tk, n)); s.update(D_km=D, t_k=tk, n=n); res["arama_2021"].append(s)
    print(s, flush=True)
    if best is None or s["CSI"] > best["CSI"]:
        best = s
res["secilen_2021"] = best
res["test_2022"] = score(apply(te, best["D_km"], best["t_k"], best["n"]))
res["test_2022_5mm"] = score(apply(te, best["D_km"], best["t_k"], best["n"]).assign(), 5.0)
res["temel_2022_5mm"] = score(base_te, 5.0)
json.dump(res, open(os.path.join(out, "test5_komsu_dogrulama.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "arama_2021"}, indent=1, default=float))
