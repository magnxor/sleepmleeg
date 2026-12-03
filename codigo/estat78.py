#!/usr/bin/env python3
"""Sleep-EDF-78: tabela final + estatística CNN+LSTM x RF+contexto e x SVM RBF+contexto.
(1) Wilcoxon (exato) e t pareado nas 10 dobras; (2) bootstrap por sujeito, 10.000 reamostragens, IC95%;
(3) média ± desvio entre sementes, se houver. Só lê arquivos produzidos pelas execuções."""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
R = Path(__file__).resolve().parent.parent / "resultados" / "sleepedf78"
CL = ["W", "N1", "N2", "N3", "REM"]; MET = ["acuracia", "f1_macro", "kappa"] + [f"f1_{c}" for c in CL]
def mets(y, p):
    f = f1_score(y, p, average=None, labels=CL)
    return {"acuracia": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro", labels=CL),
            "kappa": cohen_kappa_score(y, p), **{f"f1_{c}": float(v) for c, v in zip(CL, f)}}
# ---------- previsões ----------
base = None; preds = {}
for nome in ["RF_baseline", "RF_contexto_pm2", "SVM_RBF_baseline", "SVM_RBF_contexto_pm2", "SVM_linear_baseline", "SVM_linear_contexto_pm2"]:
    f = R / "classicos" / f"pred_{nome}.npz"
    if not f.exists(): continue
    z = np.load(f, allow_pickle=True)
    d = pd.DataFrame({"registro": z["registro"].astype(str), "idx": z["idx_epoca"], "suj": z["sujeito"], "y": z["y"].astype(str), nome: z["pred"].astype(str)})
    base = d if base is None else base.merge(d[["registro", "idx", nome]], on=["registro", "idx"], how="inner")
sementes = []
for f in sorted(glob.glob(str(R / "kaggle" / "*" / "seed*" / "predicoes_oof.npz"))):
    s = int(Path(f).parent.name[4:]); z = np.load(f, allow_pickle=True)
    assert z["ok_lstm"].all() and (z["pred_cnn"] >= 0).all() and (z["pred_lstm"] >= 0).all(), f
    d = pd.DataFrame({"registro": z["registro"].astype(str), "idx": z["idx_epoca"], "y_nn": np.array(CL)[z["y"]],
                      f"CNN_s{s}": np.array(CL)[z["pred_cnn"]], f"CNN+LSTM_s{s}": np.array(CL)[z["pred_lstm"]]})
    n0 = len(base); base = base.merge(d, on=["registro", "idx"], how="inner"); assert len(base) == n0 and (base.y == base.y_nn).all()
    base = base.drop(columns="y_nn"); sementes.append(s)
FOLDS = {int(k): v for k, v in json.loads((R.parent.parent / "kaggle_dataset78" / "folds78.json").read_text()).items()}
fold_de = {s: k for k, v in FOLDS.items() for s in v}; base["fold"] = base.suj.map(fold_de)
modelos = [c for c in base.columns if c not in ("registro", "idx", "suj", "y", "fold")]
# ---------- tabela global e por dobra ----------
linhas, pdob = [], []
for m in modelos:
    g = mets(base.y, base[m]); por = [mets(dd.y, dd[m]) for _, dd in base.groupby("fold")]
    for k, pm in enumerate(por): pdob.append({"modelo": m, "fold": k, **pm})
    linhas.append({"modelo": m, **{k: round(v, 4) for k, v in g.items()},
                   **{f"{k}_dobras": f"{np.mean([p[k] for p in por]):.4f} ± {np.std([p[k] for p in por]):.4f}" for k in MET}})
tab = pd.DataFrame(linhas); tab.to_csv(R / "tabela_modelos_sleepedf78.csv", index=False)
pdob = pd.DataFrame(pdob); pdob.to_csv(R / "metricas_por_dobra_todos.csv", index=False, float_format="%.4f")
out = {"n_epocas_pareadas": int(len(base)), "n_sujeitos": int(base.suj.nunique()), "sementes": sementes}
# ---------- sementes ----------
if sementes:
    for fam in ("CNN", "CNN+LSTM"):
        vals = pd.DataFrame([mets(base.y, base[f"{fam}_s{s}"]) for s in sementes])
        out[f"sementes_{fam}"] = {"n": len(sementes), **{k: {"media": float(vals[k].mean()), "dp": float(vals[k].std(ddof=1)) if len(vals) > 1 else None,
                                  "valores": vals[k].round(4).tolist()} for k in MET}}
# ---------- testes ----------
cod = {c: i for i, c in enumerate(CL)}; y = base.y.map(cod).to_numpy(); suj = base.suj.to_numpy(); sujs = np.unique(suj)
def cm(yy, pp): return np.bincount(yy * 5 + pp, minlength=25).reshape(5, 5)
def mcm(c):
    n = c.sum(); tp = np.diag(c); po = tp.sum() / n; pe = (c.sum(0) * c.sum(1)).sum() / n**2
    f1 = 2 * tp / np.maximum(c.sum(0) + c.sum(1), 1); return {"acuracia": po, "f1_macro": f1.mean(), "kappa": (po - pe) / (1 - pe), "f1_N1": f1[1]}
def compara(a, b, B=10000):
    r = {"por_dobra": {}, "bootstrap_sujeito": {"B": B, "semente": 42}}
    for m in ("acuracia", "f1_macro", "kappa", "f1_N1"):
        A = pdob[pdob.modelo == a].sort_values("fold")[m].to_numpy(); Bv = pdob[pdob.modelo == b].sort_values("fold")[m].to_numpy()
        dif = A - Bv; w = stats.wilcoxon(A, Bv, method="exact"); t = stats.ttest_rel(A, Bv)
        r["por_dobra"][m] = {"media_dif": float(dif.mean()), "dp_dif": float(dif.std(ddof=1)), "dobras_a_maior": int((dif > 0).sum()),
                             "wilcoxon_W": float(w.statistic), "wilcoxon_p": float(w.pvalue), "t": float(t.statistic), "t_p": float(t.pvalue),
                             "diferencas": dif.round(4).tolist()}
    pa = base[a].map(cod).to_numpy(); pb = base[b].map(cod).to_numpy()
    CA = {s: cm(y[suj == s], pa[suj == s]) for s in sujs}; CB = {s: cm(y[suj == s], pb[suj == s]) for s in sujs}
    obs_a, obs_b = mcm(sum(CA.values())), mcm(sum(CB.values()))
    assert abs(obs_a["f1_macro"] - f1_score(base.y, base[a], average="macro", labels=CL)) < 1e-12
    rng = np.random.default_rng(42); bs = {m: np.empty(B) for m in obs_a}
    SA = np.stack([CA[s] for s in sujs]); SB = np.stack([CB[s] for s in sujs])
    for i in range(B):
        am = rng.integers(0, len(sujs), len(sujs)); ma, mb = mcm(SA[am].sum(0)), mcm(SB[am].sum(0))
        for m in bs: bs[m][i] = ma[m] - mb[m]
    for m in bs:
        lo, hi = np.percentile(bs[m], [2.5, 97.5])
        r["bootstrap_sujeito"][m] = {"dif_observada": float(obs_a[m] - obs_b[m]), "ic95": [float(lo), float(hi)], "frac_maior_que_0": float((bs[m] > 0).mean())}
    return r
alvo = [m for m in modelos if m.startswith("CNN+LSTM_s")]
for a in alvo:
    for b in ("RF_contexto_pm2", "SVM_RBF_contexto_pm2"):
        if b in modelos: out[f"{a}_vs_{b}"] = compara(a, b)
# contagens
cont = base.y.value_counts().reindex(CL); out["epocas_por_classe"] = {c: int(cont[c]) for c in CL}
# matrizes de confusão
for m in modelos:
    pd.DataFrame(cm(y, base[m].map(cod).to_numpy()), index=[f"real_{c}" for c in CL], columns=[f"prev_{c}" for c in CL]).to_csv(R / f"matriz_confusao_{m}.csv")
(R / "estatistica_sleepedf78.json").write_text(json.dumps(out, indent=1, default=float))
print(tab.to_string(index=False)); print(json.dumps(out, indent=1, default=float)[:6000])
