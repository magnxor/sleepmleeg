#!/usr/bin/env python3
"""CNN+LSTM x RF + contexto ±2: (1) testes pareados entre as 5 dobras; (2) bootstrap por sujeito (IC95%)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
RAIZ = Path(__file__).resolve().parent.parent; S = RAIZ / "resultados/estatistica"
CL = ["W", "N1", "N2", "N3", "REM"]
rf = np.load(S / "predicoes_RF_contexto_pm2.npz"); nn_ = np.load(S / "predicoes_redes_cpu.npz")
a = pd.DataFrame({"registro": rf["registro"], "idx": rf["idx_epoca"], "suj": rf["sujeito"], "y": rf["y"], "rf": rf["pred"]})
b = pd.DataFrame({"registro": nn_["registro"], "idx": nn_["idx_epoca"], "y2": nn_["y"], "lstm": nn_["lstm"], "cnn": nn_["cnn"]})
d = a.merge(b, on=["registro", "idx"], how="inner")
assert len(d) == len(a) == len(b) == 42307 and (d.y == d.y2).all()

def mets(y, p):
    return {"acuracia": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro", labels=CL),
            "kappa": cohen_kappa_score(y, p), "f1_N1": f1_score(y, p, average=None, labels=CL)[1]}
out = {"n_epocas_pareadas": len(d)}
# (1) por dobra (usando as métricas por dobra já publicadas)
fr = pd.read_csv(RAIZ / "resultados/semana2/metricas_por_dobra_RF_SVM.csv"); fr = fr[fr.modelo == "RF_contexto_pm2"].sort_values("fold")
fl = pd.read_csv(RAIZ / "resultados/semana2/kaggle/resultados_semana2/metricas_por_dobra_cnn_lstm.csv"); fl = fl[fl.modelo == "LSTM_seq_cnn"].sort_values("fold")
out["por_dobra"] = {}
for m in ("acuracia", "f1_macro", "kappa", "f1_N1"):
    dif = fl[m].to_numpy() - fr[m].to_numpy()
    w = stats.wilcoxon(fl[m].to_numpy(), fr[m].to_numpy(), alternative="two-sided", method="exact")
    t = stats.ttest_rel(fl[m].to_numpy(), fr[m].to_numpy())
    out["por_dobra"][m] = {"diferencas": dif.round(4).tolist(), "media_dif": float(dif.mean()), "dobras_lstm_maior": int((dif > 0).sum()),
                           "wilcoxon_p": float(w.pvalue), "t_pareado": float(t.statistic), "t_p": float(t.pvalue)}
# (1b) mesmo teste por dobra contra o SVM RBF com contexto (segundo melhor em F1-macro)
fs = pd.read_csv(RAIZ / "resultados/semana2/metricas_por_dobra_RF_SVM.csv"); fs = fs[fs.modelo == "SVM_RBF_contexto_pm2"].sort_values("fold")
out["por_dobra_vs_SVM_RBF_ctx"] = {}
for m in ("acuracia", "f1_macro", "kappa", "f1_N1"):
    dif = fl[m].to_numpy() - fs[m].to_numpy()
    out["por_dobra_vs_SVM_RBF_ctx"][m] = {"diferencas": dif.round(4).tolist(), "media_dif": float(dif.mean()), "dobras_lstm_maior": int((dif > 0).sum()),
        "wilcoxon_p": float(stats.wilcoxon(fl[m].to_numpy(), fs[m].to_numpy(), method="exact").pvalue),
        "t_p": float(stats.ttest_rel(fl[m].to_numpy(), fs[m].to_numpy()).pvalue)}
# (2) bootstrap por sujeito: matrizes de confusão por sujeito somadas (rápido e idêntico ao recálculo global)
cod = {c: i for i, c in enumerate(CL)}
def mc(yy, pp):
    return np.bincount(np.vectorize(cod.get)(yy) * 5 + np.vectorize(cod.get)(pp), minlength=25).reshape(5, 5)
def mets_cm(c):
    n = c.sum(); tp = np.diag(c); po = tp.sum() / n; pe = (c.sum(0) * c.sum(1)).sum() / n**2
    f1 = np.where(c.sum(0) + c.sum(1) > 0, 2 * tp / np.maximum(c.sum(0) + c.sum(1), 1), 0)
    return {"acuracia": po, "f1_macro": f1.mean(), "kappa": (po - pe) / (1 - pe), "f1_N1": f1[1]}
rng = np.random.default_rng(42); sujs = np.unique(d.suj); grupos = {s: np.where(d.suj.to_numpy() == s)[0] for s in sujs}
y, prf, pl = d.y.to_numpy(), d.rf.to_numpy(), d.lstm.to_numpy()
obs = {m: mets(y, pl)[m] - mets(y, prf)[m] for m in ("acuracia", "f1_macro", "kappa", "f1_N1")}
B = 10000; bs = {m: [] for m in obs}
CL_ = {s: mc(y[grupos[s]], pl[grupos[s]]) for s in sujs}; CR_ = {s: mc(y[grupos[s]], prf[grupos[s]]) for s in sujs}
chk = mets_cm(sum(CL_.values())); assert abs(chk["f1_macro"] - mets(y, pl)["f1_macro"]) < 1e-12
for _ in range(B):
    am = rng.choice(sujs, len(sujs), replace=True)
    ma, mb = mets_cm(sum(CL_[s] for s in am)), mets_cm(sum(CR_[s] for s in am))
    for m in obs: bs[m].append(ma[m] - mb[m])
out["bootstrap_sujeito"] = {"B": B, "semente": 42}
for m in obs:
    v = np.array(bs[m]); lo, hi = np.percentile(v, [2.5, 97.5])
    out["bootstrap_sujeito"][m] = {"dif_observada": float(obs[m]), "ic95": [float(lo), float(hi)],
                                   "frac_bootstrap_maior_que_0": float((v > 0).mean())}
np.savez(S / "bootstrap_diferencas.npz", **{m: np.array(v) for m, v in bs.items()})
# métricas por sujeito (para figura)
ps = []
for s in sujs:
    g = grupos[s]
    for nome, p in (("RF + contexto", prf), ("CNN+LSTM", pl)):
        ps.append({"sujeito": int(s), "modelo": nome, **mets(y[g], p[g])})
pd.DataFrame(ps).to_csv(S / "metricas_por_sujeito.csv", index=False)
json.dump(out, open(S / "teste_estatistico.json", "w"), indent=1)
print(json.dumps(out, indent=1))
