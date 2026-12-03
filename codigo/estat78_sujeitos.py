#!/usr/bin/env python3
"""Sleep-EDF-78: contagem de sujeitos em que a CNN+LSTM (semente 42) foi melhor que RF+contexto e SVM RBF+contexto.
Métricas calculadas por sujeito (todas as noites do sujeito juntas), a partir das previsões fora da dobra.
Também roda Wilcoxon pareado nos 78 sujeitos (complementar). Só lê arquivos produzidos pelas execuções."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
R = Path(__file__).resolve().parent.parent / "resultados" / "sleepedf78"
CL = ["W", "N1", "N2", "N3", "REM"]
def carrega_cls(nome):
    z = np.load(R / "classicos" / f"pred_{nome}.npz", allow_pickle=True)
    return pd.DataFrame({"registro": z["registro"].astype(str), "idx": z["idx_epoca"], "suj": z["sujeito"], "y": z["y"].astype(str), nome: z["pred"].astype(str)})
b = carrega_cls("RF_contexto_pm2").merge(carrega_cls("SVM_RBF_contexto_pm2")[["registro", "idx", "SVM_RBF_contexto_pm2"]], on=["registro", "idx"])
z = np.load(R / "kaggle" / "seed42" / "seed42" / "predicoes_oof.npz", allow_pickle=True)
nn = pd.DataFrame({"registro": z["registro"].astype(str), "idx": z["idx_epoca"], "y_nn": np.array(CL)[z["y"]], "CNN+LSTM_s42": np.array(CL)[z["pred_lstm"]]})
n0 = len(b); b = b.merge(nn, on=["registro", "idx"]); assert len(b) == n0 == 195462 and (b.y == b.y_nn).all()
def m(y, p): return {"acuracia": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro", labels=CL, zero_division=0),
                     "kappa": cohen_kappa_score(y, p), "f1_N1": f1_score(y, p, labels=["N1"], average=None, zero_division=0)[0]}
linhas = []
for s, d in b.groupby("suj"):
    for mod in ("CNN+LSTM_s42", "RF_contexto_pm2", "SVM_RBF_contexto_pm2"):
        linhas.append({"sujeito": int(s), "modelo": mod, "n_epocas": len(d), "n_N1": int((d.y == "N1").sum()), **m(d.y, d[mod])})
ps = pd.DataFrame(linhas); ps.to_csv(R / "metricas_por_sujeito_78.csv", index=False, float_format="%.4f")
out = {"n_sujeitos": int(ps.sujeito.nunique())}
for ref in ("RF_contexto_pm2", "SVM_RBF_contexto_pm2"):
    out[ref] = {}
    for k in ("acuracia", "f1_macro", "kappa", "f1_N1"):
        a = ps[ps.modelo == "CNN+LSTM_s42"].sort_values("sujeito")[k].to_numpy(); r = ps[ps.modelo == ref].sort_values("sujeito")[k].to_numpy()
        dif = a - r; w = stats.wilcoxon(a, r)
        out[ref][k] = {"sujeitos_rede_melhor": int((dif > 0).sum()), "empates": int((dif == 0).sum()), "sujeitos_rede_pior": int((dif < 0).sum()),
                       "mediana_dif": float(np.median(dif)), "wilcoxon_78_p": float(w.pvalue)}
(R / "sujeitos_sleepedf78.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
