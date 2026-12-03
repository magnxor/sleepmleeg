#!/usr/bin/env python3
"""Tabela comparativa final RF x SVM x CNN x CNN+LSTM, só com números executados."""
import json
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent / "resultados" / "semana2"
glob = json.load(open(R / "conferencia_globais_RF_SVM.json"))
pf = pd.read_csv(R / "metricas_por_dobra_RF_SVM.csv")
kg = R / "kaggle" / "resultados_semana2"
pfn = pd.read_csv(kg / "metricas_por_dobra_cnn_lstm.csv")
rn = json.load(open(kg / "resultados_cnn_lstm.json"))
def ms(s): return f"{s.mean():.4f} ± {s.std(ddof=0):.4f}"
rot = {"RF_baseline": ("RF", "sem contexto (features da época)"),
       "RF_contexto_pm2": ("RF", "contexto ±2 épocas"),
       "SVM_RBF_baseline": ("SVM RBF", "sem contexto"),
       "SVM_RBF_contexto_pm2": ("SVM RBF", "contexto ±2 épocas"),
       "CNN_epoca": ("CNN", "sinal bruto, 1 época"),
       "LSTM_seq_cnn": ("CNN+LSTM", "sequência de 15 épocas")}
linhas = []
for k, (fam, var) in rot.items():
    if k in glob:
        g = glob[k]; d = pf[pf.modelo == k]; col = "f1_N1"
    else:
        m = next(r for r in rn["resultados"] if r["modelo"] == k)
        g = {"acuracia": m["acuracia"], "f1_macro": m["f1_macro"], "kappa": m["kappa"], "f1_N1": m["f1_por_classe"]["N1"]}
        d = pfn[pfn.modelo == k]; col = "f1_N1"
    linhas.append({"familia": fam, "variante": var, "id": k,
                   "acuracia": round(g["acuracia"], 4), "f1_macro": round(g["f1_macro"], 4),
                   "kappa": round(g["kappa"], 4), "f1_N1": round(g["f1_N1"], 4),
                   "acuracia_dobras": ms(d["acuracia"]), "f1_macro_dobras": ms(d["f1_macro"]),
                   "kappa_dobras": ms(d["kappa"]), "f1_N1_dobras": ms(d[col])})
t = pd.DataFrame(linhas)
t.to_csv(R / "tabela_comparativa_4_modelos.csv", index=False)
t.to_csv(R / "kaggle" / "tabela_comparativa_4_modelos.csv", index=False)
print(t.to_string(index=False))
