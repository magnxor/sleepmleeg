#!/usr/bin/env python3
"""Média, desvio padrão, mediana e quartis das métricas calculadas por sujeito (cada sujeito pesa igual), ao lado das métricas globais
(todas as épocas juntas). Usa os CSV por sujeito já gerados. Saída: resultados/v36/resumo_por_sujeito.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent.parent
d20 = pd.read_csv(R / "resultados/estatistica/metricas_por_sujeito.csv")
d78 = pd.read_csv(R / "resultados/sleepedf78/metricas_por_sujeito_78.csv")
out = {}
for nome, d in (("Sleep-EDF-20", d20), ("Sleep-EDF-78", d78)):
    out[nome] = {}
    for mod, g in d.groupby("modelo"):
        out[nome][mod] = {"n_sujeitos": int(len(g))}
        for m in ("acuracia", "f1_macro", "kappa", "f1_N1"):
            v = g[m].to_numpy(); q1, q3 = np.percentile(v, [25, 75])
            out[nome][mod][m] = {"media": float(v.mean()), "dp": float(v.std(ddof=1)), "mediana": float(np.median(v)), "q1": float(q1), "q3": float(q3)}
    mods = list(out[nome])
    print("==", nome)
    for mod in mods:
        s = out[nome][mod]; print(f"{mod:22s} n={s['n_sujeitos']}", "  ".join(f"{m}: {s[m]['media']:.3f}±{s[m]['dp']:.3f} (med {s[m]['mediana']:.3f})" for m in ("acuracia", "f1_macro", "kappa", "f1_N1")))
(R / "resultados/v36").mkdir(exist_ok=True); json.dump(out, open(R / "resultados/v36/resumo_por_sujeito.json", "w"), indent=1)
