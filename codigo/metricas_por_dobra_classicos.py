#!/usr/bin/env python3
"""Reexecuta RF (Semana 1) e SVM (Semana 2) com os mesmos parâmetros e dobras para
obter F1 do N1 POR DOBRA (não salvo antes). Confere se as métricas globais batem
com as já publicadas (prova de reprodutibilidade)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_semana1 import adicionar_contexto, CLASSES, SEED
from pipeline_semana2_svm import FOLDS_TESTE, fazer_clf
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

RAIZ = Path(__file__).resolve().parent.parent
df = pd.read_csv(RAIZ / "dados" / "features_semana1.csv.gz")
cols = [c for c in df.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
dfc = adicionar_contexto(df, cols, k=2)
cols_c = [c for c in dfc.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]

def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED)

modelos = [("RF_baseline", df, cols, rf), ("RF_contexto_pm2", dfc, cols_c, rf),
           ("SVM_RBF_baseline", df, cols, lambda: Pipeline([("s", StandardScaler()), ("c", fazer_clf("rbf"))])),
           ("SVM_RBF_contexto_pm2", dfc, cols_c, lambda: Pipeline([("s", StandardScaler()), ("c", fazer_clf("rbf"))]))]
linhas, globais = [], {}
for nome, d, c, mk in modelos:
    X, y, g = d[c].to_numpy(), d["rotulo"].to_numpy(), d["sujeito"].to_numpy()
    pred = np.empty_like(y)
    for k, ss in FOLDS_TESTE.items():
        te = np.isin(g, ss); tr = ~te
        m = mk().fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
        f1c = f1_score(y[te], pred[te], average=None, labels=CLASSES)
        linhas.append({"modelo": nome, "fold": k, "acuracia": accuracy_score(y[te], pred[te]),
                       "f1_macro": f1_score(y[te], pred[te], average="macro", labels=CLASSES),
                       "kappa": cohen_kappa_score(y[te], pred[te]), **{f"f1_{cl}": v for cl, v in zip(CLASSES, f1c)}})
    globais[nome] = {"acuracia": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro", labels=CLASSES),
                     "kappa": cohen_kappa_score(y, pred), "f1_N1": f1_score(y, pred, average=None, labels=CLASSES)[1]}
    print(nome, {k: round(v, 4) for k, v in globais[nome].items()}, flush=True)
out = RAIZ / "resultados" / "semana2" / "metricas_por_dobra_RF_SVM.csv"
pd.DataFrame(linhas).to_csv(out, index=False, float_format="%.4f")
json.dump(globais, open(RAIZ / "resultados" / "semana2" / "conferencia_globais_RF_SVM.json", "w"), indent=2, default=float)
print("salvo", out)
