#!/usr/bin/env python3
"""Refaz o RF + contexto ±2 (mesmos parâmetros e dobras) e salva a previsão de cada época,
para o teste estatístico por sujeito. Confere se as métricas globais batem com as publicadas."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_semana1 import adicionar_contexto, CLASSES, SEED
from pipeline_semana2_svm import FOLDS_TESTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
RAIZ = Path(__file__).resolve().parent.parent
df = pd.read_csv(RAIZ / "dados" / "features_semana1.csv.gz")
cols = [c for c in df.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
dfc = adicionar_contexto(df, cols, k=2)
cc = [c for c in dfc.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
X, y, g = dfc[cc].to_numpy(), dfc["rotulo"].to_numpy(), dfc["sujeito"].to_numpy()
pred = np.empty_like(y)
for k, ss in FOLDS_TESTE.items():
    te = np.isin(g, ss)
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=SEED).fit(X[~te], y[~te])
    pred[te] = m.predict(X[te])
glob = {"acuracia": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro", labels=CLASSES),
        "kappa": cohen_kappa_score(y, pred)}
print(json.dumps(glob))
saida = RAIZ / "resultados" / "estatistica" / "predicoes_RF_contexto_pm2.npz"
np.savez_compressed(saida, registro=dfc["registro"].to_numpy().astype(str), idx_epoca=dfc["idx_epoca"].to_numpy(),
                    sujeito=g, y=y.astype(str), pred=pred.astype(str))
print("salvo", saida)
