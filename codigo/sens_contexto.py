#!/usr/bin/env python3
"""Análise de sensibilidade ao contexto: RF e SVM com características das épocas vizinhas de ±K (padrão K=7,
ou seja, janela de 15 épocas, igual à da BiLSTM). Mesmos hiperparâmetros e mesmas dobras dos modelos com ±2.
Uso: python sens_contexto.py BASE K MODELO [MODELO ...]
  BASE   = 20 (Sleep-EDF-20, GroupKFold(5)) ou 78 (Sleep-EDF-78, dobras de kaggle_dataset78/folds78.json)
  MODELO = RF | SVM_RBF | SVM_linear
Saídas em resultados/sensibilidade_contexto/: global_*.json, por_dobra_*.csv, pred_*.npz"""
import json, sys, time, platform
from pathlib import Path
import numpy as np, pandas as pd, sklearn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_semana1 import adicionar_contexto, CLASSES, SEED
from pipeline_semana2_svm import fazer_clf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / "resultados" / "sensibilidade_contexto"; OUT.mkdir(parents=True, exist_ok=True)
base, K, modelos = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
META = ("rotulo", "sujeito", "registro", "idx_epoca")
df = pd.read_csv(RAIZ / "dados" / ("features_semana1.csv.gz" if base == "20" else "features78.csv.gz"))
cols = [c for c in df.columns if c not in META]; assert len(cols) == 19
d = adicionar_contexto(df, cols, k=K)
c = [x for x in d.columns if x not in META]
X, y, g = d[c].to_numpy(dtype=np.float32), d["rotulo"].to_numpy(), d["sujeito"].to_numpy()
if base == "20":
    dobras = [(k, set(g[te])) for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, g))]
else:
    F = json.loads((RAIZ / "kaggle_dataset78" / "folds78.json").read_text())
    dobras = [(int(k), set(v)) for k, v in sorted(F.items(), key=lambda kv: int(kv[0]))]
MK = {"RF": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=SEED),
      "SVM_RBF": lambda: Pipeline([("s", StandardScaler()), ("c", fazer_clf("rbf"))]),
      "SVM_linear": lambda: Pipeline([("s", StandardScaler()), ("c", fazer_clf("linear"))])}

def mets(y, p):
    f = f1_score(y, p, average=None, labels=CLASSES)
    return {"acuracia": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro", labels=CLASSES),
            "kappa": cohen_kappa_score(y, p), **{f"f1_{k}": float(v) for k, v in zip(CLASSES, f)}}

for nome in modelos:
    t0 = time.time(); pred = np.empty_like(y); linhas = []
    for k, suj in dobras:
        te = np.isin(g, list(suj)); assert not (set(g[~te]) & suj)
        t = time.time(); m = MK[nome]().fit(X[~te], y[~te]); pred[te] = m.predict(X[te])
        linhas.append({"modelo": f"{nome}_ctx{K}", "base": base, "fold": k, "n_epocas_teste": int(te.sum()),
                       "tempo_s": time.time() - t, **mets(y[te], pred[te])})
        print(nome, "dobra", k, round(time.time() - t, 1), "s", flush=True)
    tag = f"{nome}_ctx{K}_base{base}"
    glob = {"modelo": tag, "n_features": len(c), "tempo_total_s": time.time() - t0, **mets(y, pred),
            "matriz_confusao": confusion_matrix(y, pred, labels=CLASSES).tolist(),
            "ambiente": {"python": platform.python_version(), "sklearn": sklearn.__version__}}
    pd.DataFrame(linhas).to_csv(OUT / f"por_dobra_{tag}.csv", index=False, float_format="%.4f")
    (OUT / f"global_{tag}.json").write_text(json.dumps(glob, indent=1, default=float))
    np.savez(OUT / f"pred_{tag}.npz", registro=d["registro"].to_numpy(), idx_epoca=d["idx_epoca"].to_numpy(),
             sujeito=g, y=y, pred=pred)
    print(tag, {k: round(v, 4) for k, v in glob.items() if isinstance(v, float)}, flush=True)
