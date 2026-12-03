#!/usr/bin/env python3
"""RF e SVM na Sleep-EDF-78, MESMOS hiperparâmetros da Semana 1/2, GroupKFold(10) fixo em folds78.json.
Uso: python classicos78.py RF_baseline RF_contexto_pm2 SVM_RBF_contexto_pm2 ..."""
import json, sys, time, platform
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_semana1 import adicionar_contexto, CLASSES, SEED
from pipeline_semana2_svm import fazer_clf
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / "resultados" / "sleepedf78" / "classicos"; OUT.mkdir(parents=True, exist_ok=True)
FOLDS = {int(k): v for k, v in json.loads((RAIZ / "kaggle_dataset78" / "folds78.json").read_text()).items()}
df = pd.read_csv(RAIZ / "dados" / "features78.csv.gz")
cols = [c for c in df.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
assert len(cols) == 19

def rf(): return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
def svm(t): return Pipeline([("s", StandardScaler()), ("c", fazer_clf(t))])
MODELOS = {"RF_baseline": (False, rf), "RF_contexto_pm2": (True, rf),
           "SVM_RBF_contexto_pm2": (True, lambda: svm("rbf")), "SVM_RBF_baseline": (False, lambda: svm("rbf")),
           "SVM_linear_contexto_pm2": (True, lambda: svm("linear")), "SVM_linear_baseline": (False, lambda: svm("linear"))}

def mets(y, p):
    f = f1_score(y, p, average=None, labels=CLASSES)
    return {"acuracia": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro", labels=CLASSES),
            "kappa": cohen_kappa_score(y, p), **{f"f1_{c}": float(v) for c, v in zip(CLASSES, f)}}

def uma_dobra(X, y, g, k, mk):
    te = np.isin(g, FOLDS[k]); t = time.time()
    m = mk().fit(X[~te], y[~te]); return k, te, m.predict(X[te]), time.time() - t

for nome in sys.argv[1:]:
    ctx, mk = MODELOS[nome]
    d = adicionar_contexto(df, cols, k=2) if ctx else df
    c = [x for x in d.columns if x not in ("rotulo", "sujeito", "registro", "idx_epoca")]
    X, y, g = d[c].to_numpy(), d["rotulo"].to_numpy(), d["sujeito"].to_numpy()
    t0 = time.time(); pred = np.empty_like(y)
    nj = 1 if nome.startswith("RF") else int(__import__("os").environ.get("NJ", "5"))
    res = Parallel(n_jobs=nj, verbose=10)(delayed(uma_dobra)(X, y, g, k, mk) for k in range(10))
    linhas = []
    for k, te, p, dt in sorted(res, key=lambda r: r[0]):
        pred[te] = p
        linhas.append({"modelo": nome, "fold": k, "sujeitos_teste": FOLDS[k], "n_epocas_teste": int(te.sum()), "tempo_s": dt, **mets(y[te], p)})
    glob = {"modelo": nome, "n_features": len(c), "tempo_total_s": time.time() - t0, **mets(y, pred),
            "matriz_confusao": confusion_matrix(y, pred, labels=CLASSES).tolist(),
            "ambiente": {"python": platform.python_version(), "sklearn": sklearn.__version__, "cpu": "box 8 vCPU"}}
    pd.DataFrame(linhas).to_csv(OUT / f"por_dobra_{nome}.csv", index=False, float_format="%.4f")
    (OUT / f"global_{nome}.json").write_text(json.dumps(glob, indent=1, default=float))
    np.savez(OUT / f"pred_{nome}.npz", registro=d["registro"].to_numpy(), idx_epoca=d["idx_epoca"].to_numpy(),
             sujeito=g, y=y, pred=pred)
    print(nome, {k: round(v, 4) for k, v in glob.items() if isinstance(v, float)}, flush=True)
