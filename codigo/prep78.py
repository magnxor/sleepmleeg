#!/usr/bin/env python3
"""Sleep-EDF-78 (Sleep Cassette completo): MESMO pré-processamento do experimento de 20 sujeitos.
Usa carregar_epocas() e features() de pipeline_semana1.py sem nenhuma alteração.
Saídas: dados/features78.csv.gz, kaggle_dataset78/epocas_brutas_78.npz, kaggle_dataset78/folds78.json"""
import json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_semana1 import carregar_epocas, features, sujeito_de, CLASSES
from sklearn.model_selection import GroupKFold
RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"; KD = RAIZ / "kaggle_dataset78"; OUT = RAIZ / "resultados" / "sleepedf78"
OUT.mkdir(parents=True, exist_ok=True)

def um(par):
    psg, hyp = par
    X, y, sf = carregar_epocas(psg, hyp)          # X em µV, float64 (como na Semana 1)
    F = features(X, sf)
    F["rotulo"] = y; F["sujeito"] = sujeito_de(psg); F["registro"] = Path(psg).name[:7]
    F["idx_epoca"] = np.arange(len(y))
    return X.astype(np.float32), y, F, sf, Path(psg).name

if __name__ == "__main__":
    t0 = time.time()
    pares = sorted(json.loads((DADOS / "arquivos_baixados_78.json").read_text()), key=lambda p: Path(p[0]).name)
    print(len(pares), "noites", flush=True)
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(um, pares))
    sfs = {r[3] for r in res}; assert sfs == {100.0}, sfs
    X = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res])
    df = pd.concat([r[2] for r in res], ignore_index=True)
    assert len(df) == len(X) == len(y)
    df.to_csv(DADOS / "features78.csv.gz", index=False)
    g = df["sujeito"].to_numpy()
    folds = {}
    for k, (tr, te) in enumerate(GroupKFold(n_splits=10).split(df, y, g)):
        assert not set(g[tr]) & set(g[te])
        folds[str(k)] = sorted(int(s) for s in set(g[te]))
    assert sorted(s for v in folds.values() for s in v) == sorted(set(int(s) for s in g))
    (KD / "folds78.json").write_text(json.dumps(folds, indent=1))
    np.savez(KD / "epocas_brutas_78.npz", X=X, y=y, sujeito=g.astype(np.int32),
             registro=df["registro"].to_numpy(), idx_epoca=df["idx_epoca"].to_numpy(np.int32), sfreq=np.array(100.0))
    cont = df["rotulo"].value_counts().reindex(CLASSES)
    info = {"n_noites": len(pares), "n_sujeitos": int(len(set(g))), "n_epocas": int(len(df)),
            "epocas_por_classe": {c: int(cont[c]) for c in CLASSES},
            "percentual_por_classe": {c: round(100 * float(cont[c]) / len(df), 2) for c in CLASSES},
            "noites_por_sujeito": {int(s): int(n) for s, n in df.groupby("sujeito")["registro"].nunique().items()},
            "epocas_por_noite": {r: int(n) for r, n in df.groupby("registro").size().items()},
            "folds_teste": folds, "tempo_s": time.time() - t0}
    (OUT / "dados_sleepedf78.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("n_noites", "n_sujeitos", "n_epocas", "epocas_por_classe", "percentual_por_classe", "tempo_s")}, indent=1))
