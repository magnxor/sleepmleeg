#!/usr/bin/env python3
"""Sensibilidade ao contexto: diferença CNN+LSTM − (RF/SVM com contexto ±7) com bootstrap por sujeito (10.000 reamostragens, semente 42).
Uso: python sens_bootstrap.py BASE   (BASE = 20 ou 78). Lê só previsões já geradas por sens_contexto.py e pelas redes."""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
CL = ["W", "N1", "N2", "N3", "REM"]; R = Path(__file__).resolve().parent.parent / "resultados"
base = int(sys.argv[1]); S = R / "sensibilidade_contexto"
if base == 20:
    z = np.load(R / "estatistica" / "predicoes_redes_cpu.npz", allow_pickle=True)
    ref = pd.DataFrame({"registro": z["registro"].astype(str), "idx": z["idx_epoca"], "suj": z["sujeito"], "y": z["y"].astype(str), "CNN+LSTM": z["lstm"].astype(str)})
else:
    z = np.load(R / "sleepedf78" / "kaggle" / "seed42" / "seed42" / "predicoes_oof.npz", allow_pickle=True)
    ref = pd.DataFrame({"registro": z["registro"].astype(str), "idx": z["idx_epoca"], "yn": np.array(CL)[z["y"]], "CNN+LSTM": np.array(CL)[z["pred_lstm"]]})
d = ref
for f in sorted(S.glob(f"pred_*_ctx7_base{base}.npz")):
    nome = f.stem[5:].replace(f"_ctx7_base{base}", "") + "_ctx7"
    w = np.load(f, allow_pickle=True)
    t = pd.DataFrame({"registro": w["registro"].astype(str), "idx": w["idx_epoca"], "suj": w["sujeito"], "y": w["y"].astype(str), nome: w["pred"].astype(str)})
    d = d.merge(t if "suj" not in d else t[["registro", "idx", nome]], on=["registro", "idx"], how="inner")
assert (d.get("y", d.get("yn")) == d.get("yn", d.get("y"))).all() if "yn" in d else True
modelos = [c for c in d.columns if c.endswith("_ctx7")]
ys = d.y.map({c: i for i, c in enumerate(CL)}).to_numpy(); subj = d.suj.to_numpy(); ss = np.unique(subj)
def cm_por_sujeito(col):
    p = d[col].map({c: i for i, c in enumerate(CL)}).to_numpy(); M = np.zeros((len(ss), 5, 5))
    for k, s in enumerate(ss):
        m = subj == s; np.add.at(M[k], (ys[m], p[m]), 1)
    return M
def mets(C):
    tp = np.diag(C); fp = C.sum(0) - tp; fn = C.sum(1) - tp; f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    n = C.sum(); po = tp.sum() / n; pe = (C.sum(0) * C.sum(1)).sum() / n**2
    return np.array([po, f1.mean(), (po - pe) / (1 - pe), f1[1]])
NOMES = ["acuracia", "f1_macro", "kappa", "f1_N1"]
Mr = cm_por_sujeito("CNN+LSTM"); rng = np.random.default_rng(42); idx = rng.integers(0, len(ss), (10000, len(ss)))
out = {"base": base, "n_sujeitos": int(len(ss)), "n_epocas": int(len(d)), "CNN+LSTM": dict(zip(NOMES, mets(Mr.sum(0)).round(4).tolist()))}
for m in modelos:
    Mm = cm_por_sujeito(m); dif = mets(Mr.sum(0)) - mets(Mm.sum(0))
    bs = np.array([mets(Mr[i].sum(0)) - mets(Mm[i].sum(0)) for i in idx])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    out[m] = {"global": dict(zip(NOMES, mets(Mm.sum(0)).round(4).tolist())),
              **{n: {"dif": round(float(dif[j]), 4), "ic95": [round(float(lo[j]), 4), round(float(hi[j]), 4)]} for j, n in enumerate(NOMES)}}
(S / f"bootstrap_ctx7_base{base}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps(out, indent=1, ensure_ascii=False))
