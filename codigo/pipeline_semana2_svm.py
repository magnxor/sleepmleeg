#!/usr/bin/env python3
"""
TCC UFMA — Semana 2: SVM (mesmo protocolo da Semana 1).

Usa as features já extraídas em dados/features_semana1.csv.gz e as MESMAS
dobras por sujeito da Semana 1 (sujeitos de teste fixos). Assim a comparação
RF x SVM é justa.

Modelos:
  - SVM_linear_*  : StandardScaler + LinearSVC (referência rápida, dados completos)
  - SVM_RBF_*     : StandardScaler + SVC kernel RBF, C=1, gamma='scale',
                    class_weight='balanced', dados de treino COMPLETOS
                    (um microbenchmark prévio mostrou que cabe no tempo).

Uso:  .venv/bin/python pipeline_semana2_svm.py
Semente 42. Todos os números saem deste script.
"""
import json, time, platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_semana1 import adicionar_contexto, CLASSES, SEED

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "resultados" / "semana2"
SAIDA.mkdir(parents=True, exist_ok=True)

# Dobras oficiais da Semana 1 (GroupKFold por sujeito). Não recalcular.
FOLDS_TESTE = {
    0: [13, 14, 16, 19],
    1: [5, 8, 11, 17],
    2: [0, 6, 10, 15],
    3: [3, 4, 9, 12],
    4: [1, 2, 7, 18],
}


def fazer_clf(tipo):
    if tipo == "linear":
        # dual="auto" escolhe a formulação adequada ao n vs n_features
        return LinearSVC(class_weight="balanced", max_iter=8000,
                         random_state=SEED, dual="auto")
    if tipo == "rbf":
        return SVC(kernel="rbf", C=1.0, gamma="scale",
                   class_weight="balanced", cache_size=1000,
                   random_state=SEED)
    raise ValueError(tipo)


def avaliar(df, cols, nome, tipo):
    X = df[cols].to_numpy()
    y = df["rotulo"].to_numpy()
    g = df["sujeito"].to_numpy()
    pred = np.empty_like(y)
    folds, tempos = [], []
    for k, suje_te in FOLDS_TESTE.items():
        te = np.isin(g, suje_te)
        tr = ~te
        assert not set(g[tr]) & set(g[te]), "vazamento de sujeito!"
        assert set(g[te]) == set(suje_te), f"dobra {k} não bate com a Semana 1"
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", fazer_clf(tipo)),
        ])
        t0 = time.time()
        pipe.fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
        dt = time.time() - t0
        tempos.append(dt)
        folds.append({
            "fold": k,
            "sujeitos_teste": sorted(map(int, suje_te)),
            "n_epocas_teste": int(te.sum()),
            "n_epocas_treino": int(tr.sum()),
            "tempo_s": round(dt, 2),
            "acuracia": accuracy_score(y[te], pred[te]),
            "f1_macro": f1_score(y[te], pred[te], average="macro", labels=CLASSES),
            "kappa": cohen_kappa_score(y[te], pred[te]),
        })
        print(f"  {nome} dobra {k}: acc={folds[-1]['acuracia']:.3f}  "
              f"f1={folds[-1]['f1_macro']:.3f}  kappa={folds[-1]['kappa']:.3f}  "
              f"({dt:.1f}s)")

    res = {
        "modelo": nome,
        "tipo": tipo,
        "n_features": len(cols),
        "treino": "completo (sem subamostragem)",
        "hiperparametros": (
            {"C": 1.0, "gamma": "scale", "kernel": "rbf", "class_weight": "balanced"}
            if tipo == "rbf" else
            {"class_weight": "balanced", "max_iter": 8000, "dual": "auto"}
        ),
        "acuracia": accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro", labels=CLASSES),
        "kappa": cohen_kappa_score(y, pred),
        "f1_por_classe": dict(zip(
            CLASSES, f1_score(y, pred, average=None, labels=CLASSES).tolist()
        )),
        "por_fold_media_dp": {
            m: [float(np.mean([f[m] for f in folds])),
                float(np.std([f[m] for f in folds]))]
            for m in ["acuracia", "f1_macro", "kappa"]
        },
        "tempo_total_s": round(sum(tempos), 1),
        "folds": folds,
    }
    cm = confusion_matrix(y, pred, labels=CLASSES)
    pd.DataFrame(cm, index=[f"real_{c}" for c in CLASSES],
                 columns=[f"prev_{c}" for c in CLASSES]).to_csv(
                     SAIDA / f"matriz_confusao_{nome}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        ax=axs[0], cmap="Blues", colorbar=False, values_format="d")
    axs[0].set_title(f"{nome}: contagens")
    axs[0].set_xlabel("Previsto"); axs[0].set_ylabel("Real (especialista)")
    cmn = cm / cm.sum(1, keepdims=True)
    ConfusionMatrixDisplay(cmn, display_labels=CLASSES).plot(
        ax=axs[1], cmap="Blues", colorbar=False, values_format=".2f")
    axs[1].set_title(f"{nome}: normalizada por linha (recall)")
    axs[1].set_xlabel("Previsto"); axs[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(SAIDA / f"matriz_confusao_{nome}.png", dpi=150)
    plt.close(fig)
    (SAIDA / f"relatorio_classificacao_{nome}.txt").write_text(
        classification_report(y, pred, labels=CLASSES, digits=3))
    return res


def main():
    t0 = time.time()
    df = pd.read_csv(DADOS / "features_semana1.csv.gz")
    cols = [c for c in df.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
    dfc = adicionar_contexto(df, cols, k=2)
    cols_c = [c for c in dfc.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
    print(f"épocas={len(df)}  sujeitos={df['sujeito'].nunique()}  "
          f"features={len(cols)} / contexto={len(cols_c)}")

    resultados = []
    pares = [
        (df, cols, "SVM_linear_baseline", "linear"),
        (df, cols, "SVM_RBF_baseline", "rbf"),
        (dfc, cols_c, "SVM_linear_contexto_pm2", "linear"),
        (dfc, cols_c, "SVM_RBF_contexto_pm2", "rbf"),
    ]
    for dados, c, nome, tipo in pares:
        print(f"\n=== {nome} ===")
        resultados.append(avaliar(dados, c, nome, tipo))

    # Junta RF da Semana 1 (números já salvos, não reexecutados aqui)
    rf_path = RAIZ / "resultados" / "semana1" / "metricas_resumo.csv"
    rf = pd.read_csv(rf_path)
    rf_json = json.loads((RAIZ / "resultados" / "semana1" / "resultados.json").read_text())

    linhas = []
    for _, row in rf.iterrows():
        linhas.append({
            "modelo": row["modelo"], "familia": "Random Forest",
            "n_features": int(row["n_features"]),
            "acuracia": row["acuracia"], "f1_macro": row["f1_macro"], "kappa": row["kappa"],
            **{f"f1_{c}": row[f"f1_{c}"] for c in CLASSES},
            "fonte": "resultados/semana1 (pipeline_semana1.py, seed 42)",
        })
    for r in resultados:
        linhas.append({
            "modelo": r["modelo"],
            "familia": "SVM " + ("RBF" if r["tipo"] == "rbf" else "linear"),
            "n_features": r["n_features"],
            "acuracia": r["acuracia"], "f1_macro": r["f1_macro"], "kappa": r["kappa"],
            **{f"f1_{c}": v for c, v in r["f1_por_classe"].items()},
            "tempo_s": r["tempo_total_s"],
            "fonte": "resultados/semana2 (pipeline_semana2_svm.py, seed 42)",
        })
    resumo = pd.DataFrame(linhas)
    resumo.to_csv(SAIDA / "metricas_resumo.csv", index=False, float_format="%.4f")
    # tabela só RF x SVM (a que vai para a monografia / Notion)
    resumo.to_csv(SAIDA / "tabela_comparativa_RF_SVM.csv", index=False, float_format="%.4f")

    meta = {
        "protocolo": "mesmo da Semana 1: Sleep-EDF SC, Fpz-Cz, 0,3-35 Hz, épocas 30 s, "
                     "corte de vigília 30 min, GroupKFold por sujeito, seed 42, mesmos sujeitos/folds",
        "n_sujeitos": int(df["sujeito"].nunique()),
        "sujeitos": sorted(map(int, df["sujeito"].unique())),
        "n_registros_noites": int(df["registro"].nunique()),
        "n_epocas": int(len(df)),
        "folds_teste": FOLDS_TESTE,
        "escalonamento": "StandardScaler ajustado SÓ no treino de cada dobra (sem vazamento)",
        "subamostragem": False,
        "motivo_sem_subamostragem": "microbenchmark: SVC-RBF com 15 mil épocas de treino "
            "coube em ~2,4 s; o treino completo (~34 mil) cabe no tempo",
        "semente": SEED,
        "versoes": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "tempo_execucao_s": round(time.time() - t0, 1),
        "rf_semana1_referencia": {
            r["modelo"]: {k: r[k] for k in ("acuracia", "f1_macro", "kappa") if k in r}
            for r in rf_json["resultados"]
        },
        "resultados": resultados,
    }
    (SAIDA / "resultados.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=float))
    print("\n=== TABELA COMPARATIVA ===")
    cols_show = ["modelo", "n_features", "acuracia", "f1_macro", "kappa",
                 "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM"]
    print(resumo[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"tempo total: {meta['tempo_execucao_s']} s")


if __name__ == "__main__":
    main()
