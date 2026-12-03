#!/usr/bin/env python3
"""
TCC UFMA - Classificação de estágios do sono com EEG (Sleep-EDF Expanded, Sleep Cassette)
Semana 1: features espectrais + Random Forest, validação cruzada POR SUJEITO (GroupKFold).

Uso:  .venv/bin/python pipeline_semana1.py            (usa os arquivos baixados por baixar_dados.py)
Todos os números do relatório saem deste script. Semente fixa = 42.
"""
import json, random, time, platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import sklearn
from scipy.signal import welch
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)

SEED = 42
random.seed(SEED); np.random.seed(SEED)
mne.set_log_level("ERROR")

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "resultados" / "semana1"
SAIDA.mkdir(parents=True, exist_ok=True)

CANAL = "EEG Fpz-Cz"
EPOCA_S = 30.0
VIGILIA_MARGEM_MIN = 30          # mantém só 30 min de vigília antes do 1º e depois do último sono
FILTRO = (0.3, 35.0)             # passa-faixa (Hz)
N_FOLDS = 5

# Rótulos AASM (5 classes): estágios 3 e 4 de R&K agrupados em N3; "?" e "Movement" descartados
MAPA_ROTULOS = {
    "Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
    "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM",
}
CLASSES = ["W", "N1", "N2", "N3", "REM"]
BANDAS = {"delta": (0.5, 4), "teta": (4, 8), "alfa": (8, 12), "sigma": (12, 16), "beta": (16, 30)}


def sujeito_de(caminho):
    # SC4ssN... -> ss = número do sujeito
    return int(Path(caminho).name[3:5])


def carregar_epocas(psg, hyp):
    raw = mne.io.read_raw_edf(psg, stim_channel="Event marker", infer_types=False, preload=False)
    raw.pick([CANAL]).load_data()
    raw.filter(*FILTRO, fir_design="firwin", verbose="ERROR")
    sfreq = raw.info["sfreq"]
    ann = mne.read_annotations(hyp)

    # Corte da vigília longa: do início do 1º estágio de sono - 30 min ao fim do último + 30 min
    sono = [i for i, d in enumerate(ann.description) if d in MAPA_ROTULOS and MAPA_ROTULOS[d] != "W"]
    ini = max(ann.onset[sono[0]] - VIGILIA_MARGEM_MIN * 60, 0)
    fim = min(ann.onset[sono[-1]] + ann.duration[sono[-1]] + VIGILIA_MARGEM_MIN * 60, raw.times[-1])
    ann.crop(ini, fim)
    raw.set_annotations(ann, emit_warning=False)

    ids = {d: i for i, d in enumerate(MAPA_ROTULOS)}
    eventos, _ = mne.events_from_annotations(raw, event_id={d: ids[d] for d in ids if d in set(ann.description)},
                                             chunk_duration=EPOCA_S)
    ep = mne.Epochs(raw, eventos, tmin=0.0, tmax=EPOCA_S - 1.0 / sfreq, baseline=None,
                    preload=True, reject_by_annotation=False, on_missing="ignore")
    inv = {v: MAPA_ROTULOS[k] for k, v in ids.items()}
    y = np.array([inv[c] for c in ep.events[:, 2]])
    X = ep.get_data(units="uV")[:, 0, :]
    return X, y, sfreq


def features(X, sfreq):
    f, psd = welch(X, fs=sfreq, nperseg=int(4 * sfreq), noverlap=int(2 * sfreq), axis=-1)
    m_tot = (f >= 0.5) & (f <= 30)
    total = psd[:, m_tot].sum(axis=1)
    F = {}
    for nome, (lo, hi) in BANDAS.items():
        m = (f >= lo) & (f < hi)
        F[f"pot_rel_{nome}"] = psd[:, m].sum(axis=1) / total
    F["log_pot_total"] = np.log10(total)
    F["razao_teta_delta"] = F["pot_rel_teta"] / F["pot_rel_delta"]
    F["razao_alfa_teta"] = F["pot_rel_alfa"] / F["pot_rel_teta"]
    F["razao_beta_delta"] = F["pot_rel_beta"] / F["pot_rel_delta"]
    cum = np.cumsum(psd[:, m_tot], axis=1) / total[:, None]
    fz = f[m_tot]
    F["freq_mediana"] = fz[np.argmax(cum >= 0.5, axis=1)]
    F["freq_borda95"] = fz[np.argmax(cum >= 0.95, axis=1)]
    # estatísticas no tempo
    F["media"] = X.mean(1); F["desvio"] = X.std(1)
    F["assimetria"] = skew(X, axis=1); F["curtose"] = kurtosis(X, axis=1)
    F["pico_a_pico"] = np.ptp(X, axis=1)
    d1 = np.diff(X, axis=1); d2 = np.diff(d1, axis=1)
    mob = np.sqrt(d1.var(1) / X.var(1))
    F["hjorth_mobilidade"] = mob
    F["hjorth_complexidade"] = np.sqrt(d2.var(1) / d1.var(1)) / mob
    F["cruzamentos_zero"] = (np.diff(np.sign(X - X.mean(1, keepdims=True)), axis=1) != 0).sum(1) / X.shape[1]
    return pd.DataFrame(F)


def adicionar_contexto(df, cols, k=2):
    """Variante: inclui features das épocas vizinhas (±k) do mesmo registro."""
    partes = [df]
    for s in range(-k, k + 1):
        if s == 0:
            continue
        sh = df.groupby("registro")[cols].shift(s)
        sh = sh.fillna(df[cols])  # borda: repete a própria época
        sh.columns = [f"{c}_viz{s:+d}" for c in cols]
        partes.append(sh)
    return pd.concat(partes, axis=1)


def avaliar(df, cols, nome):
    X = df[cols].to_numpy(); y = df["rotulo"].to_numpy(); g = df["sujeito"].to_numpy()
    pred = np.empty_like(y)
    folds = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(X, y, g)):
        assert not set(g[tr]) & set(g[te]), "vazamento de sujeito!"
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=SEED)
        rf.fit(X[tr], y[tr])
        pred[te] = rf.predict(X[te])
        folds.append({"fold": k, "sujeitos_teste": sorted(map(int, set(g[te]))), "n_epocas_teste": int(len(te)),
                      "acuracia": accuracy_score(y[te], pred[te]),
                      "f1_macro": f1_score(y[te], pred[te], average="macro", labels=CLASSES),
                      "kappa": cohen_kappa_score(y[te], pred[te])})
    res = {
        "modelo": nome, "n_features": len(cols),
        "acuracia": accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro", labels=CLASSES),
        "kappa": cohen_kappa_score(y, pred),
        "f1_por_classe": dict(zip(CLASSES, f1_score(y, pred, average=None, labels=CLASSES).tolist())),
        "por_fold_media_dp": {m: [float(np.mean([f[m] for f in folds])), float(np.std([f[m] for f in folds]))]
                              for m in ["acuracia", "f1_macro", "kappa"]},
        "folds": folds,
    }
    cm = confusion_matrix(y, pred, labels=CLASSES)
    pd.DataFrame(cm, index=[f"real_{c}" for c in CLASSES], columns=[f"prev_{c}" for c in CLASSES]) \
        .to_csv(SAIDA / f"matriz_confusao_{nome}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=axs[0], cmap="Blues", colorbar=False, values_format="d")
    axs[0].set_title(f"{nome}: contagens"); axs[0].set_xlabel("Previsto"); axs[0].set_ylabel("Real (especialista)")
    cmn = cm / cm.sum(1, keepdims=True)
    ConfusionMatrixDisplay(cmn, display_labels=CLASSES).plot(ax=axs[1], cmap="Blues", colorbar=False, values_format=".2f")
    axs[1].set_title(f"{nome}: normalizada por linha (recall)"); axs[1].set_xlabel("Previsto"); axs[1].set_ylabel("")
    fig.tight_layout(); fig.savefig(SAIDA / f"matriz_confusao_{nome}.png", dpi=150); plt.close(fig)
    (SAIDA / f"relatorio_classificacao_{nome}.txt").write_text(
        classification_report(y, pred, labels=CLASSES, digits=3))
    # importância das features (modelo treinado em todos os dados, só para interpretação)
    return res, pred


def main():
    t0 = time.time()
    pares = json.loads((DADOS / "arquivos_baixados.json").read_text())
    cache = DADOS / "features_semana1.csv.gz"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        blocos = []
        for psg, hyp in pares:
            X, y, sf = carregar_epocas(psg, hyp)
            F = features(X, sf)
            F["rotulo"] = y; F["sujeito"] = sujeito_de(psg); F["registro"] = Path(psg).name[:7]
            F["idx_epoca"] = np.arange(len(y))
            blocos.append(F)
            print(f"{Path(psg).name}: {len(y)} épocas")
        df = pd.concat(blocos, ignore_index=True)
        df.to_csv(cache, index=False)
    cols = [c for c in df.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]

    # distribuição de classes
    dist = df["rotulo"].value_counts().reindex(CLASSES).rename("n_epocas").to_frame()
    dist["percentual"] = (100 * dist["n_epocas"] / dist["n_epocas"].sum()).round(2)
    dist.to_csv(SAIDA / "distribuicao_classes.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(dist.index, dist["n_epocas"], color="#4C72B0")
    for i, (n, p) in enumerate(zip(dist["n_epocas"], dist["percentual"])):
        ax.text(i, n, f"{n}\n({p}%)", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Nº de épocas de 30 s"); ax.set_title("Distribuição de classes (Sleep-EDF SC)")
    ax.set_ylim(0, dist["n_epocas"].max() * 1.2); fig.tight_layout()
    fig.savefig(SAIDA / "distribuicao_classes.png", dpi=150); plt.close(fig)

    resultados = []
    res, _ = avaliar(df, cols, "RF_baseline"); resultados.append(res)
    dfc = adicionar_contexto(df, cols, k=2)
    cols_c = [c for c in dfc.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
    res_c, _ = avaliar(dfc, cols_c, "RF_contexto_pm2"); resultados.append(res_c)

    # importância das features do baseline (Gini, treino em todos os dados - apenas interpretação)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED).fit(df[cols], df["rotulo"])
    imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False)
    imp.to_csv(SAIDA / "importancia_features_RF_baseline.csv", header=["importancia_gini"])
    fig, ax = plt.subplots(figsize=(7, 6)); imp[::-1].plot.barh(ax=ax, color="#55A868")
    ax.set_title("Importância das features (RF baseline)"); fig.tight_layout()
    fig.savefig(SAIDA / "importancia_features_RF_baseline.png", dpi=150); plt.close(fig)

    resumo = pd.DataFrame([{"modelo": r["modelo"], "n_features": r["n_features"], "acuracia": r["acuracia"],
                            "f1_macro": r["f1_macro"], "kappa": r["kappa"],
                            **{f"f1_{c}": v for c, v in r["f1_por_classe"].items()}} for r in resultados])
    resumo.to_csv(SAIDA / "metricas_resumo.csv", index=False, float_format="%.4f")
    meta = {
        "base": "Sleep-EDF Expanded, Sleep Cassette (PhysioNet), via mne.datasets.sleep_physionet.age",
        "n_sujeitos": int(df["sujeito"].nunique()), "sujeitos": sorted(map(int, df["sujeito"].unique())),
        "n_registros_noites": int(df["registro"].nunique()), "registros": sorted(df["registro"].unique()),
        "n_epocas": int(len(df)), "distribuicao_classes": dist["n_epocas"].astype(int).to_dict(),
        "canal": CANAL, "epoca_s": EPOCA_S, "filtro_hz": FILTRO, "corte_vigilia_min": VIGILIA_MARGEM_MIN,
        "validacao": f"GroupKFold({N_FOLDS}) por sujeito; métricas globais sobre previsões fora-da-dobra",
        "semente": SEED, "features": cols,
        "versoes": {"python": platform.python_version(), "mne": mne.__version__, "sklearn": sklearn.__version__,
                    "numpy": np.__version__, "pandas": pd.__version__},
        "tempo_execucao_s": round(time.time() - t0, 1),
        "resultados": resultados,
    }
    (SAIDA / "resultados.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float))
    print(resumo.to_string(index=False))
    print(json.dumps({k: meta[k] for k in ["n_sujeitos", "n_registros_noites", "n_epocas", "distribuicao_classes"]}))


if __name__ == "__main__":
    main()
