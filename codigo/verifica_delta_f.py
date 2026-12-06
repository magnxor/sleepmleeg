#!/usr/bin/env python3
"""Confere (i) que a PSD do SciPy é unilateral e (ii) que o fator Δf, omitido na soma das potências, só
desloca log10(P_tot) por uma constante e não muda as previsões do Random Forest nem do SVM padronizado
(dobra 0 da Sleep-EDF-20, mesmos hiperparâmetros da monografia, 100 árvores por rapidez)."""
import numpy as np, pandas as pd
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
z = np.load("dados/epocas_brutas_semana2.npz", allow_pickle=True); X = z["X"][:300]
f, psd = welch(X, fs=100, nperseg=400, noverlap=200, axis=-1); df = f[1] - f[0]
print(f"Δf = {df}; mediana de soma(PSD)·Δf / variância do sinal = {np.median(psd.sum(1) * df / X.var(1)):.3f} (≈1 indica PSD unilateral em 0–50 Hz)")
d = pd.read_csv("dados/features_semana1.csv.gz")
cols = [c for c in d.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
FOLD0 = [13, 14, 16, 19]; te = d["sujeito"].isin(FOLD0).values
A = d[cols].copy(); B = A.copy(); B["log_pot_total"] = B["log_pot_total"] + np.log10(0.25)  # com Δf = 0,25 Hz
for nome, mk in (("Random Forest", lambda: RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=4)),
                 ("SVM linear", lambda: make_pipeline(StandardScaler(), LinearSVC(C=1, class_weight="balanced", max_iter=8000, random_state=42)))):
    pa = mk().fit(A[~te], d["rotulo"][~te]).predict(A[te]); pb = mk().fit(B[~te], d["rotulo"][~te]).predict(B[te])
    print(f"{nome}: previsões idênticas com e sem Δf? {bool((pa == pb).all())} ({(pa != pb).sum()} diferenças em {te.sum()} épocas)")
