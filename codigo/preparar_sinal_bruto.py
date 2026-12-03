#!/usr/bin/env python3
"""Extrai o sinal bruto (épocas 30 s, 3000 amostras) e monta janelas para a LSTM.

Também serve como teste de fumaça SEM PyTorch:  .venv/bin/python preparar_sinal_bruto.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_semana1 import carregar_epocas, sujeito_de

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
CACHE = DADOS / "epocas_brutas_semana2.npz"

# mesmas dobras da Semana 1
FOLDS_TESTE = {
    0: [13, 14, 16, 19],
    1: [5, 8, 11, 17],
    2: [0, 6, 10, 15],
    3: [3, 4, 9, 12],
    4: [1, 2, 7, 18],
}
SEQ_LEN_PADRAO = 15  # 15 × 30 s = 7,5 min de contexto
CLASSES = ["W", "N1", "N2", "N3", "REM"]
YMAP = {c: i for i, c in enumerate(CLASSES)}


def zscore_epoca(X):
    """Normaliza cada época (média 0, desvio 1). Não usa estatística do conjunto: não vaza."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)


def montar_epocas(pares=None, n_max_registros=None, usar_cache=True):
    """Devolve X (N, 3000), y (N,), sujeito, registro, idx_epoca."""
    if usar_cache and CACHE.exists() and n_max_registros is None:
        z = np.load(CACHE, allow_pickle=True)
        return (z["X"], z["y"], z["sujeito"], z["registro"], z["idx_epoca"],
                float(z["sfreq"]))
    if pares is None:
        pares = json.loads((DADOS / "arquivos_baixados.json").read_text())
    if n_max_registros is not None:
        pares = pares[:n_max_registros]
    Xs, ys, sujs, regs, idxs = [], [], [], [], []
    sfreq = None
    for psg, hyp in pares:
        X, y, sf = carregar_epocas(psg, hyp)
        sfreq = sf
        Xs.append(X.astype(np.float32))
        ys.append(y)
        sujs.append(np.full(len(y), sujeito_de(psg), dtype=np.int32))
        regs.append(np.array([Path(psg).name[:7]] * len(y)))
        idxs.append(np.arange(len(y), dtype=np.int32))
        print(f"{Path(psg).name}: {len(y)} épocas  shape={X.shape}  sf={sf}")
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    sujeito = np.concatenate(sujs)
    registro = np.concatenate(regs)
    idx_epoca = np.concatenate(idxs)
    if n_max_registros is None:
        np.savez_compressed(CACHE, X=X, y=y, sujeito=sujeito, registro=registro,
                            idx_epoca=idx_epoca, sfreq=np.array(sfreq))
    return X, y, sujeito, registro, idx_epoca, sfreq


def janelas_sequencia(registro, idx_epoca, seq_len=SEQ_LEN_PADRAO, passo=1):
    """Índices de janelas consecutivas DENTRO do mesmo registro.

    Cada janela tem `seq_len` épocas seguidas (sem pular, no mesmo arquivo).
    Devolve array (n_janelas, seq_len) com índices em X.
    """
    # posição original de cada linha
    n = len(registro)
    ordem = np.arange(n)
    janelas = []
    # agrupa por registro
    # registro é array de strings
    for reg in np.unique(registro):
        m = registro == reg
        pos = ordem[m]
        # garantir ordem temporal
        pos = pos[np.argsort(idx_epoca[m])]
        if len(pos) < seq_len:
            continue
        for ini in range(0, len(pos) - seq_len + 1, passo):
            janelas.append(pos[ini:ini + seq_len])
    return np.asarray(janelas, dtype=np.int32)


def indices_fold(sujeito, k, folds=FOLDS_TESTE, exigir_todos=True):
    te = np.isin(sujeito, folds[k])
    tr = ~te
    if set(sujeito[tr]) & set(sujeito[te]):
        raise AssertionError("vazamento de sujeito")
    presentes = set(int(s) for s in sujeito[te])
    oficiais = set(folds[k])
    if not presentes <= oficiais:
        raise AssertionError(f"dobra {k}: sujeitos inesperados {presentes - oficiais}")
    if exigir_todos and presentes != oficiais:
        raise AssertionError(f"dobra {k} não bate com a Semana 1 (faltam {oficiais - presentes})")
    return tr, te


def sujeitos_validacao(sujeitos_treino, n=2):
    """Reserva os 2 maiores IDs do treino para early stopping (reproduzível, por sujeito)."""
    uniq = sorted(set(int(s) for s in sujeitos_treino))
    val = uniq[-n:] if len(uniq) > n else uniq[-1:]
    treino = [s for s in uniq if s not in val]
    return treino, val


def fumaça(n_registros=1, seq_len=SEQ_LEN_PADRAO):
    """Teste lógico com 1 registro, sem PyTorch."""
    pares = json.loads((DADOS / "arquivos_baixados.json").read_text())
    X, y, sujeito, registro, idx_epoca, sfreq = montar_epocas(
        pares=pares, n_max_registros=n_registros, usar_cache=False)
    assert X.ndim == 2 and X.shape[1] == 3000, X.shape
    assert sfreq == 100.0, sfreq
    assert set(y) <= set(CLASSES)
    Xz = zscore_epoca(X)
    assert np.isfinite(Xz).all()
    assert abs(Xz[0].mean()) < 1e-5
    jan = janelas_sequencia(registro, idx_epoca, seq_len=seq_len, passo=1)
    assert jan.ndim == 2 and jan.shape[1] == seq_len, jan.shape
    # janelas não cruzam registros (aqui só há 1)
    assert len(np.unique(registro[jan.ravel()])) == 1
    # índices temporais contínuos
    assert np.all(np.diff(idx_epoca[jan], axis=1) == 1)
    # folds: o sujeito deste registro cai em exatamente uma dobra de teste
    suj = int(sujeito[0])
    caiu = [k for k, ss in FOLDS_TESTE.items() if suj in ss]
    assert len(caiu) == 1, caiu
    tr, te = indices_fold(sujeito, caiu[0], exigir_todos=False)
    assert te.all()  # o único sujeito é de teste nesta dobra
    print("FUMAÇA OK")
    print(f"  registro={registro[0]}  sujeito={suj}  épocas={len(y)}  "
          f"X={X.shape}  sfreq={sfreq}  janelas_{seq_len}={len(jan)}")
    print(f"  classes={ {c: int((y==c).sum()) for c in CLASSES} }")
    print(f"  dobra de teste deste sujeito: {caiu[0]} {FOLDS_TESTE[caiu[0]]}")
    return X, y, sujeito, registro, idx_epoca, jan


if __name__ == "__main__":
    fumaça(n_registros=1)
