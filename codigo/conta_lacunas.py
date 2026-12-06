#!/usr/bin/env python3
"""Reconstrói, para as duas bases, a posição original das épocas mantidas (hipnograma + regra de corte de pipeline_semana1.py)
e confere a reconstrução contra os rótulos usados nos experimentos. Conta as épocas descartadas no INTERIOR dos registros
(entre épocas mantidas), os trechos (lacunas) e as noites afetadas. Saída: resultados/v36/conta_lacunas.json
(e posicoes_originais_{20,78}.npz, usado por sensibilidade_lacunas.py)."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd, mne
mne.set_log_level("ERROR")
R = Path(__file__).resolve().parent.parent
MAPA = {"Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2", "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM"}
def reconstruir(r, dur_cache={}):
    h = glob.glob(str(R / f"dados/physionet-sleep-data/{r}*-Hypnogram.edf"))[0]; p = glob.glob(str(R / f"dados/physionet-sleep-data/{r}*-PSG.edf"))[0]
    ann = mne.read_annotations(h)
    sono = [i for i, d in enumerate(ann.description) if d in MAPA and MAPA[d] != "W"]
    dur = mne.io.read_raw_edf(p, preload=False, infer_types=False, stim_channel="Event marker").times[-1]
    ini = max(ann.onset[sono[0]] - 1800, 0); fim = min(ann.onset[sono[-1]] + ann.duration[sono[-1]] + 1800, dur)
    ann.crop(ini, fim)
    pos, rot, desc = [], [], []
    for o, d, de in zip(ann.onset, ann.duration, ann.description):
        n = int(round(d / 30))
        for k in range(n):
            pos.append(int(round((o + 30 * k) / 30))); rot.append(MAPA.get(de)); desc.append(de)
    return np.array(pos), rot, desc
def base(nome, reg, idx, y):
    ok = 0; interior = {"movimento": 0, "sem_pontuacao": 0}; trechos = 0; noites = set(); saida = np.zeros(len(reg), np.int64); falhas = []
    for r in np.unique(reg):
        pos, rot, desc = reconstruir(r)
        m = np.where(reg == r)[0]; m = m[np.argsort(idx[m])]; alvo = list(y[m])
        # mantidas = rótulos válidos; confere com o que foi usado nos experimentos
        keep = [i for i, v in enumerate(rot) if v is not None]
        # se sobrou época no fim (o MNE descarta a que ultrapassa o registro), remove do fim
        while len(keep) > len(alvo): keep.pop()
        if [rot[i] for i in keep] != alvo:
            falhas.append(r); continue
        ok += 1; po = pos[keep]; saida[m] = po
        d = np.diff(po)
        for j in np.where(d != 1)[0]:
            trechos += 1; noites.add(r); n = int(d[j] - 1)
            for e in range(po[j] + 1, po[j + 1]):
                de = desc[list(pos).index(e)]
                interior["movimento" if "ovement" in de else "sem_pontuacao"] += 1
    return {"base": nome, "registros": int(len(np.unique(reg))), "reconstrucao_confere": ok, "falhas": falhas, "epocas": int(len(reg)),
            "descartadas_interior": interior, "trechos": trechos, "noites_afetadas": len(noites)}, saida
z = np.load(R / "dados/epocas_brutas_semana2.npz", allow_pickle=True)
r20, s20 = base("Sleep-EDF-20", z["registro"].astype(str), z["idx_epoca"], z["y"].astype(str))
f = pd.read_csv(R / "dados/features78.csv.gz", usecols=["rotulo", "registro", "idx_epoca"])
r78, s78 = base("Sleep-EDF-78", f["registro"].astype(str).to_numpy(), f["idx_epoca"].to_numpy(), f["rotulo"].astype(str).to_numpy())
print(json.dumps([r20, r78], indent=1, ensure_ascii=False))
(R / "resultados/v36").mkdir(exist_ok=True)
json.dump([r20, r78], open(R / "resultados/v36/conta_lacunas.json", "w"), indent=1, ensure_ascii=False)
