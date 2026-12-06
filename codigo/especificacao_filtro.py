#!/usr/bin/env python3
"""Especificação do filtro FIR realmente usado (raw.filter(0.3, 35.0, fir_design="firwin") no MNE, com os padrões da versão instalada).
Saída: resultados/v36/filtro_fir.json"""
import json
from pathlib import Path
import numpy as np, mne
from scipy.signal import freqz
R = Path(__file__).resolve().parent.parent
sf = 100.0
h = mne.filter.create_filter(np.zeros(100000), sf, 0.3, 35.0, fir_design="firwin", verbose="INFO")
w, H = freqz(h, worN=int(sf * 200), fs=sf)
mag = 20 * np.log10(np.maximum(np.abs(H), 1e-12))
def f_at(db, lado):
    if lado == "baixa": i = np.where(mag > db)[0][0]
    else: i = np.where(mag > db)[0][-1]
    return float(w[i])
res = {"mne": mne.__version__, "comprimento_amostras": int(len(h)), "duracao_s": len(h) / sf, "ordem": int(len(h) - 1),
       "ganho_dc_db": float(mag[0]), "ganho_em_0.3Hz_db": float(mag[np.argmin(abs(w - 0.3))]), "ganho_em_35Hz_db": float(mag[np.argmin(abs(w - 35))]),
       "ganho_em_0.5Hz_db": float(mag[np.argmin(abs(w - 0.5))]), "ganho_em_30Hz_db": float(mag[np.argmin(abs(w - 30))]),
       "freq_-6dB_baixa_Hz": f_at(-6, "baixa"), "freq_-6dB_alta_Hz": f_at(-6, "alta"),
       "freq_-20dB_baixa_Hz": f_at(-20, "baixa"), "freq_-20dB_alta_Hz": f_at(-20, "alta"),
       "freq_-40dB_alta_Hz": f_at(-40, "alta"), "atenuacao_maxima_banda_rejeicao_baixa_db": None}
print(json.dumps(res, indent=1))
(R / "resultados/v36").mkdir(exist_ok=True); json.dump(res, open(R / "resultados/v36/filtro_fir.json", "w"), indent=1)
