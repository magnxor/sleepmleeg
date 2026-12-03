#!/usr/bin/env python3
"""Baixa a Sleep-EDF Expanded, Sleep Cassette COMPLETA (sujeitos 0-82; 78 existem, 153 noites) via MNE.
Mesmo método de baixar_dados.py. Reaproveita os 39 registros já baixados (mesma pasta)."""
import json, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from mne.datasets.sleep_physionet.age import fetch_data
DADOS = Path(__file__).resolve().parent.parent / "dados"
def baixa(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return fetch_data(subjects=[s], recording=[1, 2], path=str(DADOS), on_missing="ignore")
        except Exception as e:
            print("sujeito", s, "erro:", repr(e)[:200], flush=True); return []
with ThreadPoolExecutor(max_workers=24) as ex:
    res = list(ex.map(baixa, range(83)))
out = [[str(p) for p in par] for r in res for par in r]
(DADOS / "arquivos_baixados_78.json").write_text(json.dumps(out, indent=1))
print(len(out), "noites;", len({Path(p).name[3:5] for p, _ in out}), "sujeitos")
