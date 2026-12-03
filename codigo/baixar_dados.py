#!/usr/bin/env python3
"""Baixa a Sleep-EDF Expanded (Sleep Cassette) do PhysioNet via MNE (downloads em paralelo por sujeito)."""
import sys, json, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from mne.datasets.sleep_physionet.age import fetch_data

DADOS = Path(__file__).resolve().parent.parent / "dados"
N_SUJEITOS = int(sys.argv[1]) if len(sys.argv) > 1 else 20

def baixa(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fetch_data(subjects=[s], recording=[1, 2], path=str(DADOS), on_missing="warn")

def main():
    DADOS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(baixa, range(N_SUJEITOS)))
    out = [[str(p) for p in par] for r in res for par in r]
    (DADOS / "arquivos_baixados.json").write_text(json.dumps(out, indent=1))
    print(f"{len(out)} registros (noites) baixados de {N_SUJEITOS} sujeitos")

if __name__ == "__main__":
    main()
