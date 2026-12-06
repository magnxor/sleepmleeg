#!/usr/bin/env python3
"""v3.7: compara, célula a célula, as matrizes de confusão das previsões regeneradas em CPU (estatistica/*.npz) com as matrizes
originais salvas nas execuções (Kaggle e Semana 1/2). Só lê arquivos existentes; não treina nada. Saída: resultados/v37/confere_matrizes_confusao.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix
R = Path(__file__).resolve().parent.parent
CL = ["W", "N1", "N2", "N3", "REM"]
z = np.load(R / "resultados/estatistica/predicoes_redes_cpu.npz", allow_pickle=True)
r = np.load(R / "resultados/estatistica/predicoes_RF_contexto_pm2.npz", allow_pickle=True)
casos = (("CNN+LSTM", z["y"], z["lstm"], "resultados/semana2/kaggle/resultados_semana2/matriz_confusao_LSTM_seq_cnn.csv"),
         ("CNN por época", z["y"], z["cnn"], "resultados/semana2/kaggle/resultados_semana2/matriz_confusao_CNN_epoca.csv"),
         ("RF + contexto ±2", r["y"], r["pred"], "resultados/semana1/matriz_confusao_RF_contexto_pm2.csv"))
out = {}
for nome, y, p, f in casos:
    a = confusion_matrix(y, p, labels=CL)
    b = pd.read_csv(R / f, index_col=0).values
    out[nome] = {"identicas": bool(np.array_equal(a, b)), "celulas_diferentes": int((a != b).sum()), "total_regenerado": int(a.sum()), "total_original": int(b.sum()),
                 "maior_diferenca_absoluta": int(np.abs(a - b).max())}
    print(nome, out[nome])
(R / "resultados/v37").mkdir(exist_ok=True)
json.dump(out, open(R / "resultados/v37/confere_matrizes_confusao.json", "w"), indent=1)
