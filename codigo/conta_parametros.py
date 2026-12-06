#!/usr/bin/env python3
"""Instancia EpocaCNN e SeqLSTM (o mesmo código de redes78_nucleo.py / notebooks)
e conta os parâmetros. Não importa redes78_nucleo, porque esse módulo inicia o treino.
Saída: resultados/v371/conta_parametros.json
"""
import json, sys
from pathlib import Path
import torch, torch.nn as nn

EMB = 128

class EpocaCNN(nn.Module):
    def __init__(self, n_classes=5, emb=EMB):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=50, stride=6),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(8, 8), nn.Dropout(0.5),
            nn.Conv1d(64, 128, kernel_size=8, stride=1),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(4, 4), nn.Dropout(0.5),
            nn.Conv1d(128, 128, kernel_size=8, stride=1),
            nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(128 * 6, emb), nn.ReLU(), nn.Dropout(0.5))
        self.cls = nn.Linear(emb, n_classes)
    def encode(self, x):
        return self.proj(self.features(x))
    def forward(self, x):
        return self.cls(self.encode(x))

class SeqLSTM(nn.Module):
    def __init__(self, emb=EMB, hidden=128, n_layers=2, n_classes=5, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(emb, hidden, num_layers=n_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden * 2, n_classes)
    def forward(self, seq):
        out, _ = self.lstm(seq)
        return self.cls(self.drop(out))

def tot(m, pred=None):
    return int(sum(p.numel() for n,p in m.named_parameters() if pred is None or pred(n)))

def main():
    cnn, lstm = EpocaCNN(), SeqLSTM()
    # confere o formato da inferência
    emb = cnn.encode(torch.zeros(2, 1, 3000))
    assert emb.shape == (2, 128)
    assert lstm(emb.unsqueeze(1).repeat(1, 15, 1)).shape == (2, 15, 5)
    out = {
        "fonte": "classes instanciadas a partir da definição em codigo/redes78_nucleo.py (o módulo não foi importado, porque executa o treino)",
        "cnn_total": tot(cnn),
        "cnn_classificador": tot(cnn, lambda n: n.startswith("cls.")),
        "cnn_sem_classificador": tot(cnn, lambda n: not n.startswith("cls.")),
        "lstm_total": tot(lstm),
        "efetivo_inferencia_cnn_sem_cls_mais_lstm": tot(cnn, lambda n: not n.startswith("cls.")) + tot(lstm),
        "soma_redes_completas": tot(cnn)+tot(lstm),
        "cnn_por_bloco": {n: int(p.numel()) for n,p in cnn.named_parameters()},
        "lstm_por_bloco": {n: int(p.numel()) for n,p in lstm.named_parameters()},
    }
    dest = Path(__file__).resolve().parent.parent / "resultados/v371"
    dest.mkdir(exist_ok=True)
    (dest/"conta_parametros.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k:v for k,v in out.items() if not k.endswith("bloco")}, indent=2))

if __name__ == "__main__":
    main()
