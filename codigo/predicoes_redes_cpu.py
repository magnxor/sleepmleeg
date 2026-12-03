#!/usr/bin/env python3
"""Recarrega os checkpoints do Kaggle (CNN e LSTM por dobra), refaz a inferência em CPU nas mesmas
épocas e salva a previsão de cada época. Confere se as métricas globais batem com as do Kaggle."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
RAIZ = Path(__file__).resolve().parent.parent
CK = RAIZ / "resultados/semana2/kaggle/resultados_semana2/ckpts"
CLASSES = ["W", "N1", "N2", "N3", "REM"]; YMAP = {c: i for i, c in enumerate(CLASSES)}
FOLDS = {0: [13, 14, 16, 19], 1: [5, 8, 11, 17], 2: [0, 6, 10, 15], 3: [3, 4, 9, 12], 4: [1, 2, 7, 18]}
EMB, SEQ, B = 128, 15, 256
torch.set_num_threads(8)

class EpocaCNN(nn.Module):
    def __init__(self, n_classes=5, emb=EMB):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=50, stride=6), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(8, 8), nn.Dropout(0.5),
            nn.Conv1d(64, 128, kernel_size=8, stride=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(4, 4), nn.Dropout(0.5),
            nn.Conv1d(128, 128, kernel_size=8, stride=1), nn.BatchNorm1d(128), nn.ReLU())
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(128 * 6, emb), nn.ReLU(), nn.Dropout(0.5))
        self.cls = nn.Linear(emb, n_classes)
    def encode(self, x): return self.proj(self.features(x))
    def forward(self, x): return self.cls(self.encode(x))

class SeqLSTM(nn.Module):
    def __init__(self, emb=EMB, hidden=128, n_layers=2, n_classes=5, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(emb, hidden, num_layers=n_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout); self.cls = nn.Linear(hidden * 2, n_classes)
    def forward(self, s):
        o, _ = self.lstm(s); return self.cls(self.drop(o))

def janelas(registro, idx_epoca, mascara):
    out = []; ordem = np.arange(len(registro))
    for reg in np.unique(registro[mascara]):
        m = (registro == reg) & mascara
        pos = ordem[m][np.argsort(idx_epoca[m])]
        for i in range(0, len(pos) - SEQ + 1):
            bl = pos[i:i + SEQ]
            if np.all(np.diff(idx_epoca[bl]) == 1): out.append(bl)
    return np.asarray(out)

z = np.load(RAIZ / "dados/epocas_brutas_semana2.npz", allow_pickle=True)
X = z["X"]; mu = X.mean(1, keepdims=True); sd = X.std(1, keepdims=True); sd = np.where(sd < 1e-6, 1.0, sd)
Xz = ((X - mu) / sd).astype(np.float32); del X
y = np.array([YMAP[c] for c in z["y"]]); suj, reg, idx = z["sujeito"], z["registro"], z["idx_epoca"]
p_cnn = np.full(len(y), -1); p_lstm = np.full(len(y), -1)
ld = lambda p: torch.load(p, map_location="cpu", weights_only=False)["modelo"]
with torch.no_grad():
    for k, ss in FOLDS.items():
        te = np.isin(suj, ss); ite = np.where(te)[0]
        cnn = EpocaCNN(); cnn.load_state_dict(ld(CK / f"cnn_fold{k}.pt")); cnn.eval()
        emb = np.zeros((len(y), EMB), np.float32); lg = []
        for s in range(0, len(ite), B):
            xb = torch.from_numpy(Xz[ite[s:s + B]][:, None, :])
            e = cnn.encode(xb); emb[ite[s:s + B]] = e.numpy(); lg.append(cnn.cls(e).argmax(1).numpy())
        p_cnn[ite] = np.concatenate(lg)
        lstm = SeqLSTM(); lstm.load_state_dict(ld(CK / f"lstm_fold{k}.pt")); lstm.eval()
        jan = janelas(reg, idx, te); soma = np.zeros((len(y), 5)); cont = np.zeros(len(y))
        for s in range(0, len(jan), B):
            bt = jan[s:s + B]; out = lstm(torch.from_numpy(emb[bt])).numpy()
            for b, ix in enumerate(bt): soma[ix] += out[b]; cont[ix] += 1
        ok = te & (cont > 0); p_lstm[ok] = soma[ok].argmax(1)
        print("dobra", k, "ok", flush=True)
res = {}
for nome, p in (("CNN_epoca", p_cnn), ("LSTM_seq_cnn", p_lstm)):
    m = p >= 0
    res[nome] = {"cobertura": int(m.sum()), "acuracia": accuracy_score(y[m], p[m]),
                 "f1_macro": f1_score(y[m], p[m], average="macro"), "kappa": cohen_kappa_score(y[m], p[m])}
print(json.dumps(res, indent=1))
np.savez_compressed(RAIZ / "resultados/estatistica/predicoes_redes_cpu.npz", registro=reg.astype(str), idx_epoca=idx,
                    sujeito=suj, y=np.array(CLASSES)[y], cnn=np.array(CLASSES + ["?"])[p_cnn], lstm=np.array(CLASSES + ["?"])[p_lstm])
json.dump(res, open(RAIZ / "resultados/estatistica/conferencia_inferencia_cpu.json", "w"), indent=1)
