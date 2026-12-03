#!/usr/bin/env python3
"""Gera codigo/semana2_cnn_lstm_colab.ipynb (auto-contido para o Google Colab)."""
import json
from pathlib import Path

cells = []

def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})

def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": t.strip("\n")})

md("""
# TCC UFMA — Semana 2: CNN e LSTM (modelos separados)

**Aluno:** Mattheus Magno Santos Cunha · **Orientador:** Prof. Dr. Allan Kardec Duailibe Barros Filho

Este notebook treina **duas redes**, no **mesmo protocolo da Semana 1**, para comparar com o Random Forest e o SVM:

1. **CNN por época:** olha só os 30 segundos de EEG cru e diz o estágio (W, N1, N2, N3, REM).
2. **LSTM sobre sequências:** a CNN primeiro resume cada época em 128 números; a LSTM bidirecional vê cerca de 15 épocas seguidas (7,5 min) e aprende as *transições* típicas do sono.

Por que a LSTM não entra no sinal cru de 15 × 3000 = 45.000 pontos? Porque uma LSTM lida mal com sequências tão longas (o gradiente “some” no caminho) e o treino ficaria pesado na T4. Usar o resumo da CNN é a ideia do DeepSleepNet (Supratak et al., 2017), com uma diferença importante: **aqui as duas redes são avaliadas em separado**, como o Plano de Monografia pede (RF, SVM, CNN e LSTM).

**Como usar (Colab Pro, GPU T4):**
1. `Ambiente de execução` → `Alterar o tipo de ambiente de execução` → **GPU T4**.
2. Ajuste o seletor na célula abaixo, se quiser.
3. `Ambiente de execução` → `Executar tudo`.
4. No final, uma célula imprime um resumo para você colar no chat.

**Tempo estimado na T4** (20 sujeitos, depois do download):

| O que rodar | Dobras | Tempo aproximado |
|---|---|---|
| Só CNN | 5 (oficial) | 45–70 min |
| CNN + LSTM | 5 (oficial) | 1 h 15 min a 1 h 45 min |
| CNN + LSTM (teste) | 2 | 30–40 min |
| Preparação (1ª vez, download) | — | +10–15 min |

Se o tempo apertar: rode primeiro com `RODAR = "CNN"` e `N_FOLDS = 5`. Depois rode de novo com `RODAR = "LSTM"` (o notebook reaproveita a CNN salva de cada dobra, se ela já existir).
""")

md("""
## 0. Seletor — o que rodar
Altere só esta célula, se quiser. Deixe `N_FOLDS = 5` para o resultado oficial da monografia (as **mesmas** 5 dobras da Semana 1). Use `N_FOLDS = 2` só para testar se tudo funciona.
""")

code("""
# ===== SELETOR (altere aqui, se quiser) =====
RODAR = "ambas"      # "CNN"  ou  "LSTM"  ou  "ambas"
N_FOLDS = 5          # 5 = oficial (mesmo da Semana 1); 2 = teste rápido
SEQ_LEN = 15         # épocas por janela da LSTM (15 × 30 s = 7,5 min)
MAX_EPOCAS = 25      # máximo de passadas no treino (o early stopping costuma parar antes)
PACIENCIA = 5        # para se o F1-macro da validação não melhorar por 5 passadas
BATCH = 64
LR = 1e-3
EMB = 128            # tamanho do vetor que a CNN entrega para a LSTM
SEED = 42
N_SUJEITOS = 20      # os mesmos sujeitos 0..19 da Semana 1
# ============================================
print("RODAR =", RODAR, "| N_FOLDS =", N_FOLDS, "| SEQ_LEN =", SEQ_LEN)
""")

md("""
## 1. Instalar bibliotecas e conferir a GPU
O Colab já vem com PyTorch, NumPy, Pandas e scikit-learn. Só falta o **MNE** (leitura do EEG). Se a célula abaixo disser que **não há GPU**, volte e troque o ambiente para T4 antes de continuar.
""")

code("""
!pip install -q mne pooch
import torch, sys
print("PyTorch", torch.__version__, "| CUDA?", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("ATENÇÃO: está rodando em CPU. Vá em Ambiente de execução → Alterar o tipo → GPU T4.")
""")

md("""
## 2. Importações, pastas e o protocolo da Semana 1
Aqui ficam as escolhas que **não mudam**, para a comparação com RF e SVM ser justa: canal Fpz-Cz, filtro 0,3–35 Hz, épocas de 30 s, corte de 30 min de vigília, 5 classes AASM, semente 42 e **as mesmas dobras por sujeito**.
""")

code("""
import json, random, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
from mne.datasets.sleep_physionet.age import fetch_data

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)
mne.set_log_level("ERROR")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RAIZ = Path("/content/tcc")
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "resultados" / "semana2"
CKPT = SAIDA / "ckpts"
SAIDA.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

CANAL = "EEG Fpz-Cz"
EPOCA_S = 30.0
VIGILIA_MARGEM_MIN = 30
FILTRO = (0.3, 35.0)
MAPA_ROTULOS = {
    "Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
    "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM",
}
CLASSES = ["W", "N1", "N2", "N3", "REM"]
YMAP = {c: i for i, c in enumerate(CLASSES)}

# Dobras oficiais da Semana 1 (não recalcular)
FOLDS_TESTE = {
    0: [13, 14, 16, 19],
    1: [5, 8, 11, 17],
    2: [0, 6, 10, 15],
    3: [3, 4, 9, 12],
    4: [1, 2, 7, 18],
}
print("dispositivo:", DEVICE)
""")

md("""
## 3. Baixar a Sleep-EDF (mesmos 20 sujeitos)
Cada sujeito tem até 2 noites. O sujeito 13 tem só 1 noite — o aviso é normal. Na segunda execução, os arquivos já estarão no disco e esta célula é rápida.
""")

code("""
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pares = fetch_data(subjects=list(range(N_SUJEITOS)), recording=[1, 2],
                       path=str(DADOS), on_missing="warn")
print(len(pares), "noites baixadas")
""")

md("""
## 4. Ler o EEG e cortar em épocas de 30 s
Mesma rotina da Semana 1: um canal, filtro passa-faixa, corte da vigília longa, rótulos AASM. A diferença é que agora guardamos o **sinal cru** (3.000 amostras a 100 Hz), não só as features espectrais. Cada época é normalizada sozinha (média 0, desvio 1): isso não usa informação do teste, então não há vazamento.
""")

code("""
def sujeito_de(caminho):
    return int(Path(caminho).name[3:5])

def carregar_epocas(psg, hyp):
    raw = mne.io.read_raw_edf(psg, stim_channel="Event marker", infer_types=False, preload=False)
    raw.pick([CANAL]).load_data()
    raw.filter(*FILTRO, fir_design="firwin", verbose="ERROR")
    sfreq = raw.info["sfreq"]
    ann = mne.read_annotations(hyp)
    sono = [i for i, d in enumerate(ann.description)
            if d in MAPA_ROTULOS and MAPA_ROTULOS[d] != "W"]
    ini = max(ann.onset[sono[0]] - VIGILIA_MARGEM_MIN * 60, 0)
    fim = min(ann.onset[sono[-1]] + ann.duration[sono[-1]] + VIGILIA_MARGEM_MIN * 60, raw.times[-1])
    ann.crop(ini, fim)
    raw.set_annotations(ann, emit_warning=False)
    ids = {d: i for i, d in enumerate(MAPA_ROTULOS)}
    eventos, _ = mne.events_from_annotations(
        raw, event_id={d: ids[d] for d in ids if d in set(ann.description)},
        chunk_duration=EPOCA_S)
    ep = mne.Epochs(raw, eventos, tmin=0.0, tmax=EPOCA_S - 1.0 / sfreq,
                    baseline=None, preload=True, reject_by_annotation=False,
                    on_missing="ignore")
    inv = {v: MAPA_ROTULOS[k] for k, v in ids.items()}
    y = np.array([inv[c] for c in ep.events[:, 2]])
    X = ep.get_data(units="uV")[:, 0, :]
    return X, y, sfreq

def zscore_epoca(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)

def indices_fold(sujeito, k, exigir_todos=True):
    te = np.isin(sujeito, FOLDS_TESTE[k])
    tr = ~te
    assert not (set(sujeito[tr]) & set(sujeito[te])), "vazamento de sujeito"
    presentes = set(int(s) for s in sujeito[te])
    oficiais = set(FOLDS_TESTE[k])
    assert presentes <= oficiais, presentes - oficiais
    if exigir_todos:
        assert presentes == oficiais, oficiais - presentes
    return tr, te

def sujeitos_validacao(sujeitos_treino, n=2):
    \"\"\"Reserva os 2 maiores IDs do treino para o early stopping (reproduzível, por sujeito).\"\"\"
    uniq = sorted(set(int(s) for s in sujeitos_treino))
    val = uniq[-n:] if len(uniq) > n else uniq[-1:]
    treino = [s for s in uniq if s not in val]
    return treino, val

def janelas_sequencia(registro, idx_epoca, seq_len=SEQ_LEN, passo=1, mascara=None):
    n = len(registro)
    ordem = np.arange(n)
    janelas = []
    for reg in np.unique(registro):
        m = registro == reg
        if mascara is not None:
            m = m & mascara
        pos = ordem[m]
        pos = pos[np.argsort(idx_epoca[m])]
        if len(pos) < seq_len:
            continue
        # só janelas temporalmente contínuas
        for ini in range(0, len(pos) - seq_len + 1, passo):
            bloco = pos[ini:ini + seq_len]
            if np.all(np.diff(idx_epoca[bloco]) == 1):
                janelas.append(bloco)
    return np.asarray(janelas, dtype=np.int32) if janelas else np.zeros((0, seq_len), dtype=np.int32)
""")

md("""
## 5. Montar a tabela de épocas (sinal cru)
Percorre as 39 noites e empilha tudo. Confira se o total chega perto de **42.307** épocas (o número da Semana 1). Uma pequena diferença de 1 época pode aparecer por arredondamento de borda; uma diferença grande indica problema.
""")

code("""
cache = DADOS / "epocas_brutas_semana2.npz"
if cache.exists():
    z = np.load(cache, allow_pickle=True)
    X, y_str = z["X"], z["y"]
    sujeito, registro, idx_epoca = z["sujeito"], z["registro"], z["idx_epoca"]
    sfreq = float(z["sfreq"])
    print("cache:", cache)
else:
    Xs, ys, sujs, regs, idxs, sfreq = [], [], [], [], [], None
    for psg, hyp in pares:
        Xi, yi, sf = carregar_epocas(psg, hyp)
        sfreq = sf
        Xs.append(Xi.astype(np.float32)); ys.append(yi)
        sujs.append(np.full(len(yi), sujeito_de(psg), dtype=np.int32))
        regs.append(np.array([Path(psg).name[:7]] * len(yi)))
        idxs.append(np.arange(len(yi), dtype=np.int32))
        print(f"{Path(psg).name}: {len(yi)} épocas")
    X = np.concatenate(Xs); y_str = np.concatenate(ys)
    sujeito = np.concatenate(sujs); registro = np.concatenate(regs)
    idx_epoca = np.concatenate(idxs)
    np.savez_compressed(cache, X=X, y=y_str, sujeito=sujeito, registro=registro,
                        idx_epoca=idx_epoca, sfreq=np.array(sfreq))

Xz = zscore_epoca(X)
y = np.array([YMAP[c] for c in y_str], dtype=np.int64)
print(f"épocas={len(y)}  sujeitos={len(set(sujeito))}  noites={len(set(registro))}  "
      f"X={Xz.shape}  sfreq={sfreq}")
print("classes:", {c: int((y_str == c).sum()) for c in CLASSES})
assert sfreq == 100.0
assert Xz.shape[1] == 3000
""")

md("""
## 6. As duas redes
- **CNN:** três blocos convolucionais 1D (a janela grande do primeiro filtro, de 0,5 s, captura formas como fusos e ondas lentas). No fim, um vetor de 128 números e 5 notas (uma por classe).
- **LSTM bidirecional:** lê a sequência de vetores nos dois sentidos (passado e futuro próximo), como o especialista que olha as épocas vizinhas. Em cada posição ela prevê o estágio; na hora de avaliar, as previsões da mesma época em janelas diferentes são **média**das, para ficar uma previsão por época — igual ao RF e ao SVM.
""")

code("""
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
        # 3000 → 492 → 61 → 54 → 13 → 6 ; 128*6 = 768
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
        return self.cls(self.drop(out))  # (B, T, 5)


class EpocaDS(Dataset):
    def __init__(self, X, y, indices):
        self.X, self.y, self.idx = X, y, np.asarray(indices)
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]
        return torch.from_numpy(self.X[j][None, :]), torch.tensor(int(self.y[j]))


class SeqDS(Dataset):
    def __init__(self, emb, y, janelas):
        self.emb, self.y, self.jan = emb, y, janelas
    def __len__(self):
        return len(self.jan)
    def __getitem__(self, i):
        ix = self.jan[i]
        return torch.from_numpy(self.emb[ix]), torch.tensor(self.y[ix].copy())


def pesos_de_classe(y_idx, n=5):
    cont = np.bincount(y_idx, minlength=n).astype(np.float64)
    w = cont.sum() / (n * np.maximum(cont, 1.0))
    return torch.tensor(w, dtype=torch.float32)


def metricas(y_true, y_pred):
    return {
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=list(range(5)))),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "f1_por_classe": dict(zip(CLASSES, f1_score(y_true, y_pred, average=None, labels=list(range(5))).tolist())),
    }

print("CNN params:", sum(p.numel() for p in EpocaCNN().parameters()) / 1e3, "mil")
print("LSTM params:", sum(p.numel() for p in SeqLSTM().parameters()) / 1e3, "mil")
""")

md("""
## 7. Treino com early stopping e perda ponderada
- A **perda ponderada** dá mais peso às classes raras (N1), calculada só no treino da dobra.
- O **early stopping** olha o F1-macro em 2 sujeitos de validação (os 2 maiores IDs entre os 16 de treino). O teste **não** entra nessa decisão. Isso é uma diferença pequena em relação ao RF/SVM, que treinaram com os 16: aqui são 14 para treinar e 2 para parar. As 4 pessoas de teste de cada dobra continuam as mesmas da Semana 1.
""")

code("""
def treinar_cnn(idx_tr, idx_va, fold):
    caminho = CKPT / f"cnn_fold{fold}.pt"
    set_seed(SEED + fold)
    modelo = EpocaCNN().to(DEVICE)
    opt = torch.optim.Adam(modelo.parameters(), lr=LR)
    w = pesos_de_classe(y[idx_tr]).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=w)
    tr_loader = DataLoader(EpocaDS(Xz, y, idx_tr), batch_size=BATCH, shuffle=True, num_workers=2, drop_last=False)
    va_loader = DataLoader(EpocaDS(Xz, y, idx_va), batch_size=BATCH, shuffle=False, num_workers=2)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    melhor, espera, hist = -1.0, 0, []
    t0 = time.time()
    for ep in range(1, MAX_EPOCAS + 1):
        modelo.train(); perda_soma, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            ac = torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda") if hasattr(torch, "amp") else torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda")
            with ac:
                perda = crit(modelo(xb), yb)
            scaler.scale(perda).backward()
            scaler.step(opt); scaler.update()
            perda_soma += float(perda.item()) * len(yb); n += len(yb)
        # validação
        modelo.eval(); yt, yp = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                pred = modelo(xb.to(DEVICE)).argmax(1).cpu().numpy()
                yt.append(yb.numpy()); yp.append(pred)
        yt, yp = np.concatenate(yt), np.concatenate(yp)
        f1 = f1_score(yt, yp, average="macro", labels=list(range(5)))
        hist.append({"epoca": ep, "perda_treino": perda_soma / max(n, 1), "f1_val": float(f1)})
        print(f"  CNN dobra {fold} época {ep:02d}: perda={hist[-1]['perda_treino']:.3f}  F1-val={f1:.3f}")
        if f1 > melhor + 1e-4:
            melhor, espera = f1, 0
            torch.save({"modelo": modelo.state_dict(), "f1_val": f1, "epoca": ep}, caminho)
        else:
            espera += 1
            if espera >= PACIENCIA:
                print(f"  early stopping na época {ep} (melhor F1-val={melhor:.3f})")
                break
    modelo.load_state_dict(torch.load(caminho, map_location=DEVICE)["modelo"])
    return modelo, hist, time.time() - t0


@torch.no_grad()
def prever_cnn(modelo, indices):
    modelo.eval()
    loader = DataLoader(EpocaDS(Xz, y, indices), batch_size=BATCH, shuffle=False)
    pred = np.empty(len(indices), dtype=np.int64)
    i = 0
    for xb, _ in loader:
        p = modelo(xb.to(DEVICE)).argmax(1).cpu().numpy()
        pred[i:i+len(p)] = p; i += len(p)
    return pred


@torch.no_grad()
def embeddings_cnn(modelo, indices=None):
    modelo.eval()
    if indices is None:
        indices = np.arange(len(y))
    loader = DataLoader(EpocaDS(Xz, y, indices), batch_size=BATCH, shuffle=False)
    outs = []
    for xb, _ in loader:
        outs.append(modelo.encode(xb.to(DEVICE)).cpu().numpy())
    emb = np.zeros((len(y), EMB), dtype=np.float32)
    emb[np.asarray(indices)] = np.concatenate(outs)
    return emb


def treinar_lstm(emb, mascara_tr, mascara_va, fold):
    caminho = CKPT / f"lstm_fold{fold}.pt"
    set_seed(SEED + 100 + fold)
    jan_tr = janelas_sequencia(registro, idx_epoca, SEQ_LEN, 1, mascara_tr)
    jan_va = janelas_sequencia(registro, idx_epoca, SEQ_LEN, 1, mascara_va)
    modelo = SeqLSTM().to(DEVICE)
    opt = torch.optim.Adam(modelo.parameters(), lr=LR)
    # pesos pelas épocas de treino (não pelas janelas)
    w = pesos_de_classe(y[np.where(mascara_tr)[0]]).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=w)
    tr_loader = DataLoader(SeqDS(emb, y, jan_tr), batch_size=BATCH, shuffle=True, num_workers=2)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    melhor, espera, hist = -1.0, 0, []
    t0 = time.time()
    for ep in range(1, MAX_EPOCAS + 1):
        modelo.train(); perda_soma, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)  # yb: (B, T)
            opt.zero_grad(set_to_none=True)
            ac = torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda") if hasattr(torch, "amp") else torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda")
            with ac:
                logits = modelo(xb)
                perda = crit(logits.reshape(-1, 5), yb.reshape(-1))
            scaler.scale(perda).backward()
            scaler.step(opt); scaler.update()
            perda_soma += float(perda.item()) * len(yb); n += len(yb)
        pred_va, ok = prever_lstm(modelo, emb, jan_va, len(y))
        m = ok & mascara_va
        f1 = f1_score(y[m], pred_va[m], average="macro", labels=list(range(5))) if m.any() else 0.0
        hist.append({"epoca": ep, "perda_treino": perda_soma / max(n, 1), "f1_val": float(f1)})
        print(f"  LSTM dobra {fold} época {ep:02d}: perda={hist[-1]['perda_treino']:.3f}  F1-val={f1:.3f}")
        if f1 > melhor + 1e-4:
            melhor, espera = f1, 0
            torch.save({"modelo": modelo.state_dict(), "f1_val": f1, "epoca": ep}, caminho)
        else:
            espera += 1
            if espera >= PACIENCIA:
                print(f"  early stopping na época {ep} (melhor F1-val={melhor:.3f})")
                break
    modelo.load_state_dict(torch.load(caminho, map_location=DEVICE)["modelo"])
    return modelo, hist, time.time() - t0


@torch.no_grad()
def prever_lstm(modelo, emb, janelas, n_epocas):
    soma = np.zeros((n_epocas, 5), dtype=np.float64)
    conta = np.zeros(n_epocas, dtype=np.int32)
    modelo.eval()
    for start in range(0, len(janelas), BATCH):
        batch = janelas[start:start + BATCH]
        logits = modelo(torch.from_numpy(emb[batch]).to(DEVICE)).float().cpu().numpy()
        for b, ix in enumerate(batch):
            soma[ix] += logits[b]
            conta[ix] += 1
    ok = conta > 0
    pred = np.zeros(n_epocas, dtype=np.int64)
    pred[ok] = soma[ok].argmax(1)
    return pred, ok

print("funções de treino prontas")
""")

md("""
## 8. Rodar as dobras (por sujeito)
Em cada dobra: 4 pessoas no teste (iguais às da Semana 1), 2 no early stopping e 14 no treino. O `assert` interrompe se algum sujeito vazar. Comece pelo café: esta é a célula longa.
""")

code("""
t_inicio = time.time()
dobras_a_rodar = list(range(N_FOLDS))
pred_cnn = np.full(len(y), -1, dtype=np.int64)
pred_lstm = np.full(len(y), -1, dtype=np.int64)
ok_lstm = np.zeros(len(y), dtype=bool)
hist_cnn, hist_lstm, tempos = {}, {}, {"cnn": [], "lstm": []}
suj_teste_usados = []

for k in dobras_a_rodar:
    tr, te = indices_fold(sujeito, k, exigir_todos=True)
    suj_tr_todos = sorted(set(int(s) for s in sujeito[tr]))
    suj_fit, suj_va = sujeitos_validacao(suj_tr_todos, n=2)
    m_fit = np.isin(sujeito, suj_fit)
    m_va = np.isin(sujeito, suj_va)
    print(f"\\n=== Dobra {k} | teste={FOLDS_TESTE[k]} | val={suj_va} | treino={suj_fit} ===")
    suj_teste_usados.extend(FOLDS_TESTE[k])
    idx_fit, idx_va, idx_te = np.where(m_fit)[0], np.where(m_va)[0], np.where(te)[0]

    cnn_path = CKPT / f"cnn_fold{k}.pt"
    precisa_cnn = (RODAR in ("CNN", "ambas")) or (RODAR == "LSTM" and not cnn_path.exists())
    if precisa_cnn:
        cnn, hist_cnn[k], dt = treinar_cnn(idx_fit, idx_va, k)
        tempos["cnn"].append(dt)
    else:
        cnn = EpocaCNN().to(DEVICE)
        cnn.load_state_dict(torch.load(cnn_path, map_location=DEVICE)["modelo"])
        hist_cnn[k] = []
        print("  CNN reaproveitada do checkpoint", cnn_path.name)

    if RODAR in ("CNN", "ambas"):
        pred_cnn[idx_te] = prever_cnn(cnn, idx_te)
        m = metricas(y[idx_te], pred_cnn[idx_te])
        print(f"  CNN teste: acc={m['acuracia']:.3f}  F1={m['f1_macro']:.3f}  kappa={m['kappa']:.3f}")

    if RODAR in ("LSTM", "ambas"):
        emb = embeddings_cnn(cnn)  # encoder congelado
        lstm, hist_lstm[k], dt = treinar_lstm(emb, m_fit, m_va, k)
        tempos["lstm"].append(dt)
        jan_te = janelas_sequencia(registro, idx_epoca, SEQ_LEN, 1, te)
        p, ok = prever_lstm(lstm, emb, jan_te, len(y))
        pred_lstm[idx_te] = p[idx_te]
        ok_lstm[idx_te] = ok[idx_te]
        msk = te & ok_lstm
        m = metricas(y[msk], pred_lstm[msk])
        print(f"  LSTM teste: acc={m['acuracia']:.3f}  F1={m['f1_macro']:.3f}  kappa={m['kappa']:.3f}  cobertura={msk.sum()}/{te.sum()}")

print(f"\\ntempo de treino (s): CNN={sum(tempos['cnn']):.0f}  LSTM={sum(tempos['lstm']):.0f}  "
      f"total={time.time()-t_inicio:.0f}")
""")

md("""
## 9. Métricas, matrizes de confusão e tabela comparativa
As métricas são **globais** (todas as previsões fora da dobra juntas), iguais às da Semana 1. Se você rodou menos de 5 dobras, o número **não** é o oficial — a célula de resumo avisa.
""")

code("""
def salvar_matriz(y_true, y_pred, nome):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    pd.DataFrame(cm, index=[f"real_{c}" for c in CLASSES],
                 columns=[f"prev_{c}" for c in CLASSES]).to_csv(SAIDA / f"matriz_confusao_{nome}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=axs[0], cmap="Blues", colorbar=False, values_format="d")
    axs[0].set_title(f"{nome}: contagens"); axs[0].set_xlabel("Previsto"); axs[0].set_ylabel("Real (especialista)")
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ConfusionMatrixDisplay(cmn, display_labels=CLASSES).plot(ax=axs[1], cmap="Blues", colorbar=False, values_format=".2f")
    axs[1].set_title(f"{nome}: normalizada por linha (recall)"); axs[1].set_xlabel("Previsto"); axs[1].set_ylabel("")
    fig.tight_layout(); fig.savefig(SAIDA / f"matriz_confusao_{nome}.png", dpi=150); plt.show()
    (SAIDA / f"relatorio_classificacao_{nome}.txt").write_text(
        classification_report(y_true, y_pred, target_names=CLASSES, digits=3))


def resumo_modelo(nome, pred, mascara):
    yt, yp = y[mascara], pred[mascara]
    r = metricas(yt, yp)
    r["modelo"] = nome
    r["n_epocas_avaliadas"] = int(mascara.sum())
    salvar_matriz(yt, yp, nome)
    print(nome, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "f1_por_classe"})
    print(" F1 por classe:", {c: round(v, 4) for c, v in r["f1_por_classe"].items()})
    return r

resultados = []
oficial = (N_FOLDS == 5)
mascara_cnn = pred_cnn >= 0
mascara_lstm = (pred_lstm >= 0) & ok_lstm
if RODAR in ("CNN", "ambas") and mascara_cnn.any():
    resultados.append(resumo_modelo("CNN_epoca", pred_cnn, mascara_cnn))
if RODAR in ("LSTM", "ambas") and mascara_lstm.any():
    resultados.append(resumo_modelo("LSTM_seq_cnn", pred_lstm, mascara_lstm))

linhas = []
for r in resultados:
    linhas.append({"modelo": r["modelo"], "oficial_5_dobras": oficial,
                   "n_epocas": r["n_epocas_avaliadas"],
                   "acuracia": r["acuracia"], "f1_macro": r["f1_macro"], "kappa": r["kappa"],
                   **{f"f1_{c}": v for c, v in r["f1_por_classe"].items()}})
tabela = pd.DataFrame(linhas)
tabela.to_csv(SAIDA / "metricas_cnn_lstm.csv", index=False, float_format="%.4f")
from IPython.display import display
display(tabela.round(4) if len(tabela) else "Nenhum modelo foi avaliado.")
if not oficial:
    print("ATENÇÃO: N_FOLDS != 5. Estes números são de teste, não vão para a monografia.")
""")

md("""
## 10. Hipnograma de exemplo
Um hipnograma é a “curva” dos estágios ao longo da noite. Abaixo: o especialista, a CNN e (se existir) a LSTM, numa noite de teste. Serve para a monografia e para a arguição: mostre onde a rede acerta o ciclo e onde o N1/REM ainda se confunde.
""")

code("""
# escolhe a primeira noite cujo sujeito está numa dobra realmente avaliada
regs_ok = []
for reg in np.unique(registro):
    m = registro == reg
    if RODAR in ("CNN", "ambas") and np.all(pred_cnn[m] >= 0):
        regs_ok.append(reg)
        break
if not regs_ok:
    print("Sem noite prevista ainda.")
else:
    reg = regs_ok[0]
    m = registro == reg
    ordem = np.argsort(idx_epoca[m])
    yt = y[m][ordem]
    eixos = np.arange(len(yt)) * 0.5 / 60  # horas a partir do início recortado
    fig, ax = plt.subplots(figsize=(12, 3.6))
    mapa_inv = list(range(5))
    ax.step(eixos, yt, where="mid", label="Especialista", linewidth=1.8)
    if np.all(pred_cnn[m] >= 0):
        ax.step(eixos, pred_cnn[m][ordem], where="mid", label="CNN", linewidth=1.2, alpha=0.85)
    if RODAR in ("LSTM", "ambas") and np.all(ok_lstm[m]):
        ax.step(eixos, pred_lstm[m][ordem], where="mid", label="LSTM", linewidth=1.2, alpha=0.85)
    ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel("Tempo (horas, após o corte de vigília)")
    ax.set_title(f"Hipnograma: {reg} (sujeito {int(sujeito[m][0])})")
    ax.legend(loc="upper right"); ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(SAIDA / f"hipnograma_{reg}.png", dpi=150)
    plt.show()
    print("salvo em", SAIDA / f"hipnograma_{reg}.png")
""")

md("""
## 11. Salvar JSON e imprimir o resumo para colar no chat
No painel de arquivos do Colab, baixe a pasta `/content/tcc/resultados/semana2` (ou o zip). Cole o texto da última célula no chat para eu atualizar a monografia e o Notion com os números **reais** da CNN e da LSTM.
""")

code("""
meta = {
    "modelo_rodado": RODAR, "n_folds": N_FOLDS, "oficial_5_dobras": oficial,
    "seq_len": SEQ_LEN, "semente": SEED, "dispositivo": str(DEVICE),
    "n_sujeitos": int(len(set(sujeito))), "n_epocas": int(len(y)),
    "folds_teste": {str(k): FOLDS_TESTE[k] for k in dobras_a_rodar},
    "validacao": "2 sujeitos de treino (maiores IDs) para early stopping; teste = dobras da Semana 1",
    "cnn": "Conv1d 64/k50/s6 + pool8 + Conv 128/k8 + pool4 + Conv 128/k8 + FC 128; perda ponderada; AMP",
    "lstm": "BiLSTM 2 camadas, hidden 128, sobre embeddings 128 da CNN congelada; janela 15; média dos logits",
    "tempos_s": {"cnn": tempos["cnn"], "lstm": tempos["lstm"], "total": time.time() - t_inicio},
    "resultados": resultados,
}
(SAIDA / "resultados_cnn_lstm.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float))
import shutil
zip_path = shutil.make_archive("/content/resultados_semana2_redes", "zip", SAIDA)
print("JSON e zip:", SAIDA / "resultados_cnn_lstm.json", zip_path)

print("\\n" + "=" * 72)
print("RESUMO PARA COLAR NO CHAT (não edite os números)")
print("=" * 72)
print(f"RODAR={RODAR}  N_FOLDS={N_FOLDS}  oficial_5_dobras={oficial}  GPU={DEVICE}")
print(f"épocas={len(y)}  sujeitos={len(set(sujeito))}  SEQ_LEN={SEQ_LEN}  seed={SEED}")
print(f"tempo_total_s={time.time()-t_inicio:.1f}  tempo_cnn_s={sum(tempos['cnn']):.1f}  tempo_lstm_s={sum(tempos['lstm']):.1f}")
for r in resultados:
    f1c = " ".join(f"{c}={r['f1_por_classe'][c]:.4f}" for c in CLASSES)
    print(f"{r['modelo']}: acc={r['acuracia']:.4f}  f1_macro={r['f1_macro']:.4f}  "
          f"kappa={r['kappa']:.4f}  n={r['n_epocas_avaliadas']}  F1[{f1c}]")
if not oficial:
    print("AVISO: N_FOLDS != 5, então estes números NÃO são o resultado oficial da monografia.")
print("=" * 72)
""")

# --- gravar ---
nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(cells):
    src = c["source"]
    lines = src.split("\n")
    # nbformat: source is a list of lines, last without forced extra except we add \\n to all but last
    c2 = dict(c)
    c2["id"] = f"c{i:02d}"
    if lines:
        c2["source"] = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
    else:
        c2["source"] = []
    nb["cells"].append(c2)

out = Path(__file__).with_name("semana2_cnn_lstm_colab.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("escrito", out, "células", len(nb["cells"]))
