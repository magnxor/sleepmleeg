@APÊNDICE A – TRECHO PRINCIPAL DO CÓDIGO
O código completo está no repositório público https://github.com/magnxor/sleepmleeg (CUNHA, 2026), com o README, a ordem dos scripts e as tabelas de resultados. Este apêndice reproduz, sem alterar o código, três trechos: a extração das 19 características, do script pipeline_semana1.py; as duas redes neurais e os pesos de classe; e o laço de treino da CNN com parada antecipada. Os dois últimos vêm do notebook semana2_cnn_lstm_kaggle.ipynb. Os dois arquivos ficam na pasta codigo do repositório.
A.1 Extração das 19 características por época
```
def features(X, sfreq):
    f, psd = welch(X, fs=sfreq, nperseg=int(4 * sfreq), noverlap=int(2 * sfreq), axis=-1)
    m_tot = (f >= 0.5) & (f <= 30)
    total = psd[:, m_tot].sum(axis=1)
    F = {}
    for nome, (lo, hi) in BANDAS.items():
        m = (f >= lo) & (f < hi)
        F[f"pot_rel_{nome}"] = psd[:, m].sum(axis=1) / total
    F["log_pot_total"] = np.log10(total)
    F["razao_teta_delta"] = F["pot_rel_teta"] / F["pot_rel_delta"]
    F["razao_alfa_teta"] = F["pot_rel_alfa"] / F["pot_rel_teta"]
    F["razao_beta_delta"] = F["pot_rel_beta"] / F["pot_rel_delta"]
    cum = np.cumsum(psd[:, m_tot], axis=1) / total[:, None]
    fz = f[m_tot]
    F["freq_mediana"] = fz[np.argmax(cum >= 0.5, axis=1)]
    F["freq_borda95"] = fz[np.argmax(cum >= 0.95, axis=1)]
    # estatísticas no tempo
    F["media"] = X.mean(1); F["desvio"] = X.std(1)
    F["assimetria"] = skew(X, axis=1); F["curtose"] = kurtosis(X, axis=1)
    F["pico_a_pico"] = np.ptp(X, axis=1)
    d1 = np.diff(X, axis=1); d2 = np.diff(d1, axis=1)
    mob = np.sqrt(d1.var(1) / X.var(1))
    F["hjorth_mobilidade"] = mob
    F["hjorth_complexidade"] = np.sqrt(d2.var(1) / d1.var(1)) / mob
    F["cruzamentos_zero"] = (np.diff(np.sign(X - X.mean(1, keepdims=True)), axis=1) != 0).sum(1) / X.shape[1]
    return pd.DataFrame(F)
```
A soma `psd[:, m].sum(axis=1)` não multiplica pela resolução $\Delta f = 0,25$ Hz, embora a equação (2) a inclua. O fator se cancela nas potências relativas, nas razões e nas frequências de corte. No logaritmo da potência total, o código calcula $\log_{10}$ da soma dos valores da PSD, sem $\Delta f$. Isso equivale a $\log_{10}(P_{\mathrm{tot}})-\log_{10}(0,25)=\log_{10}(P_{\mathrm{tot}})+0,60206$, e não a somar $\log_{10}(0,25)$. A constante é a mesma em todas as épocas e não tem efeito prático sobre o Random Forest nem sobre o SVM com padronização. A função welch do SciPy, na configuração padrão e para sinal real, devolve a PSD unilateral (fator 2 nas frequências positivas, com exceção de 0 Hz e da Nyquist).

A.2 Arquiteturas da CNN e da BiLSTM e pesos de classe
```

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
```
A.3 Laço de treino da CNN com parada antecipada
```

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
            torch.save({"modelo": modelo.state_dict(), "f1_val": float(f1), "epoca": int(ep)}, caminho)
        else:
            espera += 1
            if espera >= PACIENCIA:
                print(f"  early stopping na época {ep} (melhor F1-val={melhor:.3f})")
                break
    modelo.load_state_dict(carregar_ckpt(caminho)["modelo"])
    return modelo, hist, time.time() - t0
```
