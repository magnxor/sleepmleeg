#!/usr/bin/env python3
"""Sleep-EDF-20: CNN+BiLSTM avaliada de três modos, com os MESMOS pesos (checkpoints do Kaggle), dobras e semente 42.
  agregada : logits de todas as janelas de 15 épocas que contêm a época são somados (forma usada na monografia)
  central  : cada época é prevista só pela saída da LSTM na posição central (8ª) de uma janela; as 7 primeiras e as
             7 últimas épocas de cada trecho contíguo usam a janela das pontas (primeira/última), na posição em que estão
  central_estrita : só as épocas que são centro de alguma janela (descarta 7 + 7 por trecho)
Nada é treinado. Saída: resultados/v35/janela_central.json
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
sys.argv = sys.argv[:1]
RAIZ = Path(__file__).resolve().parent.parent
src = open(RAIZ / "codigo/predicoes_redes_cpu.py").read()
# reaproveita as definições (modelos, janelas, dados) do script de inferência, sem a parte que grava arquivos
corte = src.index("p_cnn = np.full")
exec(src[:corte])
C = SEQ // 2
agg = np.full(len(y), -1); cen = np.full(len(y), -1); est = np.full(len(y), -1)
ld = lambda p: torch.load(p, map_location="cpu", weights_only=False)["modelo"]
with torch.no_grad():
    for k, ss in FOLDS.items():
        te = np.isin(suj, ss); ite = np.where(te)[0]
        cnn = EpocaCNN(); cnn.load_state_dict(ld(CK / f"cnn_fold{k}.pt")); cnn.eval()
        emb = np.zeros((len(y), EMB), np.float32)
        for s in range(0, len(ite), B):
            emb[ite[s:s + B]] = cnn.encode(torch.from_numpy(Xz[ite[s:s + B]][:, None, :])).numpy()
        lstm = SeqLSTM(); lstm.load_state_dict(ld(CK / f"lstm_fold{k}.pt")); lstm.eval()
        jan = janelas(reg, idx, te)
        soma = np.zeros((len(y), 5)); cont = np.zeros(len(y))
        lg_cen = np.full((len(y), 5), np.nan); lg_cen_est = np.full((len(y), 5), np.nan)
        # saída por janela
        saidas = []
        for s in range(0, len(jan), B):
            bt = jan[s:s + B]; out = lstm(torch.from_numpy(emb[bt])).numpy(); saidas.append(out)
        saidas = np.concatenate(saidas)
        for j, bl in enumerate(jan):
            soma[bl] += saidas[j]; cont[bl] += 1
            lg_cen_est[bl[C]] = saidas[j][C]
        # central: para cada época, usa a janela em que ela ocupa a posição mais próxima do centro
        melhor = np.full(len(y), 99.0)
        for j, bl in enumerate(jan):
            for pos, e in enumerate(bl):
                d = abs(pos - C)
                if d < melhor[e]: melhor[e] = d; lg_cen[e] = saidas[j][pos]
        ok = te & (cont > 0)
        agg[ok] = soma[ok].argmax(1)
        cen[ok] = lg_cen[ok].argmax(1)
        oe = te & ~np.isnan(lg_cen_est[:, 0]); est[oe] = lg_cen_est[oe].argmax(1)
        print("dobra", k, "ok", flush=True)

def metr(p, m):
    return {"n": int(m.sum()), "acuracia": accuracy_score(y[m], p[m]), "f1_macro": f1_score(y[m], p[m], average="macro"),
            "kappa": cohen_kappa_score(y[m], p[m]), "f1_N1": float(f1_score(y[m], p[m], average=None, labels=[1])[0])}

m_all = agg >= 0; m_est = est >= 0
res = {"agregada_todas": metr(agg, m_all), "central_todas": metr(cen, m_all),
       "agregada_subconjunto_central": metr(agg, m_est), "central_estrita_subconjunto": metr(est, m_est)}
# por dobra (central_todas vs agregada_todas)
pd_ = {}
for k, ss in FOLDS.items():
    m = m_all & np.isin(suj, ss)
    pd_[k] = {"agregada": metr(agg, m), "central": metr(cen, m)}
res["por_dobra"] = pd_
# bootstrap por sujeito (10.000, semente 42) da diferença central - agregada, e agregada/central - RF+ctx ±2
rf = np.load(RAIZ / "resultados/estatistica/predicoes_RF_contexto_pm2.npz", allow_pickle=True)
ordem_rf = {(r, i): n for n, (r, i) in enumerate(zip(rf["registro"], rf["idx_epoca"]))}
perm = np.array([ordem_rf[(r, i)] for r, i in zip(reg.astype(str), idx)])
rfp = np.array([CLASSES.index(c) for c in rf["pred"][perm]])
sujs = np.unique(suj)
def cm_por_suj(p, m):
    return {s: confusion_matrix(y[m & (suj == s)], p[m & (suj == s)], labels=range(5)) for s in sujs}
CM = {"agg": cm_por_suj(agg, m_all), "cen": cm_por_suj(cen, m_all), "rf": cm_por_suj(rfp, m_all)}
def metr_cm(cm):
    tp = np.diag(cm); pr = tp / np.maximum(cm.sum(0), 1); rc = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0)
    n = cm.sum(); po = tp.sum() / n; pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return po, f1.mean(), (po - pe) / (1 - pe), f1[1]
rng = np.random.default_rng(42); Bs = 10000; difs = {"cen-agg": [], "cen-rf": [], "agg-rf": []}
mat = {k: np.stack([CM[k][s] for s in sujs]) for k in CM}
for _ in range(Bs):
    ix = rng.integers(0, len(sujs), len(sujs))
    mm = {k: metr_cm(mat[k][ix].sum(0)) for k in mat}
    for nome, (a, b) in {"cen-agg": ("cen", "agg"), "cen-rf": ("cen", "rf"), "agg-rf": ("agg", "rf")}.items():
        difs[nome].append(np.array(mm[a]) - np.array(mm[b]))
boot = {}
for nome, v in difs.items():
    v = np.array(v)
    boot[nome] = {met: {"ic95": [float(np.percentile(v[:, j], 2.5)), float(np.percentile(v[:, j], 97.5))]} for j, met in enumerate(["acuracia", "f1_macro", "kappa", "f1_N1"])}
    pt = {"cen-agg": (cen, agg), "cen-rf": (cen, rfp), "agg-rf": (agg, rfp)}[nome]
    a, b = metr(pt[0], m_all), metr(pt[1], m_all)
    for met in boot[nome]: boot[nome][met]["dif_observada"] = a[met] - b[met]
res["bootstrap_sujeito"] = boot
Path(RAIZ / "resultados/v35").mkdir(exist_ok=True, parents=True)
json.dump(res, open(RAIZ / "resultados/v35/janela_central.json", "w"), indent=1, ensure_ascii=False)
for k in ("agregada_todas", "central_todas", "agregada_subconjunto_central", "central_estrita_subconjunto"):
    print(k, {a: round(b, 4) for a, b in res[k].items()})
print(json.dumps(boot, indent=1))
