#!/usr/bin/env python3
"""Sleep-EDF-20: sensibilidade às lacunas deixadas pelo descarte de épocas de movimento e sem pontuação.
Reconstrói, a partir dos hipnogramas, a posição original de cada época mantida (mesma regra de pipeline_semana1.py:
corte de 30 min de vigília nas pontas; só rótulos de estágio) e marca as previsões "afetadas": aquelas cuja janela
de contexto (±r épocas) atravessa uma lacuna. Recalcula as métricas só nas previsões não afetadas
(r = 14, o alcance máximo da rede no modo agregado; vale também para os modelos de ±2 e ±7, por ser o mais restritivo).
Nada é treinado. Saída: resultados/v36/sensibilidade_lacunas.json"""
import json, glob
from pathlib import Path
import numpy as np, mne
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
mne.set_log_level("ERROR")
R = Path(__file__).resolve().parent.parent
MAPA = {"Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2", "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM"}
CL = ["W", "N1", "N2", "N3", "REM"]
z = np.load(R / "resultados/estatistica/predicoes_redes_cpu.npz", allow_pickle=True)
reg, idx, y = z["registro"].astype(str), z["idx_epoca"], z["y"].astype(str)
# posição original por registro
orig = np.zeros(len(reg), dtype=np.int64); gaps_total = 0
for r in np.unique(reg):
    h = glob.glob(str(R / f"dados/physionet-sleep-data/{r}*-Hypnogram.edf"))[0]
    psg = glob.glob(str(R / f"dados/physionet-sleep-data/{r}*-PSG.edf"))[0]
    ann = mne.read_annotations(h)
    sono = [i for i, d in enumerate(ann.description) if d in MAPA and MAPA[d] != "W"]
    ini = max(ann.onset[sono[0]] - 1800, 0)
    raw_dur = mne.io.read_raw_edf(psg, preload=False, infer_types=False, stim_channel="Event marker").times[-1]
    fim = min(ann.onset[sono[-1]] + ann.duration[sono[-1]] + 1800, raw_dur)
    ann.crop(ini, fim)
    pos, rot = [], []
    for o, d, de in zip(ann.onset, ann.duration, ann.description):
        if de in MAPA:
            for k in range(int(round(d / 30))):
                pos.append(int(round((o + 30 * k) / 30))); rot.append(MAPA[de])
    m = reg == r
    assert len(pos) == m.sum() and list(rot) == list(y[m][np.argsort(idx[m])]), f"{r}: reconstrução não bate ({len(pos)} vs {m.sum()})"
    o = np.empty(m.sum(), dtype=np.int64); o[np.argsort(idx[m])] = pos; orig[m] = o
print("reconstrução bate com os rótulos em todos os registros")
R_ = 14
afet = np.zeros(len(reg), dtype=bool); n_lac = 0
for r in np.unique(reg):
    m = np.where(reg == r)[0]; m = m[np.argsort(idx[m])]; po = orig[m]
    gap = np.where(np.diff(po) != 1)[0]   # lacuna entre posição j e j+1
    n_lac += len(gap)
    for j in gap:
        lo, hi = max(j + 1 - R_, 0), min(j + R_, len(m) - 1)   # épocas cujo contexto ±14 inclui j e j+1
        afet[m[lo:hi + 1]] = True
print("lacunas:", n_lac, "previsões afetadas (±14):", int(afet.sum()), f"{afet.mean()*100:.2f}%")
# previsões
P = {"CNN+LSTM agregada": z["lstm"].astype(str)}
pc = np.load(R / "resultados/v35/predicoes_janela_central.npz", allow_pickle=True)
assert (pc["registro"].astype(str) == reg).all() and (pc["idx_epoca"] == idx).all()
P["CNN+LSTM central"] = pc["central"].astype(str)
P["CNN (por época)"] = z["cnn"].astype(str)
def carga(f):
    d = np.load(R / f, allow_pickle=True); assert (d["registro"].astype(str) == reg).all() and (d["idx_epoca"] == idx).all(); return d["pred"].astype(str)
P["RF ±2"] = carga("resultados/estatistica/predicoes_RF_contexto_pm2.npz")
P["RF ±7"] = carga("resultados/sensibilidade_contexto/pred_RF_ctx7_base20.npz")
P["SVM RBF ±7"] = carga("resultados/sensibilidade_contexto/pred_SVM_RBF_ctx7_base20.npz")
P["SVM linear ±7"] = carga("resultados/sensibilidade_contexto/pred_SVM_linear_ctx7_base20.npz")
def met(p, m):
    return {"acuracia": accuracy_score(y[m], p[m]), "f1_macro": f1_score(y[m], p[m], average="macro", labels=CL), "kappa": cohen_kappa_score(y[m], p[m]),
            "f1_N1": float(f1_score(y[m], p[m], labels=["N1"], average=None)[0])}
tudo = np.ones(len(y), bool); lim = ~afet
res = {"n_total": int(len(y)), "n_afetadas_pm14": int(afet.sum()), "fracao_afetadas_pm14": float(afet.mean()), "n_lacunas": int(n_lac), "modelos": {}}
for nome, p in P.items():
    res["modelos"][nome] = {"todas": met(p, tudo), "sem_afetadas": met(p, lim), "somente_afetadas": met(p, afet)}
    a, b = res["modelos"][nome]["todas"], res["modelos"][nome]["sem_afetadas"]
    print(f"{nome:20s} F1m {a['f1_macro']:.4f}->{b['f1_macro']:.4f}  acc {a['acuracia']:.4f}->{b['acuracia']:.4f}  k {a['kappa']:.4f}->{b['kappa']:.4f}  N1 {a['f1_N1']:.4f}->{b['f1_N1']:.4f}")
# diferenças pareadas (CNN+LSTM agregada menos cada outro) nas duas amostras, com bootstrap por sujeito (semente 42, 10.000)
suj = z["sujeito"]; ss = np.unique(suj); rng = np.random.default_rng(42); B = rng.integers(0, len(ss), (10000, len(ss)))
def tabs(p, m):
    out = np.zeros((len(ss), 5, 5), np.int64); yi = np.searchsorted(CL, y)  # CL não é ordenada: usa dicionário
    d = {c: i for i, c in enumerate(CL)}; yi = np.array([d[v] for v in y]); pi = np.array([d[v] for v in p])
    for k, s in enumerate(ss):
        mm = m & (suj == s); np.add.at(out[k], (yi[mm], pi[mm]), 1)
    return out
def mets(M):
    tp = np.diagonal(M, axis1=-2, axis2=-1).astype(float); fp = M.sum(-2) - tp; fn = M.sum(-1) - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1); n = M.sum((-2, -1)); return f1.mean(-1), f1[..., 1]
ref = P["CNN+LSTM agregada"]; res["diferencas"] = {}
for amostra, m in (("todas", tudo), ("sem_afetadas", lim)):
    Tr = tabs(ref, m)
    for nome in ("RF ±2", "RF ±7", "SVM RBF ±7", "SVM linear ±7"):
        To = tabs(P[nome], m)
        dm = [];
        f_r, n_r = mets(Tr[B].sum(1)); f_o, n_o = mets(To[B].sum(1))
        f0r, n0r = mets(Tr.sum(0)); f0o, n0o = mets(To.sum(0))
        res["diferencas"][f"{nome}|{amostra}"] = {"f1_macro": {"dif": float(f0r - f0o), "ic95": np.percentile(f_r - f_o, [2.5, 97.5]).tolist()},
                                                  "f1_N1": {"dif": float(n0r - n0o), "ic95": np.percentile(n_r - n_o, [2.5, 97.5]).tolist()}}
        d = res["diferencas"][f"{nome}|{amostra}"]
        print(f"CNN+LSTM agr - {nome:14s} [{amostra:12s}] F1m {d['f1_macro']['dif']:+.4f} {np.round(d['f1_macro']['ic95'],4)}  N1 {d['f1_N1']['dif']:+.4f} {np.round(d['f1_N1']['ic95'],4)}")
(R / "resultados/v36").mkdir(exist_ok=True)
json.dump(res, open(R / "resultados/v36/sensibilidade_lacunas.json", "w"), indent=1, ensure_ascii=False)
