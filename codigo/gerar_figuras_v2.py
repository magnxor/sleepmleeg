#!/usr/bin/env python3
"""Gera as figuras da monografia v2 a partir dos dados e resultados reais do projeto."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from scipy.signal import welch
from matplotlib.ticker import ScalarFormatter
class Virgula(ScalarFormatter):
    """Rótulos dos eixos com vírgula decimal (padrão brasileiro)."""
    def __call__(self, x, pos=None):
        s = super().__call__(x, pos)
        if re.fullmatch(r"[-−]?\d{4,}", s):  # separador de milhar
            s = f"{int(s.replace('−', '-')):,}".replace(",", ".").replace("-", "−")
            return s
        return s.replace(".", ",")
def virgula(fig):
    for ax in fig.axes:
        for eixo in (ax.xaxis, ax.yaxis):
            if type(eixo.get_major_formatter()) is ScalarFormatter: eixo.set_major_formatter(Virgula())
R = Path(__file__).resolve().parent.parent
RES = R / "resultados"; K = RES / "semana2/kaggle/resultados_semana2"; EST = RES / "estatistica"
OUT = R / "figuras"; OUT.mkdir(exist_ok=True)
CL = ["W", "N1", "N2", "N3", "REM"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
COR = {"W": "#e69f00", "N1": "#56b4e9", "N2": "#009e73", "N3": "#0072b2", "REM": "#cc79a7"}
def salva(fig, nome): virgula(fig); fig.savefig(OUT / nome); plt.close(fig); print("ok", nome)

def caixa(ax, x, y, w, h, txt, cor="#eaf2fb", fs=9):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02", fc=cor, ec="#333", lw=1))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs)
def seta(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333"))

# 1 fluxograma
fig, ax = plt.subplots(figsize=(7.2, 8.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 13); ax.axis("off")
caixa(ax, 5, 12.3, 7.5, 0.8, "Sleep-EDF Expanded – Sleep Cassette\n20 sujeitos (0–19), 39 noites, canal Fpz-Cz a 100 Hz")
caixa(ax, 5, 11.0, 7.5, 0.8, "Filtro FIR passa-faixa 0,3–35 Hz; corte da vigília a 30 min\nantes e depois do sono")
caixa(ax, 5, 9.7, 7.5, 0.8, "Épocas de 30 s; R&K → AASM (S3+S4 = N3; M e ? descartados)\n42.307 épocas")
caixa(ax, 2.6, 8.1, 4.2, 1.0, "19 características por época\n(Welch, razões, estatísticas,\nHjorth) e contexto ±2 (95)", "#fdf1dc")
caixa(ax, 7.4, 8.1, 4.2, 1.0, "Sinal bruto (3.000 amostras)\nnormalizado por época\n(escore z)", "#fdf1dc")
caixa(ax, 2.6, 6.4, 4.2, 1.0, "Random Forest\nSVM linear e SVM RBF", "#e3f4e8")
caixa(ax, 7.4, 6.4, 4.2, 1.0, "CNN 1D por época\nCNN + BiLSTM (15 épocas)", "#e3f4e8")
caixa(ax, 5, 4.7, 7.5, 0.9, "GroupKFold por sujeito (5 dobras, 4 sujeitos de teste por dobra)\nredes: 2 sujeitos do treino reservados para validação")
caixa(ax, 5, 3.2, 7.5, 0.9, "Métricas no conjunto de teste: acurácia, F1 por classe,\nF1-macro, kappa de Cohen, matriz de confusão")
caixa(ax, 5, 1.7, 7.5, 0.9, "Comparação: médias por dobra, testes pareados (Wilcoxon, t)\ne bootstrap por sujeito (IC95%)")
for y0, y1 in ((11.9, 11.4), (10.6, 10.1)): seta(ax, 5, y0, 5, y1)
seta(ax, 4, 9.3, 2.8, 8.6); seta(ax, 6, 9.3, 7.2, 8.6); seta(ax, 2.6, 7.6, 2.6, 6.9); seta(ax, 7.4, 7.6, 7.4, 6.9)
seta(ax, 2.6, 5.9, 4, 5.15); seta(ax, 7.4, 5.9, 6, 5.15); seta(ax, 5, 4.25, 5, 3.65); seta(ax, 5, 2.75, 5, 2.15)
salva(fig, "f01_fluxograma.png")

# 2 sistema 10-20 (vista superior esquemática)
pos = {"Fpz": (0, .9), "Fp1": (-.28, .86), "Fp2": (.28, .86), "F7": (-.73, .53), "F3": (-.38, .47), "Fz": (0, .45),
       "F4": (.38, .47), "F8": (.73, .53), "T3": (-.9, 0), "C3": (-.45, 0), "Cz": (0, 0), "C4": (.45, 0), "T4": (.9, 0),
       "T5": (-.73, -.53), "P3": (-.38, -.47), "Pz": (0, -.45), "P4": (.38, -.47), "T6": (.73, -.53),
       "O1": (-.28, -.86), "Oz": (0, -.9), "O2": (.28, -.86)}
fig, ax = plt.subplots(figsize=(4.8, 5)); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Circle((0, 0), 1, fill=False, lw=1.5)); ax.plot([-.1, 0, .1], [.99, 1.12, .99], "k", lw=1.5)
ax.plot([-1, -1.06, -1.06, -1], [.15, .1, -.1, -.15], "k", lw=1.2); ax.plot([1, 1.06, 1.06, 1], [.15, .1, -.1, -.15], "k", lw=1.2)
for n, (x, y) in pos.items():
    d = n in ("Fpz", "Cz")
    ax.add_patch(Circle((x, y), .085, fc="#0072b2" if d else "white", ec="k", lw=1, zorder=3))
    ax.text(x, y, n, ha="center", va="center", fontsize=7, color="white" if d else "k", fontweight="bold" if d else None, zorder=4)
ax.plot([0, 0], [.815, .085], color="#0072b2", lw=2.5, ls="--", zorder=1)
ax.text(.12, .25, "derivação\nFpz-Cz", color="#0072b2", fontsize=8)
ax.text(0, 1.2, "nasion (frente)", ha="center", fontsize=8); ax.text(0, -1.12, "inion (nuca)", ha="center", fontsize=8)
ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.3)
salva(fig, "f02_sistema_10_20.png")

# dados brutos
z = np.load(R / "dados/epocas_brutas_semana2.npz", allow_pickle=True)
X, y, reg = z["X"], z["y"].astype(str), z["registro"].astype(str); fs = float(z["sfreq"])
# 3 exemplo por estágio (registro SC4001E, época do meio de cada estágio)
fig, axs = plt.subplots(5, 1, figsize=(7.2, 7.5), sharex=True); t = np.arange(3000) / fs
m0 = np.where(reg == "SC4001E")[0]
for ax, c in zip(axs, CL):
    idx = m0[y[m0] == c]; i = idx[len(idx) // 2]
    ax.plot(t, X[i], lw=.5, color=COR[c]); ax.set_ylabel(f"{c}\n(µV)"); ax.set_ylim(-150, 150)
axs[-1].set_xlabel("tempo (s)")
salva(fig, "f03_exemplo_sinal_estagios.png")
# 4 PSD média por estágio
rng = np.random.default_rng(42); fig, ax = plt.subplots(figsize=(7, 4))
for c in CL:
    idx = rng.choice(np.where(y == c)[0], 1000, replace=False)
    f, p = welch(X[idx], fs=fs, nperseg=400, noverlap=200, axis=-1); p = p / p[:, (f >= .5) & (f <= 30)].sum(1, keepdims=True)
    ax.semilogy(f, p.mean(0), color=COR[c], label=c, lw=1.5)
for lo, hi, nm in ((.5, 4, "δ"), (4, 8, "θ"), (8, 12, "α"), (12, 16, "σ"), (16, 30, "β")):
    ax.axvspan(lo, hi, color="grey", alpha=.06 if nm in "δασ" else .14, lw=0); ax.text((lo + hi) / 2, 0.3, nm, ha="center")
ax.set_xlim(0, 35); ax.set_ylim(1e-5, 0.6); ax.set_xlabel("frequência (Hz)"); ax.set_ylabel("densidade espectral relativa (escala log)"); ax.legend(ncol=5, loc="upper right", fontsize=8, bbox_to_anchor=(1, 0.88))
salva(fig, "f04_espectro_medio_estagios.png")
del X
# 5 distribuição de classes
dc = pd.read_csv(RES / "semana1/distribuicao_classes.csv").set_index("rotulo").loc[CL]
fig, ax = plt.subplots(figsize=(6, 3.4)); b = ax.bar(CL, dc.n_epocas, color=[COR[c] for c in CL])
for r, (n, pc) in zip(b, zip(dc.n_epocas, dc.percentual)): ax.text(r.get_x() + r.get_width()/2, n + 200, f"{n:,}".replace(",", ".") + f"\n({str(pc).replace('.', ',')} %)", ha="center", fontsize=8)
ax.set_ylabel("número de épocas"); ax.set_ylim(0, 21000); salva(fig, "f05_distribuicao_classes.png")
# 6 boxplots de características
F = pd.read_csv(R / "dados/features_semana1.csv.gz")
sel = [("pot_rel_delta", "potência relativa delta"), ("pot_rel_alfa", "potência relativa alfa"), ("pot_rel_sigma", "potência relativa sigma"),
       ("pot_rel_beta", "potência relativa beta"), ("freq_borda95", "frequência de borda 95 % (Hz)"), ("hjorth_mobilidade", "mobilidade de Hjorth")]
fig, axs = plt.subplots(2, 3, figsize=(8, 5.2))
for ax, (c, nm) in zip(axs.ravel(), sel):
    bp = ax.boxplot([F.loc[F.rotulo == k, c] for k in CL], showfliers=False, patch_artist=True, widths=.6)
    for p_, k in zip(bp["boxes"], CL): p_.set_facecolor(COR[k])
    for md in bp["medians"]: md.set_color("k")
    ax.set_xticks(range(1, 6), CL); ax.set_title(nm, fontsize=9)
fig.tight_layout(); salva(fig, "f06_caracteristicas_por_estagio.png")
# 7 arquitetura
fig, ax = plt.subplots(figsize=(7.4, 7.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 14); ax.axis("off")
bl = [("Entrada: época de 30 s (1 × 3.000), escore z", "#fdf1dc"),
      ("Conv1d 1→64, núcleo 50, passo 6 + BN + ReLU\nMaxPool 8 + Dropout 0,5   → 64 × 61", "#eaf2fb"),
      ("Conv1d 64→128, núcleo 8 + BN + ReLU\nMaxPool 4 + Dropout 0,5   → 128 × 13", "#eaf2fb"),
      ("Conv1d 128→128, núcleo 8 + BN + ReLU   → 128 × 6", "#eaf2fb"),
      ("Achatar (768) → Linear 128 + ReLU + Dropout\n= vetor de 128 dimensões por época", "#eaf2fb"),
      ("CNN sozinha: Linear 128→5 (W, N1, N2, N3, REM)", "#e3f4e8"),
      ("CNN+LSTM: sequência de 15 vetores (CNN congelada)\nBiLSTM 2 camadas, 128 por sentido, dropout 0,5", "#f6e3ef"),
      ("Linear 256→5 em cada posição; média dos logits\nsobre todas as janelas que contêm a época → argmax", "#e3f4e8")]
ys = np.linspace(13.2, 1.0, len(bl))
for (txt, c), yy in zip(bl, ys): caixa(ax, 5, yy, 8.6, 1.15, txt, c)
for a, b_ in zip(ys[:-1], ys[1:]):
    if abs(a - ys[5]) < 1e-9: continue
    seta(ax, 5, a - .6, 5, b_ + .6)
ax.annotate("", xy=(9.5, ys[6]), xytext=(9.5, ys[4]), arrowprops=dict(arrowstyle="->", lw=1.2, connectionstyle="arc3,rad=-0.4"))
salva(fig, "f07_arquitetura_cnn_lstm.png")
# 8 curvas de treino
d = json.load(open(RES / "semana2/kaggle/tcc-ufma-semana2-cnn-lstm.log"))
txt = "".join(x["data"] for x in d if x["stream_name"] == "stdout")
rx = re.compile(r"(CNN|LSTM) dobra (\d) época (\d+): perda=([\d.]+)\s+F1-val=([\d.]+)")
L = pd.DataFrame([dict(m=a, k=int(b_), e=int(c), perda=float(p_), f1=float(f_)) for a, b_, c, p_, f_ in rx.findall(txt)])
L.to_csv(EST / "curvas_treino_extraidas_do_log.csv", index=False)
fig, axs = plt.subplots(2, 2, figsize=(8, 5.6), sharex="col")
for j, m in enumerate(["CNN", "LSTM"]):
    for k in range(5):
        s = L[(L.m == m) & (L.k == k)]
        axs[0, j].plot(s.e, s.perda, marker=".", lw=1, label=f"dobra {k}"); axs[1, j].plot(s.e, s.f1, marker=".", lw=1)
    axs[0, j].set_title("CNN por época" if m == "CNN" else "BiLSTM sobre a CNN"); axs[0, j].set_ylabel("perda de treino")
    axs[1, j].set_ylabel("F1-macro na validação"); axs[1, j].set_xlabel("passagem pelos dados (época de treino)")
axs[0, 0].legend(fontsize=7); fig.tight_layout(); salva(fig, "f08_curvas_treino.png")
# 9 importância
imp = pd.read_csv(RES / "semana1/importancia_features_RF_baseline.csv", index_col=0).iloc[:, 0].sort_values()
fig, ax = plt.subplots(figsize=(6.4, 5)); ax.barh(imp.index, imp.values, color="#0072b2"); ax.set_xlabel("importância (redução média de Gini)")
salva(fig, "f09_importancia_rf.png")
# 10-11 matrizes de confusão
MC = {"RF + contexto ±2": RES / "semana1/matriz_confusao_RF_contexto_pm2.csv", "SVM RBF + contexto ±2": RES / "semana2/matriz_confusao_SVM_RBF_contexto_pm2.csv",
      "CNN por época": K / "matriz_confusao_CNN_epoca.csv", "CNN+LSTM": K / "matriz_confusao_LSTM_seq_cnn.csv",
      "RF baseline": RES / "semana1/matriz_confusao_RF_baseline.csv", "SVM RBF baseline": RES / "semana2/matriz_confusao_SVM_RBF_baseline.csv"}
def mc_plot(nomes, arq):
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.9))
    for ax, n in zip(axs, nomes):
        c = pd.read_csv(MC[n], index_col=0).to_numpy(); pr = c / c.sum(1, keepdims=True)
        ax.imshow(pr, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5): ax.text(j, i, f"{c[i, j]}\n{pr[i, j]*100:.0f} %".replace(".", ","), ha="center", va="center", fontsize=7, color="white" if pr[i, j] > .55 else "k")
        ax.set_xticks(range(5), CL); ax.set_yticks(range(5), CL); ax.set_xlabel("previsto"); ax.set_ylabel("real"); ax.set_title(n)
    fig.tight_layout(); salva(fig, arq)
mc_plot(["RF + contexto ±2", "SVM RBF + contexto ±2"], "f10_matrizes_classicos.png")
mc_plot(["CNN por época", "CNN+LSTM"], "f11_matrizes_redes.png")
# 12 F1 por classe
def f1c(c):
    tp = np.diag(c); return 2 * tp / (c.sum(0) + c.sum(1))
ordem = ["RF baseline", "RF + contexto ±2", "SVM RBF baseline", "SVM RBF + contexto ±2", "CNN por época", "CNN+LSTM"]
V = np.array([f1c(pd.read_csv(MC[n], index_col=0).to_numpy()) for n in ordem])
pd.DataFrame(V, index=ordem, columns=CL).round(4).to_csv(EST / "f1_por_classe_6_modelos.csv")
fig, ax = plt.subplots(figsize=(8, 3.8)); w = .13; cores = ["#bbbbbb", "#666666", "#9ecae1", "#3182bd", "#fdae6b", "#e6550d"]
for i, n in enumerate(ordem): ax.bar(np.arange(5) + (i - 2.5) * w, V[i], w, label=n, color=cores[i])
ax.set_xticks(range(5), CL); ax.set_ylabel("F1 no conjunto de teste"); ax.set_ylim(0, 1); ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(.5, 1.2))
salva(fig, "f12_f1_por_classe.png")
# 13 boxplot por dobra
fr = pd.read_csv(RES / "semana2/metricas_por_dobra_RF_SVM.csv"); fl = pd.read_csv(K / "metricas_por_dobra_cnn_lstm.csv")
mp = {"RF_baseline": "RF\nbaseline", "RF_contexto_pm2": "RF\n+ contexto", "SVM_RBF_baseline": "SVM RBF\nbaseline", "SVM_RBF_contexto_pm2": "SVM RBF\n+ contexto", "CNN_epoca": "CNN", "LSTM_seq_cnn": "CNN+\nLSTM"}
D = pd.concat([fr[fr.modelo.isin(mp)][["modelo", "fold", "f1_macro", "kappa"]], fl[["modelo", "fold", "f1_macro", "kappa"]]])
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8))
for ax, m, nm in ((axs[0], "f1_macro", "F1-macro"), (axs[1], "kappa", "kappa de Cohen")):
    dd = [D[D.modelo == k][m].to_numpy() for k in mp]
    ax.boxplot(dd, widths=.5, showfliers=False)
    for i, v in enumerate(dd): ax.scatter(np.full(len(v), i + 1) + np.linspace(-.12, .12, len(v)), v, s=14, color=cores[i], zorder=3, edgecolor="k", lw=.4)
    ax.set_xticks(range(1, 7), list(mp.values()), fontsize=7.5); ax.set_ylabel(nm + " por dobra")
fig.tight_layout(); salva(fig, "f13_metricas_por_dobra.png")
# 14 hipnograma real x previsto
rf = np.load(EST / "predicoes_RF_contexto_pm2.npz", allow_pickle=True); nn_ = np.load(EST / "predicoes_redes_cpu.npz", allow_pickle=True)
nv = {"W": 4, "REM": 3, "N1": 2, "N2": 1, "N3": 0}
def serie(npz, campo, rg):
    m = npz["registro"].astype(str) == rg; o = np.argsort(npz["idx_epoca"][m]); return np.array([nv[c] for c in npz[campo][m].astype(str)[o]])
rg = "SC4001E"; yt, yr, yl = serie(nn_, "y", rg), serie(rf, "pred", rg), serie(nn_, "lstm", rg)
fig, axs = plt.subplots(3, 1, figsize=(8, 5.6), sharex=True); th = np.arange(len(yt)) * 30 / 3600
for ax, s, tt in zip(axs, (yt, yr, yl), ("hipnograma real (especialista)", f"RF + contexto ±2 (acerto {np.mean(yr == yt)*100:.1f} %)".replace(".", ","), f"CNN+LSTM (acerto {np.mean(yl == yt)*100:.1f} %)".replace(".", ","))):
    ax.step(th, s, where="post", lw=.8, color="k"); ax.set_yticks(range(5), ["N3", "N2", "N1", "REM", "W"]); ax.set_title(tt, fontsize=9, loc="left")
axs[-1].set_xlabel("horas desde o início do trecho analisado"); fig.tight_layout(); salva(fig, "f14_hipnograma_SC4001E.png")
# 15 bootstrap
bs = np.load(EST / "bootstrap_diferencas.npz"); est = json.load(open(EST / "teste_estatistico.json"))["bootstrap_sujeito"]
fig, axs = plt.subplots(1, 4, figsize=(9, 2.8))
for ax, (m, nm) in zip(axs, (("acuracia", "acurácia"), ("f1_macro", "F1-macro"), ("kappa", "kappa"), ("f1_N1", "F1 de N1"))):
    v = bs[m]; ax.hist(v, 50, color="#9ecae1"); lo, hi = est[m]["ic95"]
    for q in (lo, hi): ax.axvline(q, color="#3182bd", ls="--", lw=1)
    ax.axvline(0, color="r", lw=1); ax.set_title(nm, fontsize=9); ax.set_yticks([])
axs[0].set_ylabel("frequência"); fig.supxlabel("diferença CNN+LSTM − RF + contexto ±2 (10.000 reamostragens de sujeitos)", fontsize=9)
fig.tight_layout(); salva(fig, "f15_bootstrap_diferencas.png")
# 16 por sujeito
ps = pd.read_csv(EST / "metricas_por_sujeito.csv"); a = ps[ps.modelo == "RF + contexto"].set_index("sujeito"); b_ = ps[ps.modelo == "CNN+LSTM"].set_index("sujeito")
fig, axs = plt.subplots(1, 2, figsize=(8, 3.8))
for ax, m, nm in ((axs[0], "f1_macro", "F1-macro"), (axs[1], "f1_N1", "F1 de N1")):
    for s in a.index: ax.plot([0, 1], [a.loc[s, m], b_.loc[s, m]], color="#e6550d" if b_.loc[s, m] > a.loc[s, m] else "#3182bd", marker="o", ms=3, lw=.8)
    ax.set_xticks([0, 1], ["RF + contexto ±2", "CNN+LSTM"]); ax.set_xlim(-.3, 1.3); ax.set_ylabel(nm + " por sujeito")
    ax.set_title(f"CNN+LSTM maior em {(b_[m] > a[m]).sum()} de 20 sujeitos", fontsize=9)
fig.tight_layout(); salva(fig, "f16_comparacao_por_sujeito.png")
