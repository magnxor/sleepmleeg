#!/usr/bin/env python3
"""Figura 17 da monografia v3: F1 por classe nas duas bases e diferença por sujeito na Sleep-EDF-78 (dados reais)."""
import re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
RES = R / "resultados"; S78 = RES / "sleepedf78"
OUT = R / "figuras"; OUT.mkdir(exist_ok=True)
CL = ["W", "N1", "N2", "N3", "REM"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
f20 = pd.read_csv(RES / "estatistica/f1_por_classe_6_modelos.csv", index_col=0)
t78 = pd.read_csv(S78 / "tabela_modelos_sleepedf78.csv").set_index("modelo")
V = {("RF + contexto ±2", "Sleep-EDF-20"): f20.loc["RF + contexto ±2", CL].to_numpy(float),
     ("CNN+LSTM", "Sleep-EDF-20"): f20.loc["CNN+LSTM", CL].to_numpy(float),
     ("RF + contexto ±2", "Sleep-EDF-78"): t78.loc["RF_contexto_pm2", [f"f1_{c}" for c in CL]].to_numpy(float),
     ("CNN+LSTM", "Sleep-EDF-78"): t78.loc["CNN+LSTM_s42", [f"f1_{c}" for c in CL]].to_numpy(float)}
cores = {("RF + contexto ±2", "Sleep-EDF-20"): "#bdbdbd", ("RF + contexto ±2", "Sleep-EDF-78"): "#666666",
         ("CNN+LSTM", "Sleep-EDF-20"): "#fdae6b", ("CNN+LSTM", "Sleep-EDF-78"): "#e6550d"}
ps = pd.read_csv(S78 / "metricas_por_sujeito_78.csv")
a = ps[ps.modelo == "RF_contexto_pm2"].set_index("sujeito"); b = ps[ps.modelo == "CNN+LSTM_s42"].set_index("sujeito")
assert len(a) == 78 and len(b) == 78
fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.5, 1, 1]})
ax = axs[0]; w = .2
for i, k in enumerate(V): ax.bar(np.arange(5) + (i - 1.5) * w, V[k], w, color=cores[k], label=f"{k[0]} ({k[1]})")
ax.set_xticks(range(5), CL); ax.set_ylim(0, 1); ax.set_ylabel("F1 no conjunto de teste")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2, frameon=False); ax.set_title("(a) F1 por classe nas duas bases", fontsize=9, loc="left")
for ax, m, nm, let in ((axs[1], "f1_macro", "F1-macro", "b"), (axs[2], "f1_N1", "F1 de N1", "c")):
    d = (b[m] - a[m]).sort_values().to_numpy(); n = int((d > 0).sum())
    ax.bar(np.arange(78), d, 1, color=np.where(d > 0, "#e6550d", "#3182bd"))
    ax.axhline(0, color="k", lw=.8); ax.set_xticks([]); ax.set_xlabel("78 sujeitos, em ordem crescente")
    ax.set_ylabel(f"diferença no {nm}\n(CNN+LSTM − RF + contexto ±2)", fontsize=8.5)
    ax.set_title(f"({let}) CNN+LSTM maior em {n} de 78 sujeitos", fontsize=9, loc="left")
    print(m, "positivos:", n, "mediana:", round(float(np.median(d)), 4))
fig.tight_layout(); virgula(fig); fig.savefig(OUT / "f17_sleepedf78_classes_e_sujeitos.png"); print("ok")
