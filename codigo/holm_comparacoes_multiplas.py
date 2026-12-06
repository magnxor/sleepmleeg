#!/usr/bin/env python3
"""Correção de Holm-Bonferroni sobre os valores-p JÁ calculados (nenhum teste novo é feito).

Famílias (cada uma com 8 hipóteses: 4 métricas x 2 comparações, CNN+LSTM contra RF+ctx e contra SVM RBF+ctx):
  A) Sleep-EDF-20, Wilcoxon por dobra (n=5)      B) Sleep-EDF-20, t pareado por dobra (n=5)
  C) Sleep-EDF-78, Wilcoxon por dobra (n=10)     D) Sleep-EDF-78, t pareado por dobra (n=10)
  E) Sleep-EDF-78, Wilcoxon sobre as 78 diferenças por sujeito
Entrada: resultados/estatistica/teste_estatistico.json, resultados/sleepedf78/estatistica_sleepedf78.json,
         resultados/sleepedf78/sujeitos_sleepedf78.json. Saída: resultados/v35/holm.json
"""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "resultados" if (Path(__file__).resolve().parents[1] / "resultados").exists() else Path("/workspace/tcc-ufma/resultados")
MET = ["acuracia", "f1_macro", "kappa", "f1_N1"]
NOME = {"acuracia": "Acurácia", "f1_macro": "F1-macro", "kappa": "κ", "f1_N1": "F1 do N1"}


def holm(p):
    m = len(p); ordem = sorted(range(m), key=lambda i: p[i]); aj = [None] * m; ant = 0.0
    for r, i in enumerate(ordem):
        ant = max(ant, min(1.0, (m - r) * p[i])); aj[i] = ant
    return aj


t20 = json.load(open(R / "estatistica/teste_estatistico.json"))
e78 = json.load(open(R / "sleepedf78/estatistica_sleepedf78.json"))
s78 = json.load(open(R / "sleepedf78/sujeitos_sleepedf78.json"))
fam = {}


def monta(nome, itens):
    rot = [r for r, _ in itens]; p = [v for _, v in itens]; aj = holm(p)
    fam[nome] = [{"hipotese": r, "p": a, "p_holm": b, "p_bonferroni": min(1.0, a * len(p))} for r, a, b in zip(rot, p, aj)]


for chave, nome in (("wilcoxon_p", "A_sleepedf20_wilcoxon_dobras_n5"), ("t_p", "B_sleepedf20_t_dobras_n5")):
    it = []
    for comp, bloco in (("RF+ctx", t20["por_dobra"]), ("SVM RBF+ctx", t20["por_dobra_vs_SVM_RBF_ctx"])):
        for m in MET: it.append((f"{comp} – {NOME[m]}", bloco[m][chave]))
    monta(nome, it)
for chave, nome in (("wilcoxon_p", "C_sleepedf78_wilcoxon_dobras_n10"), ("t_p", "D_sleepedf78_t_dobras_n10")):
    it = []
    for comp, k in (("RF+ctx", "CNN+LSTM_s42_vs_RF_contexto_pm2"), ("SVM RBF+ctx", "CNN+LSTM_s42_vs_SVM_RBF_contexto_pm2")):
        for m in MET: it.append((f"{comp} – {NOME[m]}", e78[k]["por_dobra"][m][chave]))
    monta(nome, it)
it = []
for comp, k in (("RF+ctx", "RF_contexto_pm2"), ("SVM RBF+ctx", "SVM_RBF_contexto_pm2")):
    for m in MET: it.append((f"{comp} – {NOME[m]}", s78[k][m]["wilcoxon_78_p"]))
monta("E_sleepedf78_wilcoxon_sujeitos_n78", it)
Path(R / "v35").mkdir(exist_ok=True)
json.dump(fam, open(R / "v35/holm.json", "w"), ensure_ascii=False, indent=1)
for nome, linhas in fam.items():
    print("\n" + nome)
    for l in linhas:
        print(f"  {l['hipotese']:<28} p={l['p']:.4g}  Holm={l['p_holm']:.4g}  Bonf={l['p_bonferroni']:.4g}  {'<0,05 após Holm' if l['p_holm'] < 0.05 else ''}")
