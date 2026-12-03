#!/usr/bin/env python3
"""Gera tabela_final_sleepedf78.md e comparacao_literatura_78.csv a partir dos arquivos de resultados (nada digitado à mão,
exceto os valores publicados da literatura, com a fonte indicada)."""
import json
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent / "resultados" / "sleepedf78"
t = pd.read_csv(R / "tabela_modelos_sleepedf78.csv"); e = json.loads((R / "estatistica_sleepedf78.json").read_text())
sj = json.loads((R / "sujeitos_sleepedf78.json").read_text()); dados = json.loads((R / "dados_sleepedf78.json").read_text())
f = lambda x: f"{x:.4f}".replace(".", ",")
fd = lambda s: s.replace(".", ",")
nomes = {"RF_baseline": "RF (sem contexto)", "RF_contexto_pm2": "RF + contexto (±2 épocas)", "SVM_RBF_baseline": "SVM RBF (sem contexto)",
         "SVM_RBF_contexto_pm2": "SVM RBF + contexto (±2 épocas)", "CNN_s42": "CNN (semente 42)", "CNN+LSTM_s42": "CNN+LSTM (semente 42)"}
L = ["# Sleep-EDF-78: tabela final", "", f"{dados['n_sujeitos']} sujeitos, {dados['n_noites']} noites, {dados['n_epocas']} épocas; GroupKFold de 10 dobras por sujeito, semente 42.",
     "Global = métricas sobre todas as previsões fora da dobra juntas. Dobras = média ± desvio-padrão (populacional, ddof=0) das 10 dobras.", "",
     "## Métricas globais", "", "| Modelo | Acurácia | F1-macro | Kappa | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |", "|---|---|---|---|---|---|---|---|---|"]
sel = [m for m in nomes if m in set(t.modelo)]
for m in sel:
    r = t[t.modelo == m].iloc[0]; L.append(f"| {nomes[m]} | " + " | ".join(f(r[k]) for k in ["acuracia", "f1_macro", "kappa", "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM"]) + " |")
L += ["", "## Média ± desvio nas 10 dobras", "", "| Modelo | Acurácia | F1-macro | Kappa | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |", "|---|---|---|---|---|---|---|---|---|"]
for m in sel:
    r = t[t.modelo == m].iloc[0]; L.append(f"| {nomes[m]} | " + " | ".join(fd(r[k + "_dobras"]) for k in ["acuracia", "f1_macro", "kappa", "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM"]) + " |")
L += ["", "## Variação entre sementes (42, 43, 44), métricas globais, média ± desvio amostral (ddof=1)", "", "| Rede | Acurácia | F1-macro | Kappa | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |", "|---|---|---|---|---|---|---|---|---|"]
for fam in ("CNN", "CNN+LSTM"):
    s = e[f"sementes_{fam}"]; L.append(f"| {fam} | " + " | ".join(f"{f(s[k]['media'])} ± {f(s[k]['dp'])}" for k in ["acuracia", "f1_macro", "kappa", "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM"]) + " |")
L += ["", "## Estatística: CNN+LSTM (semente 42) contra cada referência", ""]
for ref in ("RF_contexto_pm2", "SVM_RBF_contexto_pm2"):
    c = e[f"CNN+LSTM_s42_vs_{ref}"]; L += [f"### contra {nomes[ref]}", "", "| Métrica | Dif. média nas dobras | Dobras em que a rede ganhou | Wilcoxon p (10 dobras) | t pareado p | Dif. bootstrap [IC95%] | Sujeitos em que a rede ganhou (de 78) |", "|---|---|---|---|---|---|---|"]
    for k in ("acuracia", "f1_macro", "kappa", "f1_N1"):
        d = c["por_dobra"][k]; bt = c["bootstrap_sujeito"][k]; s = sj[ref][k]
        L.append(f"| {k} | {d['media_dif']:+.4f} | {d['dobras_a_maior']}/10 | {d['wilcoxon_p']:.4f} | {d['t_p']:.4f} | {bt['dif_observada']:+.4f} [{bt['ic95'][0]:+.4f}; {bt['ic95'][1]:+.4f}] | {s['sujeitos_rede_melhor']} (Wilcoxon 78 sujeitos p = {s['wilcoxon_78_p']:.1e}) |".replace(".", ","))
    L.append("")
(R / "tabela_final_sleepedf78.md").write_text("\n".join(L) + "\n")
# literatura (valores publicados; fonte na coluna)
r = t.set_index("modelo")
lit = pd.DataFrame([
 {"trabalho": "Este TCC: CNN+LSTM (semente 42)", "validacao": "10 dobras por sujeito", "n_epocas": dados["n_epocas"], "acuracia": round(100*r.loc["CNN+LSTM_s42","acuracia"],1), "f1_macro": round(100*r.loc["CNN+LSTM_s42","f1_macro"],1), "kappa": round(r.loc["CNN+LSTM_s42","kappa"],3), "f1_N1": round(100*r.loc["CNN+LSTM_s42","f1_N1"],1), "fonte": "estatistica_sleepedf78 / tabela_modelos_sleepedf78.csv"},
 {"trabalho": "Este TCC: CNN+LSTM (média de 3 sementes)", "validacao": "10 dobras por sujeito", "n_epocas": dados["n_epocas"], "acuracia": round(100*e["sementes_CNN+LSTM"]["acuracia"]["media"],1), "f1_macro": round(100*e["sementes_CNN+LSTM"]["f1_macro"]["media"],1), "kappa": round(e["sementes_CNN+LSTM"]["kappa"]["media"],3), "f1_N1": round(100*e["sementes_CNN+LSTM"]["f1_N1"]["media"],1), "fonte": "estatistica_sleepedf78.json"},
 {"trabalho": "AttnSleep (Eldele et al., 2021), 1 época", "validacao": "20 dobras por sujeito", "n_epocas": 195479, "acuracia": 81.3, "f1_macro": 75.1, "kappa": 0.74, "f1_N1": 42.0, "fonte": "IEEE TNSRE 29:809-818, Tabelas I e V"},
 {"trabalho": "AttnSleep (Eldele et al., 2021), 3 épocas", "validacao": "20 dobras por sujeito", "n_epocas": 195479, "acuracia": 82.9, "f1_macro": 78.1, "kappa": 0.77, "f1_N1": 47.4, "fonte": "IEEE TNSRE 29:809-818, Tabela VI"},
 {"trabalho": "TinySleepNet (Supratak e Guo, 2020)", "validacao": "não conferido", "n_epocas": None, "acuracia": 83.1, "f1_macro": 78.1, "kappa": 0.77, "f1_N1": 51.0, "fonte": "EMBC 2020:641-644; valores conferidos na tabela do WaveSleepNet (arXiv 2404.15342)"},
 {"trabalho": "SleepTransformer (Phan et al., 2022), sem pré-treino", "validacao": "10 dobras por sujeito", "n_epocas": None, "acuracia": 81.4, "f1_macro": 74.3, "kappa": 0.743, "f1_N1": 40.4, "fonte": "IEEE TBME 69(8):2456-2467; arXiv 2105.11043, Tabela I"},
 {"trabalho": "DeepSleepNet (Supratak et al., 2017), relatado no AttnSleep", "validacao": "20 dobras por sujeito", "n_epocas": 195479, "acuracia": 77.8, "f1_macro": 71.8, "kappa": 0.70, "f1_N1": 45.0, "fonte": "AttnSleep, Tabela V"}])
lit.to_csv(R / "comparacao_literatura_78.csv", index=False)
print("\n".join(L)); print(lit.to_string(index=False))
