#!/usr/bin/env python3
"""Gera semana1_baseline_colab.ipynb a partir das MESMAS funções de pipeline_semana1.py (inspect)."""
import inspect, json
from pathlib import Path
import pipeline_semana1 as P

src = lambda f: inspect.getsource(f).rstrip()
main_src = inspect.getsource(P.main)

cells = []
md = lambda t: cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip()})
code = lambda t: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip()})

md("""
# TCC UFMA – Semana 1: classificação de estágios do sono com EEG (baseline)
**Aluno:** Mattheus Magno Santos Cunha · **Orientador:** Prof. Dr. Allan Kardec Duailibe Barros Filho

Este notebook faz, do início ao fim, o mesmo que o script `pipeline_semana1.py`:
1. instala as bibliotecas;
2. baixa a base pública **Sleep-EDF Expanded (Sleep Cassette)** do PhysioNet;
3. corta cada noite em **épocas de 30 s** do canal **EEG Fpz-Cz** e usa os rótulos do especialista (W, N1, N2, N3, REM);
4. calcula **características espectrais** (quanto de energia há em cada banda de frequência) e estatísticas simples;
5. treina um **Random Forest** e avalia **por sujeito** (as pessoas do teste nunca aparecem no treino);
6. mostra acurácia, F1-macro, kappa de Cohen, F1 por classe e a matriz de confusão.

**Como usar no Colab:** `Ambiente de execução → Executar tudo`. Funciona em CPU (não precisa de GPU nesta semana).
O download de 20 sujeitos (~39 noites, ~1,9 GB) leva alguns minutos. Para um teste rápido, mude `N_SUJEITOS` para 5.
""")
md("""
## 1. Instalar bibliotecas
O Colab já tem numpy, pandas, scikit-learn e matplotlib. Só falta o **MNE**, biblioteca de referência para EEG (Gramfort et al., 2014).
""")
code("!pip install -q mne pooch")
md("""
## 2. Importações e configurações
Aqui ficam todas as escolhas do experimento, num lugar só:
- `SEED = 42`: semente fixa, para o resultado sair igual toda vez (reprodutibilidade);
- `CANAL`: usamos um único canal de EEG, o Fpz-Cz (testa–topo da cabeça);
- `EPOCA_S = 30`: cada "época" tem 30 s, padrão do estagiamento do sono;
- `VIGILIA_MARGEM_MIN = 30`: as gravações têm muitas horas de vigília (o aparelho fica ligado o dia todo). Mantemos só 30 min antes do primeiro sono e 30 min depois do último, senão a classe W dominaria tudo;
- `MAPA_ROTULOS`: a base foi rotulada no padrão antigo (Rechtschaffen & Kales), com estágios 3 e 4. No padrão AASM atual eles viram uma classe só, **N3**. Épocas "?" (sem rótulo) e "Movement" são descartadas;
- `BANDAS`: delta (0,5–4 Hz), teta (4–8), alfa (8–12), sigma (12–16, faixa dos fusos do sono) e beta (16–30).
""")
code(f'''import json, random, time, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
import sklearn
from scipy.signal import welch
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)
from mne.datasets.sleep_physionet.age import fetch_data

SEED = {P.SEED}
random.seed(SEED); np.random.seed(SEED)
mne.set_log_level("ERROR")

N_SUJEITOS = 20                      # sujeitos 0..19 da Sleep Cassette (use 5 para teste rápido)
RAIZ = Path("/content/tcc")
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "resultados" / "semana1"
SAIDA.mkdir(parents=True, exist_ok=True)

CANAL = {P.CANAL!r}
EPOCA_S = {P.EPOCA_S}
VIGILIA_MARGEM_MIN = {P.VIGILIA_MARGEM_MIN}
FILTRO = {P.FILTRO}             # passa-faixa (Hz)
N_FOLDS = {P.N_FOLDS}

MAPA_ROTULOS = {json.dumps(P.MAPA_ROTULOS, indent=4)}
CLASSES = {P.CLASSES}
BANDAS = {P.BANDAS}''')
md("""
## 3. Baixar a base Sleep-EDF (PhysioNet)
A função `fetch_data` do MNE baixa, para cada sujeito, a gravação (`*-PSG.edf`) e o hipnograma (`*-Hypnogram.edf`, os rótulos do especialista).
Cada sujeito tem até 2 noites; o sujeito 13 só tem 1 noite disponível, por isso aparece um aviso — é normal.
""")
code('''with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pares = fetch_data(subjects=list(range(N_SUJEITOS)), recording=[1, 2],
                       path=str(DADOS), on_missing="warn")
print(len(pares), "noites baixadas")''')
md("""
## 4. Ler o EEG e cortar em épocas de 30 s
Para cada noite: lê só o canal Fpz-Cz, aplica um **filtro passa-faixa de 0,3–35 Hz** (tira deriva lenta e ruído de alta frequência),
corta a vigília longa, e divide em épocas de 30 s, cada uma com o rótulo dado pelo especialista.
""")
code(src(P.sujeito_de) + "\n\n\n" + src(P.carregar_epocas))
md("""
## 5. Extrair características (features)
Cada época de 30 s vira uma linha de números:
- **Potência relativa por banda** (via densidade espectral de potência de Welch, janelas de 4 s): fração da energia em delta, teta, alfa, sigma e beta. Ex.: N3 tem muita delta; vigília tem alfa/beta; N2 tem sigma (fusos);
- **Razões entre bandas**, potência total (log), frequência mediana e frequência de borda 95%;
- **Estatísticas no tempo**: média, desvio, assimetria, curtose, pico-a-pico, parâmetros de Hjorth (mobilidade e complexidade) e taxa de cruzamentos por zero.
""")
code(src(P.features))
md("""
## 6. Processar todas as noites
Monta uma tabela com uma linha por época: features + rótulo + número do sujeito + nome do registro.
""")
code('''blocos = []
for psg, hyp in pares:
    X, y, sf = carregar_epocas(psg, hyp)
    F = features(X, sf)
    F["rotulo"] = y; F["sujeito"] = sujeito_de(psg); F["registro"] = Path(psg).name[:7]
    F["idx_epoca"] = np.arange(len(y))
    blocos.append(F)
    print(f"{Path(psg).name}: {len(y)} épocas")
df = pd.concat(blocos, ignore_index=True)
cols = [c for c in df.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
print(df.shape, "| sujeitos:", df["sujeito"].nunique(), "| noites:", df["registro"].nunique())''')
md("""
## 7. Distribuição das classes
As classes são **desbalanceadas** (N2 é a maioria, N1 é rara). Por isso olhamos F1-macro e kappa, e não só acurácia.
""")
code('''dist = df["rotulo"].value_counts().reindex(CLASSES).rename("n_epocas").to_frame()
dist["percentual"] = (100 * dist["n_epocas"] / dist["n_epocas"].sum()).round(2)
display(dist)
dist["n_epocas"].plot.bar(title="Distribuição de classes"); plt.ylabel("Nº de épocas"); plt.show()''')
md("""
## 8. Funções de avaliação
- **GroupKFold por sujeito (5 dobras):** em cada dobra, ~4 sujeitos ficam só no teste. Isso simula um paciente novo; misturar épocas da mesma pessoa no treino e no teste inflaria o resultado (vazamento). O `assert` garante que não há vazamento;
- **Random Forest** (Breiman, 2001): 300 árvores, `class_weight="balanced_subsample"` para dar mais peso às classes raras;
- **Variante com contexto (±2 épocas):** o especialista olha as épocas vizinhas para decidir; aqui damos ao modelo as features das 2 épocas antes e 2 depois.
""")
code(src(P.adicionar_contexto) + "\n\n\n" + src(P.avaliar))
md("""
## 9. Rodar os modelos e ver as métricas
- **Acurácia:** % de épocas acertadas;
- **F1-macro:** média do F1 das 5 classes (cada classe pesa igual);
- **Kappa de Cohen:** concordância com o especialista descontando o acaso (>0,6 = "substancial", >0,8 = "quase perfeita").
""")
code('''resultados = []
res, _ = avaliar(df, cols, "RF_baseline"); resultados.append(res)
dfc = adicionar_contexto(df, cols, k=2)
cols_c = [c for c in dfc.columns if c not in ("rotulo", "sujeito", "registro", "idx_epoca")]
res_c, _ = avaliar(dfc, cols_c, "RF_contexto_pm2"); resultados.append(res_c)
resumo = pd.DataFrame([{"modelo": r["modelo"], "acuracia": r["acuracia"], "f1_macro": r["f1_macro"], "kappa": r["kappa"],
                        **{f"f1_{c}": v for c, v in r["f1_por_classe"].items()}} for r in resultados])
display(resumo.round(3))''')
md("## 10. Matrizes de confusão\nLinhas = rótulo do especialista; colunas = previsão do modelo. A confusão típica é N1 com W/N2/REM.")
code('''from IPython.display import Image
for nome in ["RF_baseline", "RF_contexto_pm2"]:
    display(Image(str(SAIDA / f"matriz_confusao_{nome}.png")))
    print((SAIDA / f"relatorio_classificacao_{nome}.txt").read_text())''')
md("## 11. Salvar resultados e baixar um .zip\nOs arquivos ficam em `/content/tcc/resultados/semana1`; o zip pode ser baixado pelo painel de arquivos do Colab.")
code('''(SAIDA / "resultados.json").write_text(json.dumps({"n_sujeitos": int(df["sujeito"].nunique()),
    "n_epocas": int(len(df)), "resultados": resultados}, indent=2, ensure_ascii=False, default=float))
resumo.to_csv(SAIDA / "metricas_resumo.csv", index=False, float_format="%.4f")
dist.to_csv(SAIDA / "distribuicao_classes.csv")
import shutil; shutil.make_archive("/content/resultados_semana1", "zip", SAIDA)
print("Pronto: /content/resultados_semana1.zip")''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    s = c["source"]; c["source"] = [l + "\n" for l in s.split("\n")[:-1]] + [s.split("\n")[-1]]
Path(__file__).with_name("semana1_baseline_colab.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("ok")
