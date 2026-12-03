# Semana 1 — O que foi feito e por quê

**TCC:** Aplicação de métodos de aprendizado de máquina na classificação de estados de sono usando sinais de EEG
**Aluno:** Mattheus Magno Santos Cunha · **Orientador:** Prof. Dr. Allan Kardec Duailibe Barros Filho · UFMA / Engenharia Elétrica

Todos os números abaixo saíram do script `codigo/pipeline_semana1.py`, rodado do começo ao fim (semente fixa = 42).
Ao rodar de novo, ele dá exatamente os mesmos valores (isso foi conferido).

---

## 1. Resultado em uma frase

Com **um único canal de EEG (Fpz-Cz)**, **20 pessoas (39 noites, 42.307 épocas de 30 s)** e um **Random Forest** com características espectrais simples,
o modelo concordou com o especialista em **78,3 %** das épocas (**kappa = 0,70**, **F1-macro = 0,69**), testando sempre em pessoas que o modelo **nunca viu**.
Dando ao modelo também as épocas vizinhas (±1 min), subiu para **81,5 %** (kappa = 0,75, F1-macro = 0,73).

| Modelo | Acurácia | F1-macro | Kappa | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |
|---|---|---|---|---|---|---|---|---|
| RF baseline (19 features) | 0,783 | 0,693 | 0,703 | 0,805 | 0,247 | 0,863 | 0,860 | 0,689 |
| RF + contexto ±2 épocas (95 features) | 0,815 | 0,727 | 0,746 | 0,853 | 0,285 | 0,875 | 0,873 | 0,751 |

Média ± desvio entre as 5 dobras (baseline): acurácia 0,783 ± 0,042; F1-macro 0,690 ± 0,045; kappa 0,702 ± 0,057.
A variação entre dobras mostra que **o desempenho depende da pessoa** — por isso a avaliação por sujeito é essencial.

---

## 2. Passo a passo (e o porquê de cada escolha)

### 2.1 Base de dados: Sleep-EDF Expanded, subconjunto *Sleep Cassette*
- Base pública do PhysioNet, citada no próprio Plano de Monografia ("bases públicas, ex.: Sleep-EDF, PhysioNet").
- Gravações de polissonografia de voluntários saudáveis, com hipnograma feito por especialista (Kemp et al., 2000; Goldberger et al., 2000).
- Usamos os **sujeitos 0 a 19** (as primeiras 20 pessoas). Cada uma tem 2 noites, exceto o sujeito 13, que tem só 1 no repositório → **39 noites**.
- Por quê 20 sujeitos? É o recorte mais usado na literatura (por exemplo, no DeepSleepNet, Supratak et al., 2017), o que permite comparar resultados.
- A quantidade de épocas por classe que obtivemos (W 8.284; N1 2.804; N2 17.799; N3 5.703; REM 7.717) é praticamente igual à relatada em outros trabalhos com esse mesmo recorte, o que indica que o pré-processamento está correto.

### 2.2 Canal e épocas
- **Canal EEG Fpz-Cz** (testa → topo da cabeça), amostrado a 100 Hz. Um canal só é mais barato e se aproxima de dispositivos vestíveis (justificativa do Plano).
- **Filtro passa-faixa 0,3–35 Hz**: remove deriva lenta e ruído de alta frequência (etapa "filtragem de ruídos" do Plano).
- **Épocas de 30 s**: é a unidade padrão em que o especialista dá a nota de cada estágio (manual da AASM).

### 2.3 Rótulos em 5 classes (padrão AASM)
- A Sleep-EDF foi rotulada no padrão antigo (Rechtschaffen & Kales), que tem estágios 3 e 4. No padrão AASM atual, os dois formam o **N3** (sono profundo). Então: **W, N1, N2, N3 (=3+4), REM**.
- Épocas "?" (não pontuadas) e "Movement time" foram descartadas.

### 2.4 Corte da vigília longa (importante!)
- O gravador ficava ligado por quase 24 h, então há horas de vigília antes e depois de dormir.
- Mantivemos só **30 min antes do primeiro estágio de sono e 30 min depois do último**, mesma regra do DeepSleepNet (Supratak et al., 2017).
- Sem isso, a classe W dominaria a base e a acurácia ficaria artificialmente alta.

### 2.5 Características (features) — 19 por época
- **Densidade espectral de potência (PSD) de Welch** (janelas de 4 s, sobreposição de 50 %), que é uma forma robusta da FFT (o Plano cita FFT e PSD).
- **Potência relativa** em cada banda: delta (0,5–4 Hz), teta (4–8), alfa (8–12), **sigma (12–16)** e beta (16–30).
  - Intuição: N3 = muita delta (ondas lentas); vigília = alfa/beta; N2 = fusos do sono (sigma); REM e N1 = teta, parecidos entre si.
  - Sigma foi acrescentada às 4 bandas do Plano porque é a faixa dos fusos do sono, marca do N2.
- Razões entre bandas (teta/delta, alfa/teta, beta/delta), potência total (log), frequência mediana e de borda 95 %.
- Estatísticas no tempo: média, desvio padrão, assimetria, curtose, pico-a-pico, parâmetros de Hjorth (mobilidade e complexidade) e taxa de cruzamentos por zero.
- As mais importantes para o Random Forest foram: potência relativa beta, razão beta/delta, potência sigma, potência total e desvio padrão (`importancia_features_RF_baseline.png`).

### 2.6 Classificador: Random Forest
- Conjunto de 300 árvores de decisão (Breiman, 2001); cada árvore vê uma amostra diferente dos dados e o voto da maioria decide.
- `class_weight="balanced_subsample"`: dá mais peso às classes raras (N1), porque a base é desbalanceada.
- É um dos "modelos clássicos" do Plano (SVM, Random Forest); serve de **linha de base** para comparar depois com CNN/LSTM.

### 2.7 Avaliação POR SUJEITO (o ponto que a banca mais vai perguntar)
- **GroupKFold com 5 dobras**: em cada rodada, 4 pessoas ficam **só no teste** e as outras 16 no treino. Todas as pessoas são testadas uma vez.
- **Por que não misturar épocas?** Épocas vizinhas da mesma pessoa são muito parecidas. Se elas caírem no treino e no teste, o modelo "decora" a pessoa e o resultado fica inflado (vazamento de dados). Trabalhos que misturam chegam a mais de 90 %, mas isso não vale para um paciente novo.
- O código tem um teste automático (`assert`) que interrompe tudo se algum sujeito aparecer no treino e no teste ao mesmo tempo.

### 2.8 Métricas
- **Acurácia**: % de épocas certas. Sozinha engana em base desbalanceada.
- **F1 por classe** e **F1-macro** (média simples dos 5 F1): cada classe pesa igual, então o N1 ruim aparece.
- **Kappa de Cohen**: concordância com o especialista descontando o acaso. 0,61–0,80 costuma ser chamado de "substancial".
- **Matriz de confusão** (`matriz_confusao_RF_baseline.png`): mostra onde o modelo erra.

---

## 3. Como interpretar (para a arguição)

- **N1 é a classe mais difícil (F1 ≈ 0,25).** É curta, de transição, e no EEG parece REM e vigília — 40 % das épocas N1 foram classificadas como REM. Isso também acontece com especialistas humanos e em todos os trabalhos da área.
- **N2 e N3 são as mais fáceis (F1 ≈ 0,86)**, porque têm marcas espectrais claras (fusos e ondas lentas).
- **REM x N1 x W**: com um único canal de EEG, sem EOG (movimento dos olhos) e EMG (tônus do queixo), REM é difícil de separar. É uma limitação do uso de um canal só.
- **O contexto ajuda** (+3,2 pontos de acurácia, kappa 0,70 → 0,75), porque o especialista também olha as épocas vizinhas. Isso motiva usar redes recorrentes (LSTM), que aprendem a sequência — exatamente o que o Plano prevê.
- **Comparação com a literatura (com cuidado):** o DeepSleepNet (CNN + LSTM bidirecional) relata, no mesmo canal e mesmos 20 sujeitos, acurácia 82,0 %, F1-macro 76,9 % e kappa 0,76, com validação de 20 dobras (Supratak et al., 2017). Nosso RF simples já chega perto disso, mas os protocolos não são idênticos, então a comparação justa será feita nas próximas semanas, com a CNN treinada aqui no mesmo protocolo.

---

## 4. O que vem a seguir
1. Testar SVM (previsto no Plano) no mesmo protocolo.
2. Treinar uma CNN (e depois CNN+LSTM) sobre o sinal bruto, no Google Colab com GPU T4, com a **mesma divisão por sujeito**.
3. Comparar ML clássico x rede neural com as mesmas métricas (objetivo "comparar diferentes abordagens" do Plano).

---

## 5. Arquivos
- `codigo/pipeline_semana1.py` — script principal (roda tudo: leitura, features, modelos, métricas, figuras).
- `codigo/baixar_dados.py` — baixa os 20 sujeitos do PhysioNet.
- `codigo/semana1_baseline_colab.ipynb` — mesmo pipeline em notebook para o Google Colab, comentado.
- `codigo/requirements.txt` — versões exatas das bibliotecas.
- `resultados/semana1/` — `metricas_resumo.csv`, `resultados.json` (inclui métricas por dobra e os sujeitos de cada dobra), matrizes de confusão (PNG/CSV), distribuição de classes, importância das features e relatórios de classificação.

**Como reproduzir:**
```bash
cd codigo
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python baixar_dados.py 20      # ~1,9 GB
.venv/bin/python pipeline_semana1.py     # ~3 min em CPU de 8 núcleos
```

---

## 6. Referências (conferidas; DOI verificados em doi.org)

1. KEMP, B.; ZWINDERMAN, A. H.; TUK, B.; KAMPHUISEN, H. A. C.; OBERYÉ, J. J. L. Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. **IEEE Transactions on Biomedical Engineering**, v. 47, n. 9, p. 1185–1194, 2000. DOI: https://doi.org/10.1109/10.867928
2. KEMP, B. et al. **The Sleep-EDF Database [Expanded]** (versão 1.0.0). PhysioNet, 2018. DOI: https://doi.org/10.13026/C2X676
3. GOLDBERGER, A. L. et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. **Circulation**, v. 101, n. 23, p. e215–e220, 2000. DOI: https://doi.org/10.1161/01.CIR.101.23.e215
4. TROESTER, M. M.; QUAN, S. F.; BERRY, R. B. et al. **The AASM Manual for the Scoring of Sleep and Associated Events: Rules, Terminology and Technical Specifications**. Version 3. Darien, IL: American Academy of Sleep Medicine, 2023. Disponível em: https://aasm.org/clinical-resources/scoring-manual/
5. SUPRATAK, A.; DONG, H.; WU, C.; GUO, Y. DeepSleepNet: a model for automatic sleep stage scoring based on raw single-channel EEG. **IEEE Transactions on Neural Systems and Rehabilitation Engineering**, v. 25, n. 11, p. 1998–2008, 2017. DOI: https://doi.org/10.1109/TNSRE.2017.2721116
6. BREIMAN, L. Random Forests. **Machine Learning**, v. 45, n. 1, p. 5–32, 2001. DOI: https://doi.org/10.1023/A:1010933404324
7. GRAMFORT, A. et al. MNE software for processing MEG and EEG data. **NeuroImage**, v. 86, p. 446–460, 2014. DOI: https://doi.org/10.1016/j.neuroimage.2013.10.027 (já está no Plano)
