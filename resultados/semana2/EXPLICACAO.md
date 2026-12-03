# Semana 2 — RF × SVM × CNN × CNN+LSTM (comparação completa)

**TCC:** Aplicação de métodos de aprendizado de máquina na classificação de estados de sono usando sinais de EEG
**Aluno:** Mattheus Magno Santos Cunha · **Orientador:** Prof. Dr. Allan Kardec Duailibe Barros Filho · UFMA / Engenharia Elétrica

De onde vem cada número (nada foi digitado à mão):

- **Random Forest:** Semana 1 (`pipeline_semana1.py`, semente 42). Reexecutado em 03/12/2026 por `metricas_por_dobra_classicos.py` só para obter o F1 do N1 por dobra; as métricas globais saíram **idênticas** às da Semana 1.
- **SVM:** `pipeline_semana2_svm.py` (03/12/2026), mesmas dobras, features e semente.
- **CNN e CNN+LSTM:** notebook `semana2_cnn_lstm_kaggle.ipynb`, rodado no **Kaggle** (GPU NVIDIA Tesla T4) em 03/12/2026, 5 dobras, semente 42. Saídas em `resultados/semana2/kaggle/`.

---

## 1. Resultado em uma frase

No mesmo protocolo (20 pessoas, 39 noites, 42.307 épocas, teste sempre em quem o modelo nunca viu):

- a **CNN+LSTM** é o melhor modelo em **F1-macro (0,7648)** e no **N1 (F1 0,4373)**;
- o **Random Forest com contexto** continua com a maior **acurácia (0,8152)** e o maior **kappa (0,7457)**, mas a CNN+LSTM fica colada (0,8084 e 0,7440);
- a **CNN sozinha**, que olha uma época por vez, é a mais fraca em acurácia e kappa.

| Modelo | Entrada | Acurácia | F1-macro | Kappa | F1 N1 |
|---|---|---|---|---|---|
| RF | 19 features, 1 época | 0,7827 | 0,6927 | 0,7026 | 0,2474 |
| SVM RBF | 19 features, 1 época | 0,7511 | 0,6945 | 0,6703 | 0,3241 |
| CNN | sinal bruto, 1 época | 0,7334 | 0,6883 | 0,6519 | 0,3220 |
| RF + contexto ±2 | 95 features, 5 épocas | **0,8152** | 0,7274 | **0,7457** | 0,2847 |
| SVM RBF + contexto ±2 | 95 features, 5 épocas | 0,7904 | 0,7405 | 0,7210 | 0,4108 |
| **CNN+LSTM** | sinal bruto, 15 épocas | 0,8084 | **0,7648** | 0,7440 | **0,4373** |

Média ± desvio-padrão entre as 5 dobras (cada dobra = 4 pessoas de teste):

| Modelo | Acurácia | F1-macro | Kappa | F1 N1 |
|---|---|---|---|---|
| RF | 0,7828 ± 0,0418 | 0,6901 ± 0,0452 | 0,7017 ± 0,0568 | 0,2415 ± 0,0747 |
| SVM RBF | 0,7514 ± 0,0555 | 0,6933 ± 0,0543 | 0,6700 ± 0,0701 | 0,3198 ± 0,0815 |
| CNN | 0,7342 ± 0,0484 | 0,6873 ± 0,0434 | 0,6528 ± 0,0592 | 0,3188 ± 0,0886 |
| RF + contexto ±2 | 0,8152 ± 0,0430 | 0,7264 ± 0,0516 | 0,7448 ± 0,0586 | 0,2877 ± 0,1100 |
| SVM RBF + contexto ±2 | 0,7906 ± 0,0576 | 0,7393 ± 0,0590 | 0,7207 ± 0,0729 | 0,4075 ± 0,0969 |
| CNN+LSTM | 0,8090 ± 0,0464 | 0,7646 ± 0,0444 | 0,7442 ± 0,0577 | 0,4397 ± 0,0950 |

(Desvio-padrão populacional, ddof = 0. As métricas da primeira tabela são calculadas juntando as previsões das 5 dobras; por isso diferem um pouco da média por dobra.)

**Leitura honesta:** as diferenças entre RF+contexto e CNN+LSTM em acurácia e kappa (0,007 e 0,002) são muito menores que o desvio entre dobras (cerca de 0,045 e 0,058). Não dá para dizer que um é melhor que o outro nessas duas métricas. Em F1-macro e N1 a vantagem da CNN+LSTM é mais clara, mas também deve ser apresentada com o desvio ao lado.

O SVM linear (resultados completos na seção 4) ficou abaixo do RBF em F1-macro e N1 e não entra na tabela principal.

---

## 2. O que é um SVM, em linguagem simples

SVM significa *Support Vector Machine*, ou máquina de vetores de suporte (Cortes e Vapnik, 1995).

Imagine cada época como um ponto num espaço: cada eixo é uma feature (potência delta, potência sigma, etc.). O SVM procura um **fronteira** que separe as classes deixando a maior margem possível entre elas. Os pontos que “seguram” essa margem são os **vetores de suporte**. É por isso que o modelo não precisa decorar todas as 42 mil épocas: ele se apoia nesses pontos críticos.

No sono há **cinco** classes, não duas. O scikit-learn resolve isso com a estratégia um-contra-um: treina um SVM para cada par de classes e junta os votos.

### Kernel RBF (o que foi usado como modelo principal)

Se as classes não se separam com uma linha reta no espaço das features, o truque do **kernel** é olhar para uma versão “curva” desse espaço, sem calcular a transformação ponto a ponto. O kernel **RBF** (função de base radial) mede a semelhança entre duas épocas assim: épocas com features parecidas ficam “perto”; épocas muito diferentes quase não se influenciam.

- **SVM linear** (`LinearSVC`): fronteira reta (ou um hiperplano) no espaço das 19 ou 95 features. É mais simples e mais rápido. Entrou como referência, não como substituto.
- **SVM RBF** (`SVC`, `kernel="rbf"`): fronteira curva. Foi o modelo pedido para a comparação com o RF.

Nesta base, o RBF não ganhou em acurácia, mas ganhou em F1-macro e, sobretudo, no N1. Isso sugere que a separação das classes — em especial N1 contra REM e W — não é bem uma linha reta.

### Os hiperparâmetros C e gamma

- **C** (aqui, C = 1): controla o rigor com os erros de treino. C grande tenta acertar quase tudo no treino e pode superajustar; C pequeno admite mais erros e tende a uma margem mais larga. Usamos o valor padrão C = 1, fixo, para não “caçar” o melhor número no conjunto de teste.
- **gamma** (aqui, `gamma="scale"`): no RBF, controla o alcance de cada vetor de suporte. Gamma grande = cada ponto influencia só a vizinhança imediata (fronteira mais “nervosa”). Gamma pequeno = influência mais larga (fronteira mais suave). A opção `scale` define o valor a partir do número de features e da variância dos dados, de forma automática e reproduzível.

Não fizemos uma grade de busca de C e gamma: no prazo curto, uma busca dentro de cada dobra aumentaria muito o tempo e exigiria um terceiro conjunto (validação) para não vazar o teste. Os valores padrão, com semente 42, já permitem a comparação justa com o RF. Isso deve ficar explícito na monografia: são hiperparâmetros padrão, não os “melhores possíveis”.

### Por que escalonar as features? (`StandardScaler`)

As 19 features não estão na mesma unidade: potência relativa anda entre 0 e 1, o desvio padrão do EEG anda na casa das dezenas de µV, o log da potência é outra escala. O SVM (principalmente o RBF) mede distâncias. Se uma feature tem números muito maiores, ela domina a distância e as outras quase desaparecem.

O `StandardScaler` põe cada feature em média 0 e desvio 1. **O ajuste é feito só no treino de cada dobra**; o teste é transformado com a média e o desvio do treino. Assim não há vazamento. O Random Forest não precisa disso, porque cada árvore pergunta “a feature é maior que este valor?”, e a unidade não muda a ordem dos cortes.

Também usamos `class_weight="balanced"`: o modelo paga mais caro quando erra uma classe rara (N1). Foi a mesma preocupação do RF da Semana 1 (`balanced_subsample`).

---

## 3. Protocolo (idêntico ao da Semana 1)

- Base Sleep-EDF Expanded, Sleep Cassette, sujeitos 0 a 19, 39 noites, 42.307 épocas de 30 s, canal EEG Fpz-Cz, filtro 0,3–35 Hz, corte de 30 min de vigília, 5 classes AASM (estágios 3 e 4 = N3).
- Features: as mesmas 19 (e a variante de 95, com vizinhas ±2).
- Validação: as **mesmas 5 dobras** por sujeito, gravadas na Semana 1. Dobra 0 testa 13, 14, 16, 19; dobra 1 testa 5, 8, 11, 17; dobra 2 testa 0, 6, 10, 15; dobra 3 testa 3, 4, 9, 12; dobra 4 testa 1, 2, 7, 18. O código confere isso com um `assert`.
- Semente 42. Sem subamostragem. StandardScaler + SVM, pipeline do scikit-learn 1.9.1.

---

## 4. Como ler a comparação RF × SVM (para a arguição)

1. **Acurácia e kappa: o RF ganha.** Com 19 features, 0,7827 / 0,7026 contra 0,7511 / 0,6703 do RBF. Com contexto, 0,8152 / 0,7457 contra 0,7904 / 0,7210. O RF acerta mais épocas e concorda melhor com o especialista depois de descontar o acaso.
2. **F1-macro: o SVM RBF ganha, por pouco no baseline e com mais folga no contexto.** 0,6945 contra 0,6927 (19 features) e 0,7405 contra 0,7274 (95 features). F1-macro trata as cinco classes com o mesmo peso.
3. **O ganho está no N1.** F1 do N1: RF 0,2474 → SVM RBF 0,3241 (sem contexto) e RF 0,2847 → SVM RBF 0,4108 (com contexto). No RBF com contexto, a revocação do N1 foi 0,562 (1.577 acertos em 2.804); no RF baseline da Semana 1, a revocação era 0,205 (574 acertos). O modelo ainda confunde N1 com REM e W, mas bem menos.
4. **O preço aparece no N2.** O RBF com contexto tem F1 de N2 0,8538, abaixo do RF (0,8748). Como N2 é a classe mais frequente (42,07 %), perder um pouco de N2 derruba a acurácia mesmo quando o N1 melhora. Por isso acurácia e F1-macro contam histórias diferentes — e as duas devem ir para a monografia.
5. **O kernel RBF vale o custo extra no N1.** No baseline, o linear teve acurácia um pouco maior que o RBF (0,7564 vs 0,7511), mas F1 de N1 bem menor (0,2529 vs 0,3241). Com contexto, o linear chega a 0,7964 de acurácia (ainda abaixo do RF) e F1-macro 0,7293; o RBF chega a F1-macro 0,7405 e F1 de N1 0,4108, o melhor N1 desta semana. O linear permanece como referência rápida (3 a 30 s), não como modelo principal.
6. **O contexto ajuda os dois.** Como na Semana 1, olhar ±2 épocas (cerca de ±1 min) sobe as métricas. Isso continua motivando a LSTM, que aprende a sequência em vez de receber as vizinhas “na mão”.
7. **A comparação do Plano está fechada** (RF × SVM × CNN × LSTM), no mesmo protocolo. Veja a seção 5.

Tabela completa dos modelos clássicos:

| Modelo | Features | Acurácia | F1-macro | Kappa | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |
|---|---|---|---|---|---|---|---|---|---|
| RF baseline (Semana 1) | 19 | 0,7827 | 0,6927 | 0,7026 | 0,8047 | 0,2474 | 0,8628 | 0,8595 | 0,6890 |
| SVM linear baseline | 19 | 0,7564 | 0,6716 | 0,6703 | 0,7679 | 0,2529 | 0,8482 | 0,8276 | 0,6615 |
| SVM RBF baseline | 19 | 0,7511 | 0,6945 | 0,6703 | 0,7823 | 0,3241 | 0,8435 | 0,8439 | 0,6787 |
| RF + contexto ±2 (Semana 1) | 95 | 0,8152 | 0,7274 | 0,7457 | 0,8533 | 0,2847 | 0,8748 | 0,8733 | 0,7507 |
| SVM linear + contexto ±2 | 95 | 0,7964 | 0,7293 | 0,7245 | 0,8213 | 0,3819 | 0,8653 | 0,8428 | 0,7351 |
| SVM RBF + contexto ±2 | 95 | 0,7904 | 0,7405 | 0,7210 | 0,8357 | 0,4108 | 0,8538 | 0,8576 | 0,7446 |

Tempo do script do SVM: 290,9 s em CPU, sem subamostragem.

---

## 5. CNN e CNN+LSTM: o que fazem e o que deu

### 5.1 O que a CNN faz, em linguagem simples

O RF e o SVM recebem 19 números por época que **nós** escolhemos (potência delta, sigma etc.). A CNN (rede neural convolucional) recebe o **sinal cru**: 3.000 amostras (30 s a 100 Hz) e aprende sozinha que formas procurar.

Uma convolução é um “molde” pequeno que desliza sobre o sinal e acende quando encontra algo parecido com ele. O primeiro molde tem 50 amostras (0,5 s), o tamanho de um fuso do sono ou de um pedaço de onda lenta. As camadas seguintes combinam esses padrões. No fim, a rede resume a época em 128 números (o *embedding*) e devolve 5 notas, uma por classe.

Arquitetura: Conv1d (64 filtros, 50 amostras, passo 6) → max-pool 8 → Conv1d (128, 8) → max-pool 4 → Conv1d (128, 8) → camada densa de 128 → 5 saídas. **299.845 parâmetros** treináveis.

A CNN olha **uma época por vez**, como o RF e o SVM sem contexto. É a comparação justa para ela.

### 5.2 O que a LSTM faz

Um especialista não classifica uma época isolada: olha o que veio antes e depois. A LSTM (*Long Short-Term Memory*; Hochreiter e Schmidhuber, 1997) é uma rede com “memória”: ela lê uma sequência passo a passo e guarda o que importa.

Aqui, a LSTM bidirecional (lê para frente e para trás), com 2 camadas de 128 unidades, recebe **15 épocas seguidas (7,5 min)**, cada uma já resumida nos 128 números da CNN daquela dobra (a CNN fica congelada). Ela aprende transições: N3 costuma vir depois de N2, REM tende a durar vários minutos, um despertar breve volta para o sono. Como cada época aparece em até 15 janelas, as notas são somadas para dar **uma previsão por época**, comparável ao RF e ao SVM. **660.741 parâmetros** só na LSTM; **960.586** no conjunto CNN+LSTM. A ideia segue o DeepSleepNet (Supratak et al., 2017), mas aqui CNN e LSTM são avaliadas em separado, como o Plano pede.

### 5.3 Por que a CNN sozinha perde para o RF e o SVM

- **Acurácia 0,7334 e kappa 0,6519**, abaixo do RF baseline (0,7827 / 0,7026) e do SVM RBF baseline (0,7511 / 0,6703).
- **F1-macro 0,6883**, praticamente empatado com RF (0,6927) e SVM RBF (0,6945).
- O problema é a **confusão com N1**. A CNN “chuta” N1 demais: 1.772 épocas de vigília, 1.853 de REM e 1.330 de N2 foram classificadas como N1. A precisão do N1 caiu para 0,230 (de cada 10 épocas que ela chamou de N1, só ~2 eram N1).
- Motivo provável: com o peso alto que a perda dá ao N1 (classe rara) e sem olhar as vizinhas, N1, REM e vigília tranquila são muito parecidos num só canal de EEG (todos têm atividade de baixa amplitude e frequência mista). O RF e o SVM recebem features já pensadas por especialistas, o que ajuda quando há só 16 pessoas de treino. Redes profundas costumam precisar de mais dados para superar features manuais.
- Uma limitação a declarar: na dobra 0 a CNN usou as 25 passagens permitidas sem parar cedo; com mais passagens talvez melhorasse um pouco.

### 5.4 Por que a CNN+LSTM ganha em F1-macro e no N1

- **F1-macro 0,7648**, o maior de todos (SVM RBF + contexto: 0,7405; RF + contexto: 0,7274).
- **F1 do N1 0,4373**, o maior de todos (SVM RBF + contexto: 0,4108; RF + contexto: 0,2847). A revocação do N1 subiu para **0,623** (1.746 de 2.804 épocas de N1 acertadas) e a precisão para 0,337.
- Também tem o melhor **W (0,8821)** e o melhor **REM (0,8342)**.
- O ganho vem da sequência. A confusão “REM → N1” caiu de 1.853 (CNN) para 833 e “N1 → REM” de 807 para 278: sabendo que as épocas vizinhas são REM, a LSTM deixa de chamar um REM de N1. Na vigília, “W → N1” caiu de 1.772 para 1.072.
- **Onde ela ainda perde:** N2 (F1 0,8440 contra 0,8748 do RF + contexto). Ela ainda chama 1.479 épocas de N2 de N1 e 1.429 de N3. Como N2 é 42 % das épocas, isso segura a acurácia e o kappa um pouco abaixo do RF + contexto.
- O hipnograma de exemplo (`kaggle/resultados_semana2/hipnograma_SC4001E.png`, sujeito 0) mostra isso: a linha da CNN pula muito entre classes; a da CNN+LSTM é bem mais parecida com a do especialista.

### 5.5 N1 em todos os modelos

| Modelo | F1 N1 (global) | F1 N1 por dobra |
|---|---|---|
| RF | 0,2474 | 0,2415 ± 0,0747 |
| RF + contexto | 0,2847 | 0,2877 ± 0,1100 |
| CNN | 0,3220 | 0,3188 ± 0,0886 |
| SVM RBF | 0,3241 | 0,3198 ± 0,0815 |
| SVM RBF + contexto | 0,4108 | 0,4075 ± 0,0969 |
| CNN+LSTM | **0,4373** | **0,4397 ± 0,0950** |

N1 continua a classe mais difícil para todos (no máximo ~0,44), o que é esperado: é a classe mais rara (6,6 % das épocas) e até entre especialistas humanos a concordância em N1 é a mais baixa. Melhorar N1 exige **olhar a sequência**: os três melhores N1 são os modelos com contexto.

### 5.6 Por dobra (sujeitos de teste)

| Dobra | Sujeitos | CNN acc / F1 / kappa / N1 | CNN+LSTM acc / F1 / kappa / N1 |
|---|---|---|---|
| 0 | 13, 14, 16, 19 | 0,7946 / 0,7363 / 0,7231 / 0,3209 | 0,8547 / 0,7818 / 0,7932 / 0,4082 |
| 1 | 5, 8, 11, 17 | 0,6727 / 0,6242 / 0,5852 / 0,2210 | 0,7432 / 0,6947 / 0,6703 / 0,2913 |
| 2 | 0, 6, 10, 15 | 0,7651 / 0,6928 / 0,6935 / 0,2504 | 0,8598 / 0,8226 / 0,8149 / 0,5614 |
| 3 | 3, 4, 9, 12 | 0,6813 / 0,6531 / 0,5791 / 0,3246 | 0,7680 / 0,7363 / 0,6841 / 0,4162 |
| 4 | 1, 2, 7, 18 | 0,7575 / 0,7300 / 0,6833 / 0,4769 | 0,8191 / 0,7874 / 0,7584 / 0,5216 |

A CNN+LSTM ganhou da CNN em **todas** as dobras e em todas as métricas. A dobra 1 é a mais difícil para todos os modelos, como já acontecia na Semana 1.

### 5.7 Detalhes do treino (para a metodologia)

- Mesmas 5 dobras por sujeito da Semana 1, semente 42.
- Perda de entropia cruzada ponderada pela frequência das classes **no treino** da dobra.
- Otimizador Adam, taxa de aprendizado 0,001, lote de 64, precisão mista (AMP), até 25 passagens pelo treino, *early stopping* com paciência 5 no F1-macro de validação.
- Validação: os 2 sujeitos de treino com maiores IDs (ex.: dobra 0 → sujeitos 17 e 18). O teste nunca entra na decisão. **Diferença a declarar:** RF e SVM treinaram com 16 pessoas; as redes treinaram com 14 e usaram 2 para decidir quando parar.
- Passagens efetivamente usadas — CNN: 25, 16, 8, 20, 14; LSTM: 15, 7, 8, 8, 10 (dobras 0 a 4).
- Tempo de treino na T4: CNN 295,9 s (5 dobras), LSTM 195,6 s, total 511,2 s (~8,5 min). O kernel inteiro, com carga dos dados e figuras, levou ~12 min.

---

## 6. Por que rodamos no Kaggle (e por que vale academicamente)

O notebook do Colab exigia deixar a aba aberta e corria o risco de desconectar no meio das 5 dobras. No **Kaggle** o notebook é enviado pela linha de comando (`kaggle kernels push`), roda sozinho no servidor até o fim e as saídas ficam salvas para baixar. A GPU gratuita (NVIDIA Tesla T4, 16 GB) é a mesma do Colab.

A validade acadêmica é a mesma, desde que o ambiente fique registrado — e ficou, dentro do próprio `resultados_cnn_lstm.json`:

| Item | Valor |
|---|---|
| Plataforma | Kaggle Notebooks (kernel privado) |
| GPU | NVIDIA Tesla T4, 15.360 MiB (driver 580.178.04); a máquina tinha 2 T4, o código usou 1 |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 (CUDA 13.0, cuDNN 9.27.0) |
| NumPy / scikit-learn / pandas | 2.1.3 / 1.6.1 / 2.3.3 |
| Dados | dataset privado no Kaggle com as **mesmas** 42.307 épocas geradas aqui por `preparar_sinal_bruto.py` (mesmo filtro e corte de vigília do RF e do SVM) |

Enviar as épocas já prontas garante que as redes foram treinadas e testadas exatamente nas mesmas épocas do RF e do SVM. Semente fixa e cuDNN determinístico foram usados; em GPU, ainda podem aparecer variações mínimas (terceira casa decimal) ao reexecutar.

---

## 7. Arquivos

- `codigo/pipeline_semana2_svm.py` — SVM linear e RBF.
- `codigo/metricas_por_dobra_classicos.py` — refaz RF e SVM RBF para o F1 do N1 por dobra (globais idênticos aos publicados).
- `codigo/tabela_4_modelos.py` — gera `tabela_comparativa_4_modelos.csv`.
- `codigo/preparar_sinal_bruto.py` — monta as épocas de sinal cru (`dados/epocas_brutas_semana2.npz`).
- `codigo/gerar_notebook_kaggle.py` → `codigo/semana2_cnn_lstm_kaggle.ipynb` (notebook rodado no Kaggle) e `codigo/kaggle_kernel/kernel-metadata.json`.
- `codigo/semana2_cnn_lstm_colab.ipynb` — versão Colab (continua válida como plano B).
- Nesta pasta: `tabela_comparativa_4_modelos.csv`, `metricas_por_dobra_RF_SVM.csv`, `tabela_comparativa_RF_SVM.csv`, saídas do SVM.
- `kaggle/`: log do kernel, zip e pasta `resultados_semana2/` com `resultados_cnn_lstm.json`, `metricas_cnn_lstm.csv`, `metricas_por_dobra_cnn_lstm.csv`, matrizes de confusão, relatórios de classificação, hipnograma e checkpoints.

**Como reproduzir as redes:** `kaggle kernels push -p codigo/kaggle_kernel` (precisa do dataset privado `magnomatth/tcc-ufma-sleep-edf-epocas`) ou abrir o notebook no Colab com GPU.

---

## 8. Referências (DOI conferidos em doi.org)

1. CORTES, C.; VAPNIK, V. Support-vector networks. **Machine Learning**, v. 20, n. 3, p. 273–297, 1995. DOI: https://doi.org/10.1007/BF00994018
2. BREIMAN, L. Random Forests. **Machine Learning**, v. 45, n. 1, p. 5–32, 2001. DOI: https://doi.org/10.1023/A:1010933404324
3. SUPRATAK, A.; DONG, H.; WU, C.; GUO, Y. DeepSleepNet: a model for automatic sleep stage scoring based on raw single-channel EEG. **IEEE Transactions on Neural Systems and Rehabilitation Engineering**, v. 25, n. 11, p. 1998–2008, 2017. DOI: https://doi.org/10.1109/TNSRE.2017.2721116
4. KEMP, B. et al. Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. **IEEE Transactions on Biomedical Engineering**, v. 47, n. 9, p. 1185–1194, 2000. DOI: https://doi.org/10.1109/10.867928
5. GOLDBERGER, A. L. et al. PhysioBank, PhysioToolkit, and PhysioNet. **Circulation**, v. 101, n. 23, p. e215–e220, 2000. DOI: https://doi.org/10.1161/01.CIR.101.23.e215

6. HOCHREITER, S.; SCHMIDHUBER, J. Long short-term memory. **Neural Computation**, v. 9, n. 8, p. 1735–1780, 1997. DOI: https://doi.org/10.1162/neco.1997.9.8.1735
