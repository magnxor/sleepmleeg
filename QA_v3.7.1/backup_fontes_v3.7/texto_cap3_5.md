# 3 METODOLOGIA

O fluxo de trabalho tem cinco etapas, resumidas na Figura 1: leitura dos registros da Sleep-EDF Expanded, pré-processamento do canal Fpz-Cz, extração de características por época, treino dos modelos e avaliação por sujeito. As seções seguintes justificam cada escolha.

## 3.1 Base de dados

Os dados vêm da Sleep-EDF Database Expanded, versão 1.0.0, disponível no PhysioNet (KEMP et al., 2018; GOLDBERGER et al., 2000). Foi usado o subconjunto Sleep Cassette, com registros obtidos entre 1987 e 1991 num estudo sobre efeitos da idade no sono de pessoas saudáveis, sem medicação para dormir (MOURTAZAEV et al., 1995; KEMP et al., 2000). Cada voluntário gravou, em casa, duas noites seguidas com cerca de 20 h de registro cada. Os canais de EEG (Fpz-Cz e Pz-Oz) foram amostrados a 100 Hz. Os hipnogramas foram pontuados manualmente por técnicos treinados segundo o manual de Rechtschaffen e Kales, com base nas derivações Fpz-Cz e Pz-Oz.

Foram usados os sujeitos 0 a 19 do Sleep Cassette, os mesmos de Supratak et al. (2017), o que facilita a comparação com a literatura. Cada sujeito tem duas noites, exceto o sujeito 13, cuja segunda noite foi perdida na gravação original. O conjunto final tem 20 sujeitos, 39 noites e 42.307 épocas de 30 s. Os arquivos foram baixados com a função de acesso à Sleep-EDF da biblioteca MNE-Python (GRAMFORT et al., 2014). A contagem por estágio obtida aqui (seção 4.1) é igual à publicada por Eldele et al. (2021) para a mesma seleção de 20 sujeitos, com uma única época de vigília de diferença (42.307 contra 42.308), o que confere o pré-processamento com um trabalho independente.

Os registros são públicos, distribuídos pelo PhysioNet sob a licença Open Data Commons Attribution License v1.0, e os cabeçalhos dos arquivos identificam os voluntários só por sexo e idade (KEMP et al., 2018; GOLDBERGER et al., 2000). Este trabalho não coletou dados novos e não tenta reidentificar os participantes.

## 3.2 Pré-processamento

O pré-processamento seguiu quatro passos, todos implementados no script pipeline_semana1.py.

O primeiro foi a escolha do canal. Usou-se apenas o EEG Fpz-Cz. Um canal só reduz o custo de aquisição, aproxima o estudo de dispositivos portáteis e é o mesmo canal dos trabalhos de referência citados na seção 2.13.

O segundo foi a filtragem. Aplicou-se um filtro passa-faixa FIR de 0,3 a 35 Hz, projetado pelo método firwin do MNE 1.13.2 (GRAMFORT et al., 2014), com os parâmetros padrão dessa função. O próprio MNE descreve o filtro como de fase zero, não causal, de uma passagem, com janela de Hamming (ondulação de 0,0194 na banda passante e atenuação de 53 dB na banda de rejeição). O comprimento é de 1.101 amostras (11,01 s), a transição inferior tem 0,30 Hz (corte de −6 dB em 0,15 Hz) e a superior, 8,75 Hz (corte de −6 dB em 39,38 Hz). O limite inferior remove a deriva lenta da linha de base, e o superior atenua ruído muscular e de alta frequência, mantendo as bandas de interesse do sono, que vão até 30 Hz. A filtragem foi feita no registro contínuo, antes do recorte da vigília e da divisão em épocas. Como o filtro tem fase zero e 1.101 amostras, cada amostra filtrada depende de até 550 amostras (5,5 s) de cada lado, com pesos menores nas pontas da janela. Os trechos perto das bordas de uma época de 30 s refletem, portanto, um pouco do sinal das épocas vizinhas, em todos os modelos, inclusive nos que não recebem contexto explícito. Esse contexto implícito vem do pré-processamento e tem alcance de no máximo 5,5 s de cada lado; o contexto explícito, descrito na seção 3.4, acrescenta épocas inteiras vizinhas como entrada. Como cada registro é filtrado por inteiro e pertence a um único sujeito, o efeito não atravessa sujeitos nem a fronteira entre treino e teste. Não se mediu quanto ele contribui para o desempenho.

O terceiro foi o recorte da vigília. Como o gravador ficava ligado por quase um dia inteiro, cada registro tem horas de vigília antes de deitar e depois de levantar. Se fossem mantidas, a classe W dominaria a base e a acurácia subiria sem que o modelo aprendesse a separar os estágios de sono. Manteve-se apenas o trecho entre 30 min antes da primeira época de sono e 30 min depois da última, como em Supratak et al. (2017). Essas âncoras vêm do hipnograma do especialista, então o recorte não estaria disponível num sistema que classificasse um registro inteiro sem nenhuma anotação prévia. O trabalho se restringe, portanto, à classificação automática offline de registros já delimitados.

O quarto foi a segmentação e a rotulagem. O sinal foi dividido em épocas de 30 s (3.000 amostras a 100 Hz), a mesma unidade da pontuação manual. Os rótulos de Rechtschaffen e Kales foram convertidos para o padrão AASM: os estágios 3 e 4 viraram N3, e W, 1, 2 e R viraram W, N1, N2 e REM. Épocas marcadas como movimento (M) ou não pontuadas (?) foram descartadas. Quando isso acontece no meio do sono, as épocas vizinhas deixam de ser contíguas no registro, e o contexto da seção 3.4 e as janelas das redes passam a tratá-las como vizinhas. A reconstrução da posição original das épocas, a partir dos hipnogramas e da mesma regra de corte, confere com os rótulos usados nos experimentos em todos os registros das duas bases (script conta_lacunas.py). Na Sleep-EDF-78 (a base de 78 sujeitos da seção 4.10), isso ocorreu em 288 épocas (128 de movimento e 160 sem pontuação), em 140 trechos de 47 das 153 noites, cerca de 0,15 % das épocas; na Sleep-EDF-20, foram 61 épocas de movimento, em 57 trechos de 17 das 39 noites, cerca de 0,14 %. Cada buraco atinge no máximo as 2 épocas vizinhas de cada lado nos modelos clássicos com contexto de ±2 e as 14 das janelas das redes. A fração de épocas removidas (cerca de 0,14 % a 0,15 %) não é a fração de previsões afetadas: uma única remoção pode entrar em várias janelas. Um limite superior, supondo que os vizinhos de cada lado de todo buraco sejam distintos, é de 4 épocas por buraco nos modelos clássicos com ±2 e de 28 nas redes. Com 57 trechos na Sleep-EDF-20, isso dá no máximo 228 épocas (0,54 %) e 1.596 (3,8 %); com 140 trechos na Sleep-EDF-78, 560 (0,29 %) e 3.920 (2,0 %). Na Sleep-EDF-20, a contagem exata de previsões cuja janela de ±14 atravessa alguma lacuna, já com a sobreposição entre buracos vizinhos e com as bordas dos registros, é de 1.514 épocas (3,58 %). Excluir essas previsões e recalcular as métricas muda cada uma em no máximo 0,006, e a diferença da CNN+LSTM para o Random Forest com ±2 no F1-macro passa de +0,0374 para +0,0373 (IC95% de 0,005 a 0,068). Nenhuma conclusão da seção 4.8 muda (script sensibilidade_lacunas.py, resultados/v36/sensibilidade_lacunas.json).

Para as redes neurais, que recebem o sinal bruto, cada época foi ainda padronizada isoladamente (média zero e desvio unitário dentro da própria época). Como cada época usa só a própria média e o próprio desvio, essa operação não leva informação do conjunto de teste para o treino. Ela remove, porém, a amplitude absoluta do sinal, informação relevante para o N3, cujas ondas lentas são definidas também por um limiar de 75 µV. Os modelos clássicos preservam essa informação no desvio padrão, na amplitude pico a pico e no logaritmo da potência total. Não foi testada uma normalização por registro.

## 3.3 Extração de características

Para os modelos clássicos, cada época foi descrita pelas 19 características da seção 2.5, que têm ali a fórmula e o significado. A PSD foi estimada pelo método de Welch (1967), com trechos de 4 s, janela de Hann (padrão da função welch do SciPy) e sobreposição de 50 % (2 s), e a potência total foi somada entre 0,5 e 30 Hz (VIRTANEN et al., 2020). As características foram:

- potência relativa em cada uma das cinco bandas (delta, teta, alfa, sigma e beta), ou seja, a potência da banda dividida pela potência total;
- logaritmo decimal da potência total;
- razões teta/delta, alfa/teta e beta/delta;
- frequência mediana e frequência de borda de 95 % (a frequência abaixo da qual estão 50 % e 95 % da potência);
- média, desvio padrão, assimetria, curtose e amplitude pico a pico da época;
- mobilidade e complexidade de Hjorth (HJORTH, 1970);
- taxa de cruzamentos por zero (em torno da média da época).

As estatísticas no tempo complementam o espectro: o desvio padrão e a amplitude pico a pico crescem no N3, e a curtose reage a eventos isolados como complexos K e artefatos. A Figura 5 mostra, com os dados deste trabalho, a distribuição de seis delas em cada estágio. A potência relativa delta cresce de W para N3, a sigma é maior no N2, e a beta e a frequência de borda de 95 % separam a vigília do N3. Em compensação, as caixas de N1 e REM se sobrepõem em quase todas as características, o mesmo que se viu no espectro da Figura 4.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f06_caracteristicas_por_estagio.png | Figura 5 – Distribuição de seis características por estágio nas 42.307 épocas (caixas entre os quartis, com a mediana; sem valores extremos) | Fonte: elaborado pelo autor (2026).

## 3.4 Contexto temporal (±2 épocas)

Como o técnico consulta as épocas vizinhas, foi testada uma variante com contexto. A cada época foram acrescentadas as 19 características das duas épocas anteriores e das duas seguintes do mesmo registro, num total de 95 características (5 × 19), o que corresponde a uma janela de 2,5 min centrada na época. Nas bordas do registro, onde a vizinha não existe, repetiu-se a própria época. O contexto nunca cruza de uma noite para outra.

Essa variante é uma forma simples de dar memória a um classificador que, por natureza, decide cada época isoladamente. Ela também serve de comparação para a LSTM, que aprende o contexto em vez de recebê-lo pronto.

Três pontos precisam ficar claros. O primeiro é que o contexto é bilateral: ele usa épocas posteriores à que está sendo classificada, o mesmo vale para a LSTM bidirecional, e por isso a classificação é offline, feita depois que a noite inteira foi gravada, como na revisão do exame pelo técnico. Os resultados não valem para um sistema que classifique em tempo real e só possa usar o passado. O segundo é que a quantidade de contexto é desigual: o Random Forest e o SVM enxergam 2 épocas de cada lado, e a previsão da CNN+LSTM, que combina até 15 janelas de 15 épocas, depende de até 14 épocas de cada lado. A diferença a favor da rede pode, em parte, vir dessa janela maior. A seção 4.11 refaz o Random Forest e os SVMs com 7 épocas de cada lado, o que dá uma janela de 15 épocas, do tamanho da sequência de entrada da rede, embora a previsão da rede ainda alcance até 14 épocas de cada lado. O terceiro é que todos os modelos, mesmo sem contexto explícito, recebem um contexto implícito do filtro FIR de fase zero (seção 3.2), de no máximo 5,5 s de cada lado de cada amostra; ele não foi medido nem removido, e é menor que o contexto explícito de épocas inteiras.

## 3.5 Protocolo de validação por sujeito

A avaliação usou validação cruzada com 5 dobras agrupadas por sujeito (GroupKFold do scikit-learn, sem embaralhamento). Em cada dobra, as épocas de 4 sujeitos ficam só no teste, e as dos outros 16, só no treino. Cada sujeito é testado exatamente uma vez. Como não há embaralhamento, a partição não depende da semente 42, que vale para os modelos. As dobras foram fixadas na primeira execução e reutilizadas por todos os modelos, como mostra o Quadro 2.

[TAB] Quadro 2 – Sujeitos de teste em cada dobra | Fonte: elaborado pelo autor (2026), a partir de resultados/semana1/resultados.json.
Dobra | Sujeitos de teste | Épocas de teste
0 | 13, 14, 16, 19 | 7.940
1 | 5, 8, 11, 17 | 8.611
2 | 0, 6, 10, 15 | 8.737
3 | 3, 4, 9, 12 | 8.563
4 | 1, 2, 7, 18 | 8.456

A razão de separar por sujeito, e não por época, é o vazamento de dados discutido na seção 2.6 (KAUFMAN et al., 2012). Épocas vizinhas da mesma pessoa são muito parecidas. Se uma época vai para o treino e a seguinte para o teste, o modelo pode acertar por reconhecer a pessoa, não o estágio, e o resultado fica otimista demais para um paciente novo. O código tem uma verificação automática que interrompe a execução se algum sujeito aparecer no treino e no teste da mesma dobra.

As métricas globais foram calculadas sobre as previsões fora da dobra das 42.307 épocas, ou seja, cada época foi prevista por um modelo que não a viu no treino. Também foram calculados a média e o desvio padrão amostral (com $n-1$ no denominador) das métricas entre as dobras, que indicam quanto o desempenho varia de um grupo de pessoas para outro. Os arquivos CSV de resultados guardam o desvio populacional (com $n$ no denominador), que com 5 dobras é cerca de 11 % menor; os desvios entre dobras citados no texto e nas tabelas são amostrais. A semente aleatória foi 42 nos experimentos principais; na repetição da Sleep-EDF-78, a CNN+LSTM também foi treinada com as sementes 43 e 44.

Como avaliação ampliada na mesma coorte, o mesmo protocolo foi repetido nos 78 sujeitos do estudo Sleep Cassette (153 noites, 195.462 épocas), com 10 dobras agrupadas por sujeito. O pré-processamento, as características e os hiperparâmetros foram os mesmos da Sleep-EDF-20. Os resultados estão na seção 4.10.

## 3.6 Modelos clássicos e hiperparâmetros

O Random Forest usou 300 árvores, mínimo de 2 amostras por folha e pesos de classe recalculados em cada amostra das árvores, para compensar o desbalanceamento. No scikit-learn 1.9.1, isso corresponde à opção class_weight = "balanced_subsample", e os demais parâmetros ficaram no padrão da biblioteca.

Foram treinados dois SVMs, ambos precedidos de padronização das características (StandardScaler). O ajuste da padronização (média e desvio) foi feito só com o treino de cada dobra e depois aplicado ao teste. O SVM com kernel RBF (SVC) usou C = 1, γ = "scale" (valor calculado a partir do número de características e da variância dos dados) e pesos de classe balanceados. O SVM linear (LinearSVC) entrou como referência rápida, com pesos balanceados e até 8.000 iterações. Diferentemente do SVC, o LinearSVC trata as cinco classes pela estratégia um contra todos.

Não houve busca sistemática de hiperparâmetros. Uma busca com validação aninhada exigiria um terceiro conjunto dentro de cada dobra, para que a escolha de C e γ não usasse o teste, e multiplicaria o tempo de execução. A comparação foi feita sob configurações fixas, e não entre os melhores desempenhos possíveis de cada algoritmo. Parte dos valores é o padrão da biblioteca (C = 1 e γ = scale no SVM, max_features = "sqrt" no Random Forest). O que ficou fixo, nesses dois casos, foram as regras, e não os valores efetivos, que mudam com o número de características d: o Random Forest sorteia int(√d) características por nó (4, 9 e 16 com d = 19, 95 e 285), e o γ do SVM RBF vale 1/(d · variância de X), isto é, 1/d com as características padronizadas (cerca de 0,053, 0,011 e 0,0035). Os demais valores foram fixados sem varredura, como as 300 árvores, o mínimo de 2 amostras por folha e os pesos de classe no Random Forest, e a taxa, o lote e a paciência das redes. A escolha do contexto de ±2 épocas e a análise de sensibilidade da seção 4.11 são exploratórias. Sem validação aninhada, não se pode excluir alguma influência dos resultados já observados sobre essas escolhas. Algoritmos diferentes têm sensibilidades diferentes a esses ajustes, então a comparação não afirma que cada um esteja no seu melhor ponto. Também não foi feita subamostragem: um teste prévio com 15 mil épocas indicou que o SVM RBF cabia no conjunto completo, com cerca de 34 mil épocas de treino por dobra.

## 3.7 Redes neurais (CNN e CNN com LSTM)

As redes foram implementadas em PyTorch (PASZKE et al., 2019) e treinadas no Kaggle Notebooks, com uma GPU NVIDIA Tesla T4. O Plano previa o Google Colab Pro; o Kaggle foi usado porque oferece a mesma classe de GPU e permite enviar e executar o notebook pela linha de comando, o que deixou a execução registrada em log. A entrada é o sinal bruto de cada época (3.000 amostras), com os mesmos sujeitos, o mesmo filtro, o mesmo recorte de vigília e as mesmas 5 dobras dos modelos clássicos. Antes de entrar na rede, cada época foi padronizada isoladamente (escore z dentro da própria época, seção 3.2).

A CNN processa cada época isoladamente. Ela tem três blocos convolucionais unidimensionais, inspirados no ramo de filtros pequenos do DeepSleepNet (SUPRATAK et al., 2017), como mostra a Figura 6:

- convolução com 64 filtros de 50 amostras (0,5 s) e passo 6, normalização em lote, ReLU, agrupamento máximo de 8 e dropout de 0,5, o que leva o comprimento de 3.000 para 492 e depois para 61 posições;
- convolução com 128 filtros de 8 amostras, normalização em lote, ReLU, agrupamento máximo de 4 e dropout de 0,5 (de 61 para 54 e depois 13 posições);
- convolução com 128 filtros de 8 amostras, normalização em lote e ReLU (6 posições).

A saída (128 canais × 6 posições = 768 valores) passa por uma camada densa de 128 neurônios com ReLU e dropout de 0,5, que gera o vetor de representação da época (embedding), e por uma camada final de 5 saídas, uma por classe. O primeiro filtro, de 0,5 s, tem o comprimento de um fuso do sono curto ou de meio ciclo de uma onda delta de 1 Hz. A CNN isolada tem 299.845 parâmetros treináveis, dos quais 645 ficam na camada final de classificação.

A segunda rede, chamada aqui de CNN+LSTM, trabalha sobre sequências de 15 épocas consecutivas (7,5 min) do mesmo registro. Em vez de receber 15 × 3.000 pontos brutos, ela recebe, para cada época, o embedding de 128 valores produzido pela CNN treinada na mesma dobra, que fica congelada. Sequências brutas tão longas tornariam o treino lento na T4, e por isso o treino também foi dividido em duas etapas, à maneira do DeepSleepNet (SUPRATAK et al., 2017). A diferença é que, aqui, a CNN permanece congelada na segunda etapa, sem ajuste fino dos seus pesos; no DeepSleepNet, os parâmetros da rede inteira ainda são ajustados nessa fase. A LSTM é bidirecional, tem 2 camadas com 128 unidades em cada sentido, dropout de 0,5 e uma camada de saída de 5 classes em cada posição da sequência. A parte recorrente, com o seu classificador, tem 660.741 parâmetros. Na inferência, a CNN entra só até o vetor de 128 valores, sem a camada final de 645 parâmetros, de modo que o total efetivo é 959.941 (299.200 + 660.741). A soma das duas redes completas, 960.586, inclui o classificador da CNN, que não é usado nessa etapa.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f07_arquitetura_cnn_lstm.png | Figura 6 – Arquitetura da CNN por época e da CNN com BiLSTM, com o tamanho da saída de cada bloco | Fonte: elaborado pelo autor (2026).

As janelas avançam uma época por vez, de modo que cada época do meio da noite aparece em 15 janelas, e as das bordas, em menos. Elas são montadas dentro de um mesmo registro e de uma mesma partição, e não atravessam sujeitos nem a fronteira entre treino e teste. O índice usado para exigir continuidade, porém, é o das épocas já mantidas depois do descarte de movimento e de trechos sem pontuação; quando há um buraco no registro original, a janela ainda pode reunir épocas que não eram vizinhas, como discutido na seção 3.2. Na avaliação, as saídas (logits) de todas as janelas que contêm a mesma época são combinadas por média, e a classe prevista é a de maior valor. Isso resulta numa única previsão por época, comparável à do Random Forest e do SVM. Os embeddings da CNN congelada foram extraídos com a rede em modo de avaliação (eval) e sem cálculo de gradiente.

Ambas as redes foram treinadas com o otimizador Adam (KINGMA; BA, 2014), taxa de aprendizado de 0,001, lotes de 64 exemplos, até 25 passadas completas pelo conjunto de treino (as epochs do jargão de redes neurais, que não devem ser confundidas com as épocas de 30 s do sinal) e precisão mista na GPU. A função de perda foi a entropia cruzada ponderada da equação (15), com o peso da classe $k$ igual a $n/(5\,n_k)$, calculado com as épocas de treino da dobra.

Para decidir quando parar, dois dos 16 sujeitos de treino de cada dobra, os dois de maior identificador, foram retirados do treino e usados como validação: 17 e 18 na dobra 0, 18 e 19 nas dobras 1 a 3, e 17 e 19 na dobra 4. O critério é determinístico e reproduzível, e evita escolher os sujeitos de validação olhando o teste. Não foi demonstrado, porém, que esses dois sujeitos representem os demais, e o identificador pode estar ligado à ordem de organização da coorte; essa escolha é, portanto, uma fonte possível de viés, não medida aqui. Ao fim de cada passada, a rede era avaliada nesses dois sujeitos, e os pesos com o maior F1-macro de validação eram guardados. O treino parava quando esse F1-macro não melhorava por 5 passadas seguidas, com tolerância de $10^{-4}$ (parada antecipada, ou early stopping), e o teste usava os pesos guardados. O conjunto de teste não participa dessa decisão. Isso cria uma diferença em relação aos modelos clássicos que precisa ser declarada: as redes treinam com 14 sujeitos, e o Random Forest e o SVM com 16.

## 3.8 Resumo dos hiperparâmetros

A Tabela 2 reúne a configuração de todos os modelos. Os valores da tabela foram fixados sem busca sistemática. A escolha do contexto de ±2 e a análise de sensibilidade da seção 4.11 são exploratórias, e, sem validação aninhada, não se pode excluir alguma influência dos resultados já observados sobre essas decisões.

[TAB] Tabela 2 – Hiperparâmetros dos modelos | Fonte: elaborado pelo autor (2026). {larg=3.6;4.4;8.0}
Modelo | Entrada | Hiperparâmetros
Random Forest | 19 ou 95 características (285 na seção 4.11) | 300 árvores; mínimo de 2 amostras por folha; max_features = sqrt (√d características por nó); class_weight = balanced_subsample; semente 42
SVM RBF (SVC) | 19 ou 95 características padronizadas (285 na seção 4.11) | C = 1; γ = scale (1/d com dados padronizados); class_weight = balanced; um contra um
SVM linear (LinearSVC) | 19 ou 95 características padronizadas (285 na seção 4.11) | C = 1; class_weight = balanced; até 8.000 iterações; um contra todos
CNN por época | sinal bruto, 1 × 3.000, escore z | 3 blocos convolucionais (64/50/6, 128/8, 128/8); densa de 128; dropout 0,5; 299.845 parâmetros (299.200 sem o classificador final)
CNN+LSTM | 15 embeddings de 128 | BiLSTM com 2 camadas de 128 por sentido; dropout 0,5; janela de 15 épocas com passo 1; média dos logits; 660.741 parâmetros na parte recorrente; 959.941 no total efetivo da inferência
Treino das redes | – | Adam, taxa 0,001; lote 64; até 25 passadas; paciência 5 no F1-macro de validação, com tolerância de $10^{-4}$; entropia cruzada ponderada; precisão mista; semente 42 + dobra

## 3.9 Métricas e teste estatístico

Todos os modelos foram avaliados com acurácia, F1 por classe, F1-macro e kappa de Cohen, calculados com o scikit-learn sobre as previsões fora da dobra, e com a matriz de confusão absoluta e normalizada por linha (revocação). Nas métricas globais, o F1-macro e o F1 por classe usam as cinco classes como rótulos (labels). Nas métricas por sujeito, o mesmo conjunto de rótulos é mantido e uma classe ausente no registro daquela pessoa entra com F1 igual a zero (zero_division = 0). Isso ocorre com o N3 em 6 dos 78 sujeitos da Sleep-EDF-78 (sujeitos 33, 34, 64, 72, 73 e 74) e puxa para baixo a média do F1-macro por sujeito. A discussão dá mais peso ao F1-macro e ao F1 do N1 do que à acurácia, pelos motivos da seção 2.11. As métricas globais pesam cada época por igual, então um sujeito com duas noites longas influi mais do que outro com uma noite curta. A média por sujeito, em que cada pessoa pesa igual, aparece na seção 4.8 e na seção 4.10.

A comparação principal é entre a CNN+LSTM, o melhor modelo em F1-macro, e o Random Forest com contexto, o melhor em acurácia. Essa escolha dos dois modelos foi feita depois de observadas as métricas de teste, e por isso a análise estatística que se segue é exploratória, e não uma hipótese confirmatória definida de antemão. Os intervalos de confiança bootstrap apresentados neste trabalho são marginais, de 95 %, sem ajuste de multiplicidade: não devem ser lidos, em conjunto, como uma família com cobertura conjunta de 95 %. Foram usados os três procedimentos da seção 2.12. Os testes t pareado e de Wilcoxon foram aplicados às métricas das 5 dobras, com a função ttest_rel e a função wilcoxon (modo exato) do SciPy (VIRTANEN et al., 2020). O bootstrap por sujeito usou 10.000 reamostragens dos 20 sujeitos, com semente 42. Para isso, as previsões época a época das redes foram regeneradas em CPU a partir dos pesos salvos no Kaggle, e as do Random Forest com contexto, reexecutando o modelo. As duas regenerações reproduziram as métricas globais já publicadas (por exemplo, acurácia de 0,8084 para a CNN+LSTM e de 0,8152 para o Random Forest com contexto) e também as matrizes de confusão completas, célula a célula, para a CNN+LSTM, a CNN por época e o Random Forest com contexto. Métricas e matrizes iguais são compatíveis com previsões iguais, mas não as garantem: os vetores de previsão originais da Sleep-EDF-20 não foram guardados, e por isso a comparação época a época não pôde ser feita. O mesmo teste por dobra foi repetido contra o SVM RBF com contexto, que tem o segundo maior F1-macro.

Na Sleep-EDF-78, os testes de Wilcoxon e t pareado usam as 10 dobras, e o bootstrap reamostra os 78 sujeitos 10.000 vezes. Também se contou em quantos sujeitos cada modelo teve a métrica maior, e o Wilcoxon pareado foi aplicado às 78 diferenças por sujeito. Esse teste é separado do Wilcoxon por dobra (n = 10) e tem valor-p próprio. Com 10 pares, o menor valor-p bilateral do Wilcoxon é 0,0020, contra 0,0625 com 5 pares.

Os valores-p dos testes por dobra e do Wilcoxon por sujeito foram também ajustados pelo procedimento de Holm (HOLM, 1979), dentro de famílias fixadas depois da escolha exploratória das duas comparações e das quatro métricas, e antes do cálculo do ajuste de Holm. Essas famílias não foram definidas antes de se verem os resultados. Cada família reúne as 8 hipóteses correspondentes a 4 métricas (acurácia, F1-macro, κ e F1 do N1) e 2 comparações (CNN+LSTM contra o Random Forest com contexto e contra o SVM RBF com contexto). Há uma família para o Wilcoxon por dobra e outra para o t pareado na Sleep-EDF-20, o mesmo par na Sleep-EDF-78, e uma quinta família para o Wilcoxon sobre as 78 diferenças por sujeito. O ajuste de cada família é independente dos demais. Os valores originais e os ajustados estão nas seções 4.8 e 4.10.

## 3.10 Ambiente computacional e reprodutibilidade

Os modelos clássicos rodaram em CPU (processador Intel Xeon com 8 núcleos), com Python 3.13.5, MNE 1.13.2, scikit-learn 1.9.1, NumPy 2.5.4, SciPy 1.18.1, Pandas 3.1.1 e Matplotlib 3.11.2 (HARRIS et al., 2020; VIRTANEN et al., 2020). O arquivo de resultados da primeira etapa registra 66,1 s de execução do script do Random Forest, com as duas validações cruzadas, o modelo usado na Figura 9 e as figuras. Esse tempo não inclui a extração de características, que já estava gravada em arquivo quando o script rodou. O script dos quatro SVMs levou 290,9 s.

As redes rodaram no Kaggle com Python 3.13.16, PyTorch 2.11.0+cu130, scikit-learn 1.6.1, NumPy 2.1.3 e Pandas 2.3.3, numa GPU Tesla T4 (o ambiente oferecia duas, e só uma foi usada). O laço das 5 dobras levou 511,2 s: 295,9 s de treino da CNN, 195,6 s de treino da LSTM e 19,7 s de previsão no teste e de cálculo dos embeddings. Os dados foram enviados ao Kaggle como um conjunto de dados privado, com as mesmas épocas usadas pelos modelos clássicos. A semente foi fixada e o cuDNN foi configurado em modo determinístico, mas uma nova execução na GPU pode ter variações pequenas nos últimos dígitos.

O código dos experimentos nas duas bases (preparação dos dados, extração de características, modelos clássicos, redes neurais, testes estatísticos e figuras), as versões das bibliotecas, a ordem de execução dos scripts e as tabelas de resultados estão num repositório público no GitHub (CUNHA, 2026), disponível em https://github.com/magnxor/sleepmleeg. O commit correspondente a esta versão da monografia é o 7a2052b (https://github.com/magnxor/sleepmleeg/tree/7a2052b). Os dados da Sleep-EDF não estão no repositório e são baixados do PhysioNet pelos scripts. As previsões época a época estão em resultados/ no repositório, o que permite refazer os testes estatísticos sem treinar de novo e sem os pesos das redes, e a análise da seção 4.11 está nos scripts sens_contexto.py e sens_bootstrap.py. A contagem das lacunas temporais e a exclusão das previsões afetadas estão em conta_lacunas.py e sensibilidade_lacunas.py. Os registros de execução e os pesos das redes ficaram numa pasta do projeto no Google Drive, fora do repositório por causa do tamanho. O Apêndice A traz os trechos principais do código da extração de características e do treino da CNN; o laço completo da validação cruzada e o treino da BiLSTM estão nos scripts do repositório.

# 4 RESULTADOS E DISCUSSÃO

## 4.1 Distribuição das classes

A Tabela 3 e a Figura 7 mostram quantas épocas há de cada estágio depois do recorte da vigília. O N2 responde por 42,07 % das épocas, e o N1, por 6,63 %. Essa diferença de mais de seis vezes explica o uso de pesos de classe em todos os modelos e o destaque dado ao F1-macro. O N1 é a classe com menos épocas na Sleep-EDF-20; na Sleep-EDF-78 (seção 4.10), a menor é o N3.

[TAB] Tabela 3 – Distribuição das épocas por estágio (20 sujeitos, 39 noites) | Fonte: elaborado pelo autor (2026).
Estágio | Épocas | Percentual (%)
W | 8.284 | 19,58
N1 | 2.804 | 6,63
N2 | 17.799 | 42,07
N3 | 5.703 | 13,48
REM | 7.717 | 18,24
Total | 42.307 | 100,00

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f05_distribuicao_classes.png | Figura 7 – Número de épocas por estágio do sono | Fonte: elaborado pelo autor (2026).

## 4.2 Random Forest

A Tabela 4 traz o desempenho do Random Forest com as 19 características da própria época (baseline) e com o contexto de ±2 épocas (95 características).

[TAB] Tabela 4 – Desempenho do Random Forest (validação por sujeito, 5 dobras) | Fonte: elaborado pelo autor (2026).
Modelo | Acurácia | F1-macro | κ | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM
RF baseline (19) | 0,783 | 0,693 | 0,703 | 0,805 | 0,247 | 0,863 | 0,860 | 0,689
RF + contexto (95) | 0,815 | 0,727 | 0,746 | 0,853 | 0,285 | 0,875 | 0,873 | 0,751

Sem contexto, o Random Forest acertou 78,3 % das épocas, com κ = 0,703. Entre as dobras, a acurácia foi de 0,783 ± 0,047 (média ± desvio padrão), e a pior dobra (sujeitos 5, 8, 11 e 17) ficou em 0,746. A variação entre dobras mostra que o desempenho depende das pessoas testadas, o que reforça a necessidade de avaliar por sujeito.

O contexto de ±2 épocas elevou a acurácia para 81,5 % e o κ para 0,746, na faixa de concordância substancial de Landis e Koch (1977). Todas as classes melhoraram, e o REM teve o maior ganho de F1 (de 0,689 para 0,751). O resultado está de acordo com a prática do técnico, que também consulta as épocas vizinhas.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f10_matrizes_classicos.png | Figura 8 – Matrizes de confusão do Random Forest e do SVM RBF, ambos com contexto ±2 (contagens e percentual por linha) | Fonte: elaborado pelo autor (2026).

O painel esquerdo da Figura 8 mostra onde estão os erros do Random Forest com contexto. N2 e N3 têm revocação perto de 0,87, porque fusos e ondas lentas deixam marcas espectrais claras. O N1 é o ponto fraco: só 22,4 % das épocas N1 foram reconhecidas, 35,2 % foram classificadas como REM, 21,0 % como N2 e 20,6 % como W. O N1 é um estágio de transição, e no EEG ele se parece com o REM (ambos têm baixa amplitude e frequência mista). Sem o EOG e o EMG, que o técnico usa para identificar o REM, a separação pelo EEG de um só canal fica difícil. A mesma dificuldade aparece entre avaliadores humanos, cuja concordância no N1 foi de 63,0 % (ROSENBERG; VAN HOUT, 2013).

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f09_importancia_rf.png | Figura 9 – Importância das características no Random Forest baseline (redução média da impureza de Gini, modelo treinado com todas as épocas apenas para interpretação) | Fonte: elaborado pelo autor (2026).

As características mais importantes para o Random Forest baseline (Figura 9) foram a potência relativa beta (0,112), a razão beta/delta (0,106), a potência relativa sigma (0,093), o logaritmo da potência total (0,088) e o desvio padrão da época (0,081). A ordem faz sentido fisiológico: a atividade rápida (beta) separa a vigília do sono, a razão beta/delta, alta na vigília e muito baixa no N3, separa os extremos, a banda sigma contém os fusos do N2, e a potência total e o desvio crescem com as ondas lentas do N3. A importância por impureza tende a favorecer características com muitos pontos de corte possíveis, em geral as contínuas. Características correlacionadas entre si podem ter a importância diluída, cada uma recebendo só uma fração do crédito (STROBL et al., 2007). Por isso essa ordem deve ser lida como indicação, não como medida exata.

## 4.3 SVM

A Tabela 5 traz os quatro SVMs, nas mesmas dobras e com as mesmas características.

[TAB] Tabela 5 – Desempenho dos SVMs (validação por sujeito, 5 dobras) | Fonte: elaborado pelo autor (2026). {larg=4.0;1.8;1.8;1.2;1.2;1.2;1.2;1.2;1.7}
Modelo | Acurácia | F1-macro | κ | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM
SVM linear (19) | 0,756 | 0,672 | 0,670 | 0,768 | 0,253 | 0,848 | 0,828 | 0,661
SVM RBF (19) | 0,751 | 0,694 | 0,670 | 0,782 | 0,324 | 0,844 | 0,844 | 0,679
SVM linear + contexto (95) | 0,796 | 0,729 | 0,724 | 0,821 | 0,382 | 0,865 | 0,843 | 0,735
SVM RBF + contexto (95) | 0,790 | 0,740 | 0,721 | 0,836 | 0,411 | 0,854 | 0,858 | 0,745

O contexto também ajudou o SVM: com o kernel RBF, a acurácia passou de 0,751 para 0,790, e o F1-macro de 0,694 para 0,740. Entre as dobras, o SVM RBF com contexto teve acurácia de 0,791 ± 0,064 e F1-macro de 0,739 ± 0,066.

O kernel RBF teve acurácia parecida com a do linear (até 0,006 abaixo), mas F1 do N1 maior nas duas variantes (0,324 contra 0,253 sem contexto e 0,411 contra 0,382 com contexto). A fronteira curva separa melhor o N1 de seus vizinhos, o que sugere que essa separação não é linear no espaço das características. O preço é o tempo: no conjunto com contexto, o RBF levou 165,5 s, e o linear, 30,0 s.

O painel direito da Figura 8 mostra um padrão diferente do Random Forest. O SVM RBF com contexto reconheceu 56,2 % das épocas N1 (1.577 de 2.804), contra 22,4 % no Random Forest com contexto. Em troca, passou a prever N1 em épocas que eram de outros estágios: 7,0 % das épocas N2 e 14,3 % das épocas REM foram classificadas como N1, e a precisão do N1 ficou em 0,324. O N3 chegou a uma revocação de 0,933, acima da do Random Forest com contexto (0,878), mas 6,8 % das épocas N2 foram classificadas como N3.

## 4.4 Comparação entre Random Forest e SVM

A Tabela 6 coloca lado a lado o Random Forest e o SVM RBF, ambos com contexto de ±2 épocas. O RBF foi o SVM de maior F1-macro e F1 do N1; o linear com o mesmo contexto teve acurácia um pouco maior (0,796 contra 0,790, Tabela 5). Qual é a melhor variante do SVM depende, portanto, da métrica.

[TAB] Tabela 6 – Random Forest e SVM RBF com contexto ±2 | Fonte: elaborado pelo autor (2026).
Métrica | RF + contexto | SVM RBF + contexto
Acurácia | 0,815 | 0,790
F1-macro | 0,727 | 0,740
κ de Cohen | 0,746 | 0,721
F1 do N1 | 0,285 | 0,411
Revocação do N1 | 0,224 | 0,562
F1 do N2 | 0,875 | 0,854

Os dois modelos apresentam perfis distintos. O Random Forest acerta mais épocas no total e tem κ maior. O SVM RBF tem F1-macro maior porque trata melhor o N1, a classe com menos épocas na Sleep-EDF-20. A diferença na acurácia vem principalmente do N2: como ele é 42 % da base, perder um pouco de N2 pesa mais na acurácia do que ganhar bastante no N1. Comparar essa diferença com o desvio padrão de cada modelo entre as dobras não basta: o que importa numa comparação pareada é a distribuição das diferenças, o mesmo raciocínio da seção 4.8. Nas 5 dobras, o Random Forest teve acurácia maior em todas (diferença média de +0,025; Wilcoxon p = 0,0625; t pareado p = 0,096) e o SVM RBF teve F1 do N1 maior em todas (diferença média de −0,120 no Random Forest menos o SVM; Wilcoxon p = 0,0625; t pareado p = 0,042). No F1-macro, o SVM RBF foi maior em 4 das 5 dobras (diferença média de −0,013; Wilcoxon p = 0,4375; t pareado p = 0,341), e no κ o Random Forest foi maior em 4 (diferença média de +0,024; Wilcoxon p = 0,125; t pareado p = 0,15). Com 5 dobras o Wilcoxon não desce de 0,0625, e a evidência por dobra é limitada. O perfil, porém, é estável: o Random Forest leva vantagem na acurácia e o SVM RBF, no N1.

## 4.5 Rede neural convolucional (CNN)

A Tabela 7 traz o resultado global das duas redes, e a Tabela 8, o resultado em cada dobra com o número de passadas de treino.

[TAB] Tabela 7 – Desempenho das redes neurais (validação por sujeito, 5 dobras) | Fonte: elaborado pelo autor (2026).
Modelo | Acurácia | F1-macro | κ | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM
CNN por época | 0,733 | 0,688 | 0,652 | 0,824 | 0,322 | 0,810 | 0,805 | 0,681
CNN+LSTM | 0,808 | 0,765 | 0,744 | 0,882 | 0,437 | 0,844 | 0,827 | 0,834

[TAB] Tabela 8 – Resultados das redes por dobra e passadas de treino (a melhor passada é a dos pesos usados no teste) | Fonte: elaborado pelo autor (2026). Desvio padrão amostral entre as 5 dobras.
Dobra | CNN: acurácia | CNN: F1-macro | CNN: passadas (melhor) | CNN+LSTM: acurácia | CNN+LSTM: F1-macro | LSTM: passadas (melhor)
0 | 0,795 | 0,736 | 25 (21) | 0,855 | 0,782 | 15 (10)
1 | 0,673 | 0,624 | 16 (11) | 0,743 | 0,695 | 7 (2)
2 | 0,765 | 0,693 | 8 (3) | 0,860 | 0,823 | 8 (3)
3 | 0,681 | 0,653 | 20 (15) | 0,768 | 0,736 | 8 (3)
4 | 0,758 | 0,730 | 14 (9) | 0,819 | 0,787 | 10 (5)
Média | 0,734 | 0,687 | – | 0,809 | 0,765 | –
Desvio padrão | 0,054 | 0,049 | – | 0,052 | 0,050 | –

Sozinha, a CNN acertou 73,3 % das épocas, com F1-macro de 0,688 e κ = 0,652. É o pior resultado em acurácia entre os modelos testados, abaixo do Random Forest baseline (0,783), que também decide cada época sem contexto. Em F1-macro, a CNN (0,688) fica no nível do Random Forest baseline (0,693) e do SVM RBF baseline (0,694). A comparação mais direta da CNN é com esses dois modelos sem contexto, que também decidem cada época isoladamente. Ela não isola o efeito da representação, porque os modelos diferem também na capacidade, no otimizador, na parada antecipada e no número de sujeitos no ajuste (14 contra 16). Nessa configuração, com 14 sujeitos de treino, aprender as características a partir do sinal bruto não superou as 19 características definidas manualmente.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f11_matrizes_redes.png | Figura 10 – Matrizes de confusão da CNN por época e da CNN+LSTM (contagens e percentual por linha) | Fonte: elaborado pelo autor (2026).

O painel esquerdo da Figura 10 mostra de onde vem a perda. A CNN prevê N1 demais: reconheceu 53,6 % das épocas N1, mas a precisão do N1 ficou em 0,230, porque 21,4 % das épocas W (1.772) e 24,0 % das épocas REM (1.853) foram classificadas como N1. O N2 também teve classificações dispersas, com 12,3 % das épocas indo para N3 e 8,8 % para REM. Esse comportamento é consistente com os pesos de classe: o N1 tem o maior peso na perda, e uma rede que só vê 30 s tem dificuldade em distinguir um N1 de um REM ou de uma vigília tranquila, que têm EEG parecido (Quadro 1). Errar a favor da classe mais cara é o caminho que a perda ponderada incentiva.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f08_curvas_treino.png | Figura 11 – Perda de treino e F1-macro de validação a cada passada, por dobra, para a CNN e para a BiLSTM (valores extraídos do registro de execução) | Fonte: elaborado pelo autor (2026).

A Figura 11 mostra o treino. Na CNN, a perda de treino cai de forma contínua em todas as dobras, mas o F1-macro de validação oscila de uma passada para outra, e o melhor valor de cada dobra ficou entre 0,61 e 0,72. A dobra 0 foi a única em que a CNN usou as 25 passadas sem que a parada antecipada fosse acionada: a melhor validação veio na passada 21, e o limite de 25 chegou antes de completar 5 passadas sem melhora. Na dobra 2, ao contrário, a melhor passada foi a terceira. Essa variação sugere que dois sujeitos de validação são pouco para escolher o ponto de parada com precisão, uma limitação que a seção 4.12 retoma.

## 4.6 CNN com LSTM bidirecional

Com a sequência de 15 épocas, houve uma melhora substancial no desempenho. A CNN+LSTM acertou 80,8 % das épocas, com F1-macro de 0,765 e κ = 0,744 (Tabela 7). Sobre a CNN da qual ela recebe os embeddings, o ganho foi de 7,5 pontos percentuais na acurácia e de 0,077 no F1-macro, e a CNN+LSTM foi melhor nas 5 dobras (Tabela 8). Como a CNN fica congelada, a interpretação natural é que o ganho vem de olhar as épocas vizinhas. Essa leitura é uma hipótese, não uma prova de causa: a BiLSTM também acrescenta parâmetros (660.741 na parte recorrente) e uma nova camada de classificação. Isolar o efeito exclusivamente temporal exigiria uma ablação, por exemplo a mesma BiLSTM recebendo uma sequência de uma só época, que não foi feita.

O painel direito da Figura 10 mostra onde o contexto ajudou. As épocas REM classificadas como N1 caíram de 1.853 para 833, as N1 classificadas como REM, de 807 para 278, e as W classificadas como N1, de 1.772 para 1.072. O F1 do REM subiu de 0,681 para 0,834, e o do N1, de 0,322 para 0,437, com revocação de 62,3 % e precisão de 0,337. Uma época isolada de baixa amplitude pode ser N1 ou REM, mas uma época no meio de dez minutos de REM quase certamente é REM. É a mesma lógica das regras de continuidade da AASM (seção 2.4).

O contexto não resolveu tudo. O N2 ainda perde épocas para o N1 (8,3 %) e para o N3 (8,0 %), e o F1 do N2 da CNN+LSTM (0,844) ficou abaixo do Random Forest com contexto (0,875). Como o N2 é 42 % da base, essa diferença pesa na acurácia. A LSTM também convergiu rápido: a melhor validação veio entre a 2ª e a 10ª passada, o que é esperado porque ela parte de embeddings já treinados e tem só uma tarefa, a de combinar as épocas.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f14_hipnograma_SC4001E.png | Figura 12 – Hipnograma real e previsto da primeira noite do sujeito 0 (registro SC4001E, 841 épocas, testado na dobra 2) | Fonte: elaborado pelo autor (2026).

A Figura 12 mostra uma noite inteira de um sujeito de teste. Os dois modelos acompanham os ciclos de sono, com o N3 concentrado no começo da noite e os períodos de REM nos lugares certos. A CNN+LSTM acertou 87,5 % das épocas dessa noite, e o Random Forest com contexto, 85,5 %. As diferenças aparecem nas transições, onde o modelo troca de estágio por uma ou duas épocas, e nas épocas de N1 curtas, que ambos perdem com frequência.

## 4.7 Comparação entre os seis modelos

A Tabela 9 reúne as seis variantes principais. Os SVMs lineares não entram nessa tabela nem na Figura 13; seus números estão na Tabela 5 e, com janela de 15 épocas, na Tabela 17. A Figura 13 mostra o F1 de cada classe, e a Figura 14, a dispersão das métricas entre as dobras.

[TAB] Tabela 9 – Comparação entre os seis modelos (métricas globais e média ± desvio entre as 5 dobras) | Fonte: elaborado pelo autor (2026).
Modelo | Acurácia | F1-macro | κ | F1 N1 | F1-macro por dobra
RF baseline | 0,783 | 0,693 | 0,703 | 0,247 | 0,690 ± 0,051
RF + contexto | 0,815 | 0,727 | 0,746 | 0,285 | 0,726 ± 0,058
SVM RBF baseline | 0,751 | 0,694 | 0,670 | 0,324 | 0,693 ± 0,061
SVM RBF + contexto | 0,790 | 0,740 | 0,721 | 0,411 | 0,739 ± 0,066
CNN por época | 0,733 | 0,688 | 0,652 | 0,322 | 0,687 ± 0,049
CNN+LSTM | 0,808 | 0,765 | 0,744 | 0,437 | 0,765 ± 0,050

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f12_f1_por_classe.png | Figura 13 – F1 por classe dos seis modelos no conjunto de teste | Fonte: elaborado pelo autor (2026).

Dois grupos aparecem. Em acurácia e κ, o Random Forest com contexto (0,815 e 0,746) e a CNN+LSTM (0,808 e 0,744) ficam próximos, à frente dos demais. Em F1-macro e no F1 do N1, a CNN+LSTM lidera (0,765 e 0,437), seguida do SVM RBF com contexto (0,740 e 0,411), e o Random Forest com contexto fica atrás (0,727 e 0,285). A Figura 13 mostra a troca: o Random Forest com contexto tem o melhor F1 no N2 e no N3, e a CNN+LSTM, o melhor em W, N1 e REM.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f13_metricas_por_dobra.png | Figura 14 – F1-macro e κ de cada modelo nas 5 dobras (pontos) e sua distribuição (caixas) | Fonte: elaborado pelo autor (2026).

A Figura 14 mostra que a variação entre dobras é da mesma ordem que as diferenças entre os melhores modelos. Nas 5 dobras, o desvio padrão do F1-macro fica entre 0,049 e 0,066, enquanto a diferença entre a CNN+LSTM e o Random Forest com contexto é de 0,038 entre as médias por dobra. Isso não quer dizer que a diferença seja ruído, porque as dobras são as mesmas para os dois modelos e os resultados andam juntos: uma dobra difícil é difícil para todos. A forma correta de avaliar é comparar os pares, que é o que faz a seção 4.8.

## 4.8 Teste estatístico: CNN+LSTM contra Random Forest com contexto

A Tabela 10 traz o resultado dos três procedimentos para a diferença CNN+LSTM menos Random Forest com contexto. Valores positivos favorecem a CNN+LSTM.

[TAB] Tabela 10 – Diferença CNN+LSTM − RF com contexto ±2: testes pareados por dobra (n = 5) e bootstrap por sujeito (10.000 reamostragens) | Fonte: elaborado pelo autor (2026), a partir de resultados/estatistica/teste_estatistico.json. {larg=2.2;2.2;2.5;2.1;1.9;2.1;3.0}
Métrica | Diferença média nas dobras | Dobras com vantagem da CNN+LSTM | Wilcoxon (p) | t pareado (p) | Diferença global | IC95% bootstrap
Acurácia | −0,006 | 2 de 5 | 0,625 | 0,586 | −0,007 | [−0,030; 0,015]
F1-macro | +0,038 | 5 de 5 | 0,0625 | 0,039 | +0,037 | [0,006; 0,068]
κ de Cohen | −0,001 | 3 de 5 | 1,000 | 0,966 | −0,002 | [−0,031; 0,026]
F1 do N1 | +0,152 | 5 de 5 | 0,0625 | 0,024 | +0,153 | [0,073; 0,234]

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f15_bootstrap_diferencas.png | Figura 15 – Distribuição bootstrap da diferença CNN+LSTM − RF com contexto ±2 em cada métrica, com o IC95% (tracejado) e o zero (vermelho) | Fonte: elaborado pelo autor (2026).

O resultado separa as métricas em dois grupos. No F1-macro e no F1 do N1, a CNN+LSTM foi melhor nas 5 dobras, e o intervalo de confiança do bootstrap não inclui o zero: [0,006; 0,068] no F1-macro e [0,073; 0,234] no N1. A diferença no F1-macro foi positiva em 98,9 % das reamostragens, e a do N1, em todas. Na acurácia e no κ, a diferença é praticamente nula, e os intervalos ficam centrados perto do zero ([−0,030; 0,015] e [−0,031; 0,026]). Com estes dados, não houve diferença detectável entre os dois modelos em acurácia e κ, e a CNN+LSTM é melhor em F1-macro e no N1.

Os testes por dobra precisam ser lidos com a ressalva do tamanho da amostra. O Wilcoxon deu p = 0,0625 no F1-macro e no N1, que é o menor valor possível com 5 pares (seção 2.12). Ele não pode dar mais evidência do que isso, e não atinge 0,05 por construção. O t pareado deu p = 0,039 e 0,024, mas depende de normalidade, que não dá para verificar com 5 valores. Além disso, foram testadas 4 métricas em 2 comparações, que formam a família de 8 hipóteses da seção 3.9. Depois do ajuste de Holm, nenhum dos 8 valores-p do Wilcoxon por dobra e nenhum dos 8 do t pareado fica abaixo de 0,05: o menor p ajustado no t pareado é 0,189 (F1 do N1 contra o Random Forest) e, no Wilcoxon, 0,50. A evidência desses testes por dobra, portanto, é limitada, e a evidência principal na Sleep-EDF-20 continua a ser o intervalo do bootstrap por sujeito, que usa os 20 sujeitos e não só as 5 dobras. Os testes por dobra ainda têm a ressalva da seção 2.12: os treinos das dobras se sobrepõem, o que pode tornar os valores-p um pouco otimistas. A seção 4.10 repete os testes com 10 dobras e 78 sujeitos e apresenta os valores ajustados por Holm.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f16_comparacao_por_sujeito.png | Figura 16 – F1-macro e F1 do N1 de cada um dos 20 sujeitos no Random Forest com contexto e na CNN+LSTM (laranja: CNN+LSTM maior; azul: menor) | Fonte: elaborado pelo autor (2026).

A Figura 16 mostra o mesmo resultado sujeito a sujeito. A CNN+LSTM teve F1-macro maior em 14 dos 20 sujeitos e F1 do N1 maior em 15, mas acurácia maior em só 10 e κ maior também em 10. A vantagem no F1-macro não vem de poucos sujeitos excepcionais, mas também não é universal: em 6 sujeitos o Random Forest com contexto foi melhor. A média das métricas por sujeito, em que cada pessoa pesa igual, fica próxima das métricas globais na Sleep-EDF-20: F1-macro de 0,762 ± 0,074 (mediana 0,773) na CNN+LSTM e de 0,720 ± 0,070 (mediana 0,726) no Random Forest com contexto, contra 0,765 e 0,727 no cálculo global (resultados/v36/resumo_por_sujeito.json).

Contra o SVM RBF com contexto, o segundo maior F1-macro, só foi possível o teste por dobra, porque as previsões época a época do SVM não foram regeneradas. A CNN+LSTM foi melhor em 4 das 5 dobras no F1-macro (diferença média de +0,025; Wilcoxon p = 0,125; t pareado p = 0,038) e nas 5 dobras no N1 (+0,032; Wilcoxon p = 0,0625; t pareado p = 0,048). Na acurácia, a diferença média foi de +0,018, com Wilcoxon p = 0,19 e t pareado p = 0,13. A direção favorece a CNN+LSTM, mas com 5 dobras a diferença para o SVM não pode ser considerada estabelecida. Na Sleep-EDF-78, com 10 dobras, a mesma direção apareceu em todas as métricas (seção 4.10).

Há ainda um limite comum a todos esses números. O bootstrap trata os pesos das redes como fixos. Ele mede quanto o resultado mudaria com outro grupo de pessoas testadas, mas não quanto mudaria se as redes fossem treinadas de novo com outra semente ou outros sujeitos de validação. Como a Figura 11 mostra que a escolha do ponto de parada variou bastante, essa segunda fonte de incerteza existe e não foi medida na Sleep-EDF-20. Na Sleep-EDF-78, a CNN+LSTM foi treinada com três sementes, e a seção 4.10 mostra que essa variação ficou bem abaixo das diferenças entre os modelos.

## 4.9 Comparação com a literatura

A Tabela 11 repete, da Tabela 1, os trabalhos avaliados na Sleep-EDF-20 e acrescenta os dois melhores modelos deste trabalho.

[TAB] Tabela 11 – Resultados deste trabalho e da literatura na Sleep-EDF-20 (canal Fpz-Cz) | Fonte: elaborado pelo autor (2026), com dados da Tabela 1. O número entre parênteses é o de sujeitos disponíveis para ajuste e validação. Nos trabalhos publicados, vem do protocolo de 20 dobras, que deixa 19 sujeitos; nem todos informam como os dividiram entre ajuste e validação. Neste trabalho, as redes usaram 14 dos 16 no ajuste dos pesos e 2 na parada antecipada, e o Random Forest usou os 16 no ajuste. {larg=6.0;2.8;2.0;2.1;1.5;1.6}
Trabalho | Dobras (sujeitos disponíveis) | Acurácia (%) | F1-macro (%) | κ | F1 N1 (%)
DeepSleepNet (SUPRATAK et al., 2017) | 20 (19) | 82,0 | 76,9 | 0,76 | 46,6
SleepEEGNet (MOUSAVI; AFGHAH; ACHARYA, 2019) | 20 (19) | 84,3 | 79,7 | 0,79 | 52,2
TinySleepNet (SUPRATAK; GUO, 2020) | 20 (19) | 85,4 | 80,5 | 0,80 | 51,4
AttnSleep, 3 épocas (ELDELE et al., 2021) | 20 (19) | 85,6 | 80,9 | 0,80 | 47,9
Este trabalho: CNN+LSTM | 5 (16) | 80,8 | 76,5 | 0,744 | 43,7
Este trabalho: RF + contexto ±2 | 5 (16) | 81,5 | 72,7 | 0,746 | 28,5

A CNN+LSTM deste trabalho ficou 1,2 ponto abaixo do DeepSleepNet em acurácia e 0,4 ponto abaixo em F1-macro, e de 3,5 a 4,8 pontos abaixo dos outros três trabalhos em acurácia (SleepEEGNet, TinySleepNet e AttnSleep). O F1 do N1 (43,7 %) ficou abaixo do de todos os quatro trabalhos publicados, de 46,6 % (DeepSleepNet) a 52,2 % (SleepEEGNet). O AttnSleep está na versão de 3 épocas de entrada, a que o próprio artigo compara com redes sequenciais; a de 1 época dá 84,4 % de acurácia e 42,6 % no N1, mas não usa épocas vizinhas. Três diferenças de protocolo pesam contra este trabalho: as redes tinham 16 sujeitos disponíveis por dobra (14 no ajuste dos pesos), contra 19 nos estudos com 20 dobras; não houve busca de hiperparâmetros; e o ponto de parada foi escolhido em dois sujeitos de validação, sem olhar o teste. Eldele et al. (2021) informam que escolheram os hiperparâmetros pelo desempenho nas próprias dobras de avaliação, o que tende a favorecer os números publicados. Com essas diferenças, a leitura honesta é que a CNN+LSTM ficou próxima do DeepSleepNet, que tem arquitetura parecida, e abaixo dos modelos mais recentes, sem que dê para separar quanto dessa distância vem do modelo e quanto do protocolo.

O Random Forest com contexto chegou a uma acurácia comparável à do DeepSleepNet com 95 características simples e sem GPU, mas com F1 do N1 bem menor. É o mesmo padrão da comparação interna: características de época mais contexto bastam para os estágios frequentes, e a rede sequencial ganha nas transições.

## 4.10 Validação na Sleep-EDF-78

Os testes pareados da seção 4.8 usaram 5 dobras. Com 5 pares, o menor valor-p bilateral que o teste de Wilcoxon consegue dar é 0,0625, mesmo quando um modelo vence em todas as dobras. Para saber se as conclusões dependiam do tamanho da amostra, o mesmo protocolo foi repetido com todos os 78 sujeitos do estudo Sleep Cassette da Sleep-EDF Expanded (KEMP et al., 2018), conjunto que a literatura chama de Sleep-EDF-78. Esta é uma avaliação ampliada na mesma coorte, e não uma validação independente. O experimento principal do trabalho continua sendo o da Sleep-EDF-20. A Sleep-EDF-78 contém as 39 noites dos 20 sujeitos da Sleep-EDF-20, e os hiperparâmetros foram os fixados no experimento com esses 20 sujeitos, sem busca sistemática e sem ajuste para a base maior. 20 dos 78 sujeitos já tinham aparecido no experimento principal, e o restante só amplia a amostra com pessoas do mesmo estudo.

A base tem 153 noites, porque os sujeitos 13, 36 e 52 têm uma noite só. O pré-processamento foi o mesmo da seção 3.2: canal Fpz-Cz, filtro de 0,3 a 35 Hz, corte da vigília a 30 min antes da primeira e depois da última época de sono, junção dos estágios 3 e 4 em N3 e descarte das épocas sem rótulo útil. Restaram 195.462 épocas: 65.935 de W, 21.521 de N1, 69.132 de N2, 13.039 de N3 e 25.835 de REM. Aqui, diferentemente da Sleep-EDF-20, a classe com menos épocas é o N3 (6,67 %), e não o N1 (11,01 %). Eldele et al. (2021) relatam 195.479 épocas para a mesma base, com as mesmas contagens em N2, N3 e REM. A diferença é de 16 épocas de W e 1 de N1, menos de 0,01 % do total, o que indica o mesmo critério de corte.

A validação cruzada passou a ter 10 dobras agrupadas por sujeito (GroupKFold sem embaralhamento, gravadas em folds78.json), com 7 ou 8 sujeitos de teste em cada dobra. A semente 42 vale para o treino dos modelos, não para a partição. Os modelos clássicos treinaram com 70 ou 71 sujeitos por dobra, e as redes com 68 ou 69, porque reservam os 2 sujeitos de maior identificador para a parada antecipada. Os hiperparâmetros foram os da seção 3.8, sem nenhum ajuste para a base nova. As redes foram treinadas no Kaggle, em GPU NVIDIA Tesla T4, com Python 3.13.16 e PyTorch 2.11.0, e a CNN+LSTM foi treinada três vezes, com as sementes 42, 43 e 44, para medir a variação entre treinos.

A Tabela 12 traz as métricas globais, calculadas sobre todas as previsões fora da dobra. A média e o desvio padrão nas 10 dobras dos três melhores modelos vêm logo abaixo da tabela.

[TAB] Tabela 12 – Resultados na Sleep-EDF-78 (195.462 épocas, 10 dobras agrupadas por sujeito) | Fonte: elaborado pelo autor (2026). As duas últimas linhas trazem a média e o desvio padrão da CNN+LSTM entre as 3 sementes. {larg=4.26;1.7;1.74;1.36;1.36;1.36;1.36;1.36;1.5}
Modelo | Acurácia | F1-macro | κ | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM
RF baseline | 0,7387 | 0,6497 | 0,6362 | 0,8511 | 0,2431 | 0,8109 | 0,7834 | 0,5599
RF + contexto ±2 | 0,7749 | 0,6903 | 0,6849 | 0,8765 | 0,3075 | 0,8285 | 0,7946 | 0,6443
SVM RBF baseline | 0,6950 | 0,6505 | 0,5984 | 0,8321 | 0,3574 | 0,7624 | 0,7323 | 0,5684
SVM RBF + contexto ±2 | 0,7499 | 0,7052 | 0,6679 | 0,8742 | 0,4270 | 0,7941 | 0,7556 | 0,6750
SVM linear baseline | 0,7045 | 0,6170 | 0,5939 | 0,8144 | 0,2306 | 0,7796 | 0,7277 | 0,5326
SVM linear + contexto ±2 | 0,7475 | 0,6714 | 0,6539 | 0,8530 | 0,3215 | 0,8096 | 0,7566 | 0,6163
CNN por época (semente 42) | 0,7072 | 0,6652 | 0,6187 | 0,8698 | 0,4163 | 0,7288 | 0,6497 | 0,6614
CNN+LSTM (semente 42) | 0,7945 | 0,7522 | 0,7258 | 0,9149 | 0,5162 | 0,7996 | 0,7077 | 0,8226
CNN+LSTM (3 sementes): média | 0,7965 | 0,7519 | 0,7278 | 0,9162 | 0,5146 | 0,8020 | 0,7047 | 0,8221
CNN+LSTM (3 sementes): desvio padrão | 0,0018 | 0,0004 | 0,0017 | 0,0012 | 0,0019 | 0,0034 | 0,0035 | 0,0048

Nas 10 dobras, a média e o desvio padrão de acurácia, F1-macro e κ foram de 0,7747 ± 0,0276, 0,6891 ± 0,0300 e 0,6839 ± 0,0384 no Random Forest com contexto; de 0,7500 ± 0,0379, 0,7047 ± 0,0313 e 0,6677 ± 0,0463 no SVM RBF com contexto; e de 0,7946 ± 0,0318, 0,7529 ± 0,0317 e 0,7258 ± 0,0393 na CNN+LSTM (semente 42). O SVM linear com contexto ±2 ficou abaixo do SVM RBF com contexto e do Random Forest com contexto em acurácia, F1-macro e κ. Como não foi o melhor modelo clássico em nenhuma métrica, não entrou nos testes pareados da Tabela 13.

Todos os modelos apresentaram menor acurácia que na Sleep-EDF-20. O Random Forest com contexto passou de 81,5 % para 77,5 %, e a CNN+LSTM, de 80,8 % para 79,4 %. O F1 do N1, porém, subiu nos três modelos principais: de 0,285 para 0,3075 no Random Forest com contexto, de 0,411 para 0,4270 no SVM RBF com contexto e de 0,437 para 0,5162 na CNN+LSTM. A queda da acurácia também aparece na literatura: o AttnSleep, na versão de 3 épocas, vai de 85,6 % na base de 20 sujeitos para 82,9 % na de 78 (ELDELE et al., 2021). A base maior inclui pessoas de 25 a 101 anos (PHAN et al., 2022) e tem mais N1, que passa de 6,6 % para 11,0 % das épocas, o que pode explicar parte da queda.

O contexto de ±2 épocas melhorou o Random Forest em 3,6 pontos de acurácia e o SVM em 5,5 pontos. Em acurácia, porém, a CNN+LSTM passou à frente do Random Forest com contexto (79,4 % contra 77,5 %), invertendo a ordem observada na Sleep-EDF-20. A CNN sozinha ficou abaixo dos dois modelos clássicos com contexto em acurácia e κ, e a LSTM sobre as sequências de 15 épocas elevou a acurácia da CNN de 70,7 % para 79,4 %. A CNN+LSTM teve a maior acurácia, o maior F1-macro e o maior κ entre todos os modelos da Tabela 12, e o F1 do N1 chegou a 0,516, com revocação de 0,631 (13.578 de 21.521 épocas de N1). O Random Forest com contexto continuou melhor no N2 (0,8285 contra 0,7996) e no N3 (0,7946 contra 0,7077). A Figura 17a mostra essa troca nas duas bases.

[FIG] /workspace/tcc-ufma/monografia/figuras_v3/f17_sleepedf78_classes_e_sujeitos.png | Figura 17 – (a) F1 por classe do Random Forest com contexto ±2 e da CNN+LSTM nas duas bases; (b) e (c) diferença CNN+LSTM − RF com contexto ±2 em cada um dos 78 sujeitos da Sleep-EDF-78, no F1-macro e no F1 do N1 (laranja: CNN+LSTM maior; azul: menor) | Fonte: elaborado pelo autor (2026).

As três sementes deram resultados muito próximos: a acurácia da CNN+LSTM variou de 0,7945 a 0,7980, e o F1-macro, de 0,7515 a 0,7522. A variação entre treinos, de no máximo 0,0035 na acurácia, é cerca de cinco vezes menor que a diferença para o Random Forest com contexto (0,0195). Isso indica estabilidade nas execuções observadas, com as mesmas partições e os mesmos sujeitos de validação, e não uma robustez geral à inicialização. Na média por sujeito, o F1-macro da CNN+LSTM foi 0,709 ± 0,092 (mediana 0,718), o do Random Forest com contexto, 0,630 ± 0,107, e o do SVM RBF com contexto, 0,661 ± 0,105. Esses valores são médias por sujeito, em que cada pessoa pesa igual, e ficam abaixo dos valores globais da Tabela 12, calculados com todas as épocas juntas (0,752, 0,690 e 0,705, na mesma ordem), em parte porque seis sujeitos não têm N3 e recebem F1 zero nessa classe.

A Tabela 13 compara a CNN+LSTM (semente 42) com os dois modelos clássicos com contexto, pelos mesmos procedimentos da seção 4.8: testes de Wilcoxon e t pareado nas 10 dobras e bootstrap por sujeito com 10.000 reamostragens dos 78 sujeitos. A última coluna conta em quantos sujeitos a rede teve a métrica maior, calculada com todas as noites de cada sujeito. Essa contagem tem teste próprio, o Wilcoxon sobre as 78 diferenças por sujeito, citado no texto abaixo, e não deve ser confundida com o Wilcoxon por dobra (n = 10) da quinta coluna.

[TAB] Tabela 13 – CNN+LSTM (semente 42) contra os modelos clássicos com contexto ±2 na Sleep-EDF-78: testes pareados por dobra (n = 10), bootstrap por sujeito (10.000 reamostragens) e contagem por sujeito | Fonte: elaborado pelo autor (2026), a partir de resultados/sleepedf78/estatistica_sleepedf78.json.
Comparação | Métrica | Diferença média nas dobras | Dobras com vitória da rede | Wilcoxon (p) | t pareado (p) | Diferença global e IC95% (bootstrap) | Sujeitos com vitória da rede
contra RF | Acurácia | +0,0199 | 8 de 10 | 0,0488 | 0,0411 | +0,0195 [0,0050; 0,0344] | 48 de 78
contra RF | F1-macro | +0,0638 | 10 de 10 | 0,0020 | 0,0001 | +0,0620 [0,0450; 0,0795] | 66 de 78
contra RF | κ | +0,0419 | 9 de 10 | 0,0098 | 0,0036 | +0,0409 [0,0220; 0,0607] | 55 de 78
contra RF | F1 N1 | +0,2103 | 10 de 10 | 0,0020 | < 0,0001 | +0,2087 [0,1795; 0,2387] | 75 de 78
contra SVM RBF | Acurácia | +0,0446 | 10 de 10 | 0,0020 | 0,0001 | +0,0446 [0,0316; 0,0581] | 63 de 78
contra SVM RBF | F1-macro | +0,0482 | 10 de 10 | 0,0020 | 0,0001 | +0,0470 [0,0332; 0,0612] | 63 de 78
contra SVM RBF | κ | +0,0581 | 10 de 10 | 0,0020 | < 0,0001 | +0,0579 [0,0417; 0,0747] | 63 de 78
contra SVM RBF | F1 N1 | +0,0879 | 10 de 10 | 0,0020 | < 0,0001 | +0,0892 [0,0671; 0,1107] | 70 de 78

Contra o SVM RBF com contexto, a CNN+LSTM venceu nas 10 dobras em todas as métricas. O Wilcoxon por dobra deu p = 0,0020, que é o menor valor possível com 10 pares, os quatro intervalos do bootstrap ficaram acima de zero, e a rede teve a métrica maior em 63 a 70 dos 78 sujeitos (Wilcoxon por sujeito, p < 10^{−8} nas quatro métricas). Com 5 dobras, na Sleep-EDF-20, essa diferença não tinha como ser confirmada (seção 4.8).

Contra o Random Forest com contexto, o resultado depende da métrica. No F1-macro e no N1, a rede venceu nas 10 dobras (Wilcoxon por dobra, p = 0,0020) e os intervalos do bootstrap ficaram longe de zero. A contagem por sujeito é outra análise, com teste próprio (Figura 17b e 17c): a rede teve F1-macro maior em 66 dos 78 sujeitos (Wilcoxon sobre as 78 diferenças, p = 9,4 × 10^{−12}) e F1 do N1 maior em 75 (p = 3,8 × 10^{−14}). No κ, a rede venceu em 9 dobras, com p = 0,0098 no Wilcoxon por dobra e 0,0036 no t pareado, e foi melhor em 55 dos 78 sujeitos (teste por sujeito, p = 3,7 × 10^{−5}). Na acurácia, a diferença foi de 2 pontos percentuais: o intervalo do bootstrap ficou acima de zero, mas perto dele (0,0050 a 0,0344), o p por dobra ficou perto de 0,05, a rede foi melhor em 48 dos 78 sujeitos (Wilcoxon por sujeito, p = 0,020) e o Random Forest acertou mais em 30. Como a Tabela 13 reúne 8 testes na mesma família (4 métricas e 2 comparações), os valores-p foram ajustados pelo procedimento de Holm (Tabela 14) e, para referência, pela correção de Bonferroni, que exigiria p < 0,00625. Com Bonferroni, a acurácia contra o Random Forest não passaria em nenhum dos dois testes por dobra, e o κ passaria só no t pareado (p = 0,0036), não no Wilcoxon (p = 0,0098). Com Holm, as oito hipóteses passam nos três procedimentos (Wilcoxon por dobra, t pareado e Wilcoxon por sujeito). O ajuste mais apertado na acurácia contra o Random Forest fica em 0,0488 (Wilcoxon por dobra), 0,0411 (t pareado) e 0,0204 (Wilcoxon por sujeito), todos abaixo de 0,05, mas no limiar. O κ contra o Random Forest, que no Wilcoxon por dobra tinha p = 0,0098, fica em 0,0195 após Holm e também passa.

[TAB] Tabela 14 – Valores-p originais e ajustados por Holm na Sleep-EDF-78 (família de 8 hipóteses: 4 métricas × 2 comparações, CNN+LSTM semente 42) | Fonte: elaborado pelo autor (2026), a partir de resultados/v35/holm.json, com os valores-p de resultados/sleepedf78/estatistica_sleepedf78.json e sujeitos_sleepedf78.json. {larg=2.3;1.8;1.8;1.6;2.0;1.6;2.3;1.7}
Comparação | Métrica | Wilcoxon (p) | Holm | t pareado (p) | Holm | Wilcoxon por sujeito (p) | Holm
contra RF | Acurácia | 0,0488 | 0,0488 | 0,0411 | 0,0411 | 0,0204 | 0,0204
contra RF | F1-macro | 0,0020 | 0,0156 | 0,0001 | 0,00035 | 9,4×10⁻¹² | 5,6×10⁻¹¹
contra RF | κ | 0,0098 | 0,0195 | 0,0036 | 0,0071 | 3,7×10⁻⁵ | 7,4×10⁻⁵
contra RF | F1 N1 | 0,0020 | 0,0156 | < 0,0001 | 7,8×10⁻⁶ | 3,8×10⁻¹⁴ | 3,0×10⁻¹³
contra SVM RBF | Acurácia | 0,0020 | 0,0156 | 0,0001 | 0,00035 | 5,2×10⁻⁹ | 1,6×10⁻⁸
contra SVM RBF | F1-macro | 0,0020 | 0,0156 | 0,0001 | 0,00035 | 6,1×10⁻¹⁰ | 3,0×10⁻⁹
contra SVM RBF | κ | 0,0020 | 0,0156 | < 0,0001 | 0,00027 | 6,5×10⁻¹⁰ | 3,0×10⁻⁹
contra SVM RBF | F1 N1 | 0,0020 | 0,0156 | < 0,0001 | 2,8×10⁻⁵ | 2,3×10⁻¹² | 1,6×10⁻¹¹

Os dados sustentam, portanto, uma conclusão em duas partes, restrita às configurações avaliadas e à análise exploratória da seção 3.9. A CNN+LSTM foi superior ao SVM com contexto ±2 em todas as métricas e superior ao Random Forest com contexto ±2 em F1-macro e N1, com o κ também favorável, mas com evidência um pouco menor. Na acurácia, a vantagem sobre o Random Forest é pequena e a conclusão depende do critério de correção: não passa em Bonferroni e passa em Holm, com margem estreita. Com as sementes 43 e 44, as comparações apontam na mesma direção, com valores-p da mesma ordem: na acurácia contra o Random Forest, o Wilcoxon deu p = 0,037 nas duas, e nas demais comparações, entre 0,0020 e 0,0059.

A Tabela 15 coloca o resultado ao lado de trabalhos avaliados na mesma base e no mesmo canal.

[TAB] Tabela 15 – Resultados deste trabalho e da literatura na Sleep-EDF-78 (canal Fpz-Cz) | Fonte: elaborado pelo autor (2026), com dados dos trabalhos citados. (a) Tabela do artigo divulgada no repositório oficial dos autores (SUPRATAK, 2020). (b) Versão final dos autores (arXiv 2105.11043v3, de 26/01/2022), com o aviso de publicação na IEEE Transactions on Biomedical Engineering. {larg=6.2;1.8;2.0;2.1;2.1;1.8}
Trabalho | Dobras | Acurácia (%) | F1-macro (%) | κ | F1 N1 (%)
DeepSleepNet (SUPRATAK et al., 2017), relatado por Eldele et al. (2021) | 20 | 77,8 | 71,8 | 0,70 | 45,0
AttnSleep, 3 épocas (ELDELE et al., 2021) | 20 | 82,9 | 78,1 | 0,77 | 47,4
SleepTransformer sem pré-treino (PHAN et al., 2022) | 10 | 81,4 (b) | 74,3 (b) | 0,743 (b) | 40,4 (b)
TinySleepNet (SUPRATAK; GUO, 2020) | 10 | 83,1 (a) | 78,1 (a) | 0,77 (a) | 51,0 (a)
Este trabalho: CNN+LSTM (semente 42) | 10 | 79,4 | 75,2 | 0,726 | 51,6

A CNN+LSTM ficou de 2,0 a 3,7 pontos abaixo dos modelos recentes em acurácia e de 0,017 a 0,044 abaixo em κ. O F1-macro (75,2 %) ficou 2,9 pontos abaixo do AttnSleep e do TinySleepNet (78,1 % nos dois) e 0,9 ponto acima do SleepTransformer treinado só na Sleep-EDF-78 (74,3 %). O F1 do N1 (51,6 %) foi o maior da Tabela 15, 4,2 pontos acima do AttnSleep (47,4 %) e 0,6 acima do TinySleepNet (51,0 %), diferenças que os protocolos distintos não permitem tratar como vitória. O TinySleepNet, que tem a maior acurácia da tabela (83,1 %) e empata com o AttnSleep em F1-macro e κ (78,1 % e 0,77), usou o mesmo número de dobras deste trabalho (arquivo config/sleepedfx.py do repositório oficial), mas treinou com aumento de dados no sinal e na sequência e com sequências de 20 épocas, e avaliou 199.352 épocas, cerca de 3.900 a mais que aqui, o que indica um critério de seleção de épocas um pouco diferente (SUPRATAK; GUO, 2020; SUPRATAK, 2020). As mesmas ressalvas da seção 4.9 valem aqui: não houve busca de hiperparâmetros, a parada antecipada usou dois sujeitos de validação sem olhar o teste e o AttnSleep usou 20 dobras, com mais sujeitos disponíveis por dobra, e a versão de 3 épocas usa as épocas vizinhas como entrada. A comparação serve para situar o resultado, e não para declarar um vencedor.

## 4.11 Sensibilidade ao tamanho do contexto

As comparações das seções 4.8 e 4.10 põem a CNN+LSTM, cuja sequência de entrada tem 15 épocas, contra modelos clássicos com contexto de ±2 épocas (janela de 5). Para saber quanto da vantagem da rede vem dessa diferença, o Random Forest e os dois SVMs foram treinados de novo com contexto de ±7 épocas, o que dá 15 épocas e 285 características (15 × 19). É uma análise de sensibilidade, e não uma nova comparação principal: as dobras, o pré-processamento e as regras de hiperparâmetros são os mesmos, e só o número de épocas vizinhas muda. Os valores efetivos de max_features e de γ acompanham a dimensão da entrada: com ±2 (d = 95) o Random Forest sorteia 9 características por nó e γ = 1/95, e com ±7 (d = 285) sorteia 16 e γ = 1/285. Ela também não iguala as condições por completo, porque a previsão da rede combina até 15 janelas e alcança 14 épocas de cada lado.

A Tabela 16 mostra o resultado na Sleep-EDF-20.

[TAB] Tabela 16 – Sensibilidade ao tamanho do contexto na Sleep-EDF-20 (5 dobras agrupadas por sujeito): modelos clássicos com ±2 e ±7 épocas e CNN+LSTM | Fonte: elaborado pelo autor (2026), a partir de resultados/sensibilidade_contexto/ e das tabelas da seção 4.7. {larg=5.2;2.6;2.0;2.0;2.0;2.0}
Modelo | Contexto | Acurácia | F1-macro | κ | F1 N1
Random Forest | ±2 | 0,8152 | 0,7274 | 0,7457 | 0,2847
Random Forest | ±7 | 0,8171 | 0,7229 | 0,7468 | 0,2519
SVM linear | ±2 | 0,7964 | 0,7293 | 0,7245 | 0,3819
SVM linear | ±7 | 0,8085 | 0,7486 | 0,7410 | 0,4309
SVM RBF | ±2 | 0,7904 | 0,7405 | 0,7210 | 0,4108
SVM RBF | ±7 | 0,7979 | 0,7475 | 0,7298 | 0,4287
CNN+LSTM | 15 épocas | 0,8084 | 0,7648 | 0,7440 | 0,4373

O Random Forest quase não mudou: a acurácia foi de 0,8152 para 0,8171, o F1-macro caiu de 0,7274 para 0,7229 e o F1 do N1 caiu de 0,2847 para 0,2519. Os SVMs melhoraram, o linear mais que o RBF (F1-macro de 0,7293 para 0,7486 e de 0,7405 para 0,7475; F1 do N1 de 0,3819 para 0,4309 e de 0,4108 para 0,4287). O bootstrap por sujeito (10.000 reamostragens dos 20 sujeitos, semente 42) da diferença CNN+LSTM menos o modelo com ±7 deu, contra o Random Forest, +0,042 no F1-macro (IC95% de 0,014 a 0,069) e +0,185 no N1 (0,113 a 0,263), com intervalos que incluem zero em acurácia e κ. Contra o SVM linear, a diferença foi de +0,016 no F1-macro (−0,008 a 0,042) e de +0,006 no N1 (−0,052 a 0,063), e contra o SVM RBF, de +0,017 (−0,003 a 0,037) e +0,009 (−0,026 a 0,048). Nas quatro métricas, os intervalos contra os dois SVMs incluem zero.

Na Sleep-EDF-20, portanto, a vantagem da CNN+LSTM sobre o Random Forest se mantém em F1-macro e N1 mesmo com a janela de 15 épocas, mas a vantagem sobre o SVM deixa de ser detectável quando ele recebe a mesma quantidade de contexto. Com 20 sujeitos, o intervalo é largo, e a ausência de diferença detectável não prova que os modelos sejam equivalentes. O SVM com ±7 usou o mesmo C e as mesmas regras de hiperparâmetros do ±2, sem ajuste; com γ = scale, o γ efetivo mudou de 1/95 para 1/285.

Na Sleep-EDF-78, só o Random Forest foi refeito com ±7 (10 dobras, 195.462 épocas). O SVM RBF não foi repetido, porque com ±2 o treino já levou 12.302 s em CPU, e o SVM linear foi interrompido depois da primeira dobra, que levou 624 s (cerca de 1,7 h projetadas para as 10 dobras). O Random Forest subiu de 0,7749 para 0,7797 de acurácia, de 0,6903 para 0,6966 de F1-macro, de 0,6849 para 0,6903 de κ e de 0,3075 para 0,3206 de F1 do N1. A diferença entre a CNN+LSTM (semente 42) e o Random Forest com ±7, pelo bootstrap por sujeito dos 78 sujeitos (10.000 reamostragens, semente 42), foi de +0,056 no F1-macro (IC95% de 0,038 a 0,074), +0,196 no N1 (0,164 a 0,228) e +0,036 no κ (0,016 a 0,056). Na acurácia, foi de +0,015, com o intervalo de −0,0001 a 0,030, que agora encosta em zero. Com a janela de 15 épocas, a vantagem da rede sobre o Random Forest diminuiu um pouco (+0,062 para +0,056 no F1-macro, e +0,209 para +0,196 no N1, em valores globais) e permaneceu clara em F1-macro, κ e N1.

Duas leituras seguem desses números. A primeira é que parte da distância entre a rede e os modelos clássicos pode vir da quantidade de contexto: na Sleep-EDF-20 isso aparece nos SVMs, e por isso as comparações com ±2 das seções 4.8 e 4.10 podem superestimar a vantagem da rede sobre eles. Na Sleep-EDF-78 não há essa medida para os SVMs. A segunda é que no Random Forest o contexto maior pouco ajudou nas duas bases, e a diferença em F1-macro e N1 se manteve, o que sugere que a modelagem da sequência pela LSTM, e não só a janela, contribui para o resultado. Essa segunda leitura é uma hipótese compatível com os números, não uma prova, porque a rede e o Random Forest diferem também no tipo de entrada (sinal bruto contra 19 características por época).

A agregação dos logits das janelas sobrepostas, descrita na seção 3.4, faz com que a previsão de uma época interior possa depender de até 14 épocas de cada lado, mesmo quando a sequência de entrada tem 15 épocas. Para aproximar o contexto efetivo ao dessa janela, a CNN+LSTM foi reavaliada na Sleep-EDF-20 com os mesmos pesos das 5 dobras e a mesma semente 42, usando só a saída da posição central (a 8ª) de cada janela. Nas 7 primeiras e nas 7 últimas épocas de cada trecho contínuo, usou-se a janela mais próxima do centro, na posição em que a época aparece. Nada foi retreinado.

A mudança foi pequena (Tabela 17). A acurácia caiu de 0,8084 para 0,8062, o F1-macro de 0,7648 para 0,7613, o κ de 0,7440 para 0,7409 e o F1 do N1 de 0,4373 para 0,4256. No bootstrap por sujeito (10.000 reamostragens, semente 42), a diferença do modo central menos o modo agregado foi de −0,0022 na acurácia (IC95% de −0,0034 a −0,0010), −0,0035 no F1-macro (−0,0055 a −0,0019), −0,0032 no κ (−0,0048 a −0,0016) e −0,0117 no N1 (−0,0191 a −0,0057). Os intervalos não incluem zero, mas as diferenças são de poucos milésimos, exceto no N1.

[TAB] Tabela 17 – CNN+LSTM na Sleep-EDF-20 avaliada de dois modos, com os mesmos pesos, dobras e semente 42, e modelos clássicos com contexto de ±7 épocas | Fonte: elaborado pelo autor (2026), a partir de resultados/v35/janela_central.json e de resultados/sensibilidade_contexto/. {larg=6.4;2.2;2.2;2.0;2.2}
Modelo | Acurácia | F1-macro | κ | F1 N1
CNN+LSTM agregada (forma das demais tabelas) | 0,8084 | 0,7648 | 0,7440 | 0,4373
CNN+LSTM só a previsão central | 0,8062 | 0,7613 | 0,7409 | 0,4256
Random Forest ±7 | 0,8171 | 0,7229 | 0,7468 | 0,2519
SVM linear ±7 | 0,8085 | 0,7486 | 0,7410 | 0,4309
SVM RBF ±7 | 0,7979 | 0,7475 | 0,7298 | 0,4287

Contra o Random Forest com ±2, a rede no modo central manteve a vantagem em F1-macro (+0,034; IC95% de 0,002 a 0,064) e no N1 (+0,141; 0,062 a 0,223), com intervalos que incluem zero em acurácia e κ. Contra o Random Forest com ±7, o quadro é o mesmo (+0,038 no F1-macro, IC95% de 0,010 a 0,065; +0,174 no N1, 0,101 a 0,250). Contra o SVM linear com ±7 e contra o SVM RBF com ±7, os quatro intervalos incluem zero, como já ocorriam com a agregação. Sem agregar logits sobrepostos, portanto, a vantagem sobre o Random Forest em F1-macro e N1 permanece, e a diferença para os SVMs com a janela de 15 épocas continua sem ser detectável nesta amostra. No modo central, o F1 do N1 da CNN+LSTM (0,4256) fica um pouco abaixo do SVM linear com ±7 (0,4309) e do SVM RBF com ±7 (0,4287). Os intervalos da diferença incluem zero, então isso não estabelece superioridade dos SVMs; mostra, porém, que não há sustentação suficiente para afirmar uma vantagem geral da BiLSTM quando a quantidade de contexto se aproxima.

## 4.12 Limitações

Este estudo tem limitações que precisam ser declaradas. O experimento principal usa só 20 sujeitos saudáveis, e a avaliação ampliada usa os 78 sujeitos do mesmo estudo, feito entre 1987 e 1991. Os resultados podem não valer para pacientes com distúrbios do sono ou para outros equipamentos. Os rótulos seguem Rechtschaffen e Kales, convertidos para as cinco classes da AASM, e não uma pontuação feita diretamente pelas regras atuais. Usou-se um único canal de EEG, sem EOG e EMG, o que limita a separação entre N1, REM e W.

Do lado do método, a comparação usou configurações fixas, sem busca sistemática de hiperparâmetros, e por isso não afirma o melhor desempenho possível de cada algoritmo. As redes treinam com 2 sujeitos a menos por dobra que os modelos clássicos, por causa da validação usada na parada antecipada, e a escolha do ponto de parada com dois sujeitos variou bastante entre dobras. Na Sleep-EDF-20, o teste estatístico tem só 5 dobras e 20 sujeitos, o que limita o tamanho da diferença que ele consegue detectar, e as redes foram treinadas uma única vez. Os testes t pareado e de Wilcoxon sobre as dobras ainda têm a ressalva de que os treinos se sobrepõem (seção 2.12), o que pode tornar os valores-p um pouco otimistas. A validação na Sleep-EDF-78, com 10 dobras, 78 sujeitos e três sementes da CNN+LSTM, reduziu essa limitação: a variação entre sementes foi de no máximo 0,0035 na acurácia, e as diferenças em F1-macro, κ e N1 foram claras. Na acurácia contra o Random Forest com contexto, porém, a vantagem continuou pequena (2 pontos) e a conclusão depende do critério de correção para comparações múltiplas: não passa em Bonferroni e passa em Holm, com margem estreita (seção 4.10). Os modelos clássicos foram treinados com uma única semente. As duas versões da base têm apenas pessoas saudáveis do mesmo estudo e do mesmo equipamento, então a validação na Sleep-EDF-78 não substitui um teste em outra coorte ou em pacientes com distúrbios do sono. Além disso, a Sleep-EDF-78 contém as 39 noites da Sleep-EDF-20, e os hiperparâmetros foram os fixados no experimento com esses 20 sujeitos, sem busca sistemática, de modo que a repetição nos 78 é uma avaliação ampliada na mesma coorte, e não uma validação independente.

O recorte da vigília, feito como em Supratak et al. (2017), usa a primeira e a última época de sono identificadas pelo especialista para delimitar o intervalo analisado. O protocolo é o da literatura e não invalida a comparação entre os modelos deste trabalho, mas limita o uso autônomo em registros completamente não anotados, nos quais essas âncoras não existiriam. A padronização de cada época isoladamente, aplicada só às redes, remove a amplitude absoluta do sinal, informação relevante para o N3. Os modelos clássicos, por outro lado, recebem o desvio padrão, a amplitude pico a pico e o logaritmo da potência total, calculados sobre o sinal em microvolts. A CNN e os classificadores clássicos, portanto, não recebem exatamente a mesma informação fisiológica, o que pode contribuir para o desempenho inferior da CNN isolada. Não foi testada uma normalização por registro nem o uso da amplitude como característica auxiliar da rede.

Há ainda limitações ligadas ao contexto temporal. A classificação é offline: o contexto dos modelos usa épocas posteriores à classificada, e os resultados não se aplicam a um sistema em tempo real, que só teria o passado. A janela é desigual nas comparações principais (±2 épocas para o Random Forest e o SVM, até ±14 para a rede no modo agregado). A análise da seção 4.11 indica que, na Sleep-EDF-20, parte da diferença para o SVM desaparece quando ele recebe 15 épocas, e que reavaliar a rede só com a previsão central de cada janela muda pouco as métricas globais, embora o F1 do N1 da rede deixe de ser o maior entre as configurações avaliadas. O Random Forest e os SVMs não foram retreinados com ±14 épocas, e a avaliação central da BiLSTM e o SVM com ±7 não foram repetidos na Sleep-EDF-78. O filtro FIR de fase zero, aplicado ao registro contínuo, dá a todos os modelos um contexto implícito de até 5,5 s de cada lado, cuja contribuição não foi medida (seção 3.2). O descarte de épocas de movimento e sem pontuação no meio da noite tornou vizinhas épocas não contíguas; a fração de épocas removidas é cerca de 0,15 %, o limite superior de previsões afetadas chega a 3,8 % na Sleep-EDF-20 e a 2,0 % na Sleep-EDF-78, e a contagem exata na Sleep-EDF-20 é de 1.514 épocas (3,58 %). Excluir essas previsões muda as métricas em no máximo 0,006 e não altera as conclusões da seção 4.8 (seção 3.2). Por fim, a comparação com a literatura usa, para o AttnSleep, a versão de 3 épocas de entrada, e os protocolos dos trabalhos publicados diferem do deste estudo.

# 5 CONCLUSÃO

Este trabalho classificou os cinco estágios do sono (W, N1, N2, N3 e REM) a partir do canal Fpz-Cz da Sleep-EDF Expanded, com 20 sujeitos, 39 noites e 42.307 épocas, sempre testando em pessoas fora do treino. Os objetivos do Plano foram cumpridos: os sinais foram pré-processados, foram extraídas 19 características espectrais e temporais por época, e Random Forest, SVM, uma CNN e uma CNN com LSTM bidirecional foram comparados nas mesmas 5 dobras agrupadas por sujeito. Como avaliação ampliada na mesma coorte, o protocolo foi repetido nos 78 sujeitos do Sleep Cassette, com 153 noites, 195.462 épocas e 10 dobras. A análise estatística é exploratória: a comparação principal foi escolhida depois de observadas as métricas de teste, e os intervalos bootstrap apresentados são marginais, sem ajuste de multiplicidade.

A resposta à pergunta da seção 1.2 depende da métrica. Em acurácia e κ, o Random Forest com contexto de ±2 épocas (81,5 % e 0,746) e a CNN+LSTM (80,8 % e 0,744) não tiveram diferença detectável: a diferença foi de −0,007 na acurácia, com IC95% de −0,030 a 0,015 no bootstrap por sujeito. Em F1-macro e no estágio N1, a CNN+LSTM foi melhor nas 5 dobras e com intervalo de confiança acima de zero: +0,037 no F1-macro (IC95% de 0,006 a 0,068) e +0,153 no F1 do N1 (IC95% de 0,073 a 0,234). Na Sleep-EDF-20, com 5 dobras, o Wilcoxon não passa de p = 0,0625, e a conclusão se apoiava principalmente no bootstrap com os 20 sujeitos. A avaliação ampliada nos 78 sujeitos da Sleep-EDF-78, com 10 dobras, apontou na mesma direção contra o Random Forest com contexto ±2: a CNN+LSTM venceu nas 10 dobras em F1-macro (+0,064; Wilcoxon por dobra, p = 0,0020) e no N1 (+0,210; p = 0,0020), foi melhor no N1 em 75 dos 78 sujeitos (teste por sujeito à parte) e superou o SVM com contexto ±2 em todas as métricas. Essa vantagem sobre o SVM fica restrita à configuração de ±2 épocas; o SVM com janela de 15 épocas não foi reavaliado na Sleep-EDF-78. Na acurácia, a vantagem sobre o Random Forest foi pequena (2 pontos, IC95% de 0,005 a 0,034), e o Random Forest continuou melhor no N2 e no N3. As três sementes variaram menos de 0,004 na acurácia, o que indica estabilidade nas execuções observadas na Sleep-EDF-78, e não independência geral da inicialização. Na Sleep-EDF-20 as redes foram treinadas uma única vez.

Três resultados respondem a decisões de projeto. A validação por sujeito mostrou desvio padrão de 4,7 a 6,4 pontos percentuais na acurácia entre dobras, da mesma ordem que as diferenças entre os melhores modelos, o que justifica a comparação pareada. O acréscimo de contexto de ±2 épocas melhorou os modelos nas comparações principais (acurácia, F1-macro e κ). Isso não vale para todas as métricas nem para todos os tamanhos de janela: no Random Forest, passar de ±2 para ±7 baixou o F1-macro e o F1 do N1 (seção 4.11). A análise de sensibilidade da seção 4.11 é compatível com a leitura de que parte desse ganho vem da janela, e não só da arquitetura: com a mesma janela de 15 épocas, a diferença para a rede deixa de ser detectável nos SVMs da Sleep-EDF-20, enquanto o Random Forest continua atrás em F1-macro e N1 nas duas bases. Essa leitura não isola a causa, porque os modelos também diferem no tipo de entrada e na capacidade paramétrica. Em números, o Random Forest ganhou 3,2 pontos de acurácia com as épocas vizinhas, e a CNN+LSTM ganhou 7,5 pontos sobre a CNN que a alimenta. E a CNN sozinha, com 14 sujeitos de treino, não superou as características definidas manualmente. O ganho das redes é compatível com o aproveitamento da sequência, mais do que com o aprendizado de características melhores para a época isolada; essa leitura é uma hipótese sustentada pela comparação com a CNN congelada, não uma demonstração definitiva, porque a BiLSTM também acrescenta capacidade paramétrica.

O N1 continua sendo o estágio mais difícil para todos os modelos deste trabalho, e é também um dos de maior dificuldade no estadiamento humano (ROSENBERG; VAN HOUT, 2013; LEE et al., 2022). O F1 do N1 da CNN+LSTM no modo agregado (0,437 na Sleep-EDF-20 e 0,516 na Sleep-EDF-78) foi o maior entre os modelos deste trabalho nas comparações principais, com contexto de ±2 para os clássicos. Na avaliação central da Sleep-EDF-20, porém, esse F1 caiu para 0,4256 e ficou um pouco abaixo dos SVMs com ±7 (0,4309 e 0,4287), com intervalos da diferença que incluem zero. Na Sleep-EDF-20 o modo agregado ficou abaixo dos quatro trabalhos publicados (0,466 a 0,522); na Sleep-EDF-78, ficou ao lado do TinySleepNet (0,510) e acima do AttnSleep (0,474) e do SleepTransformer (0,404), com protocolos diferentes. O erro restante se concentra na confusão entre N1, REM e W, que um único canal de EEG não separa bem.

Como perspectivas para trabalhos futuros, propõem-se a busca de hiperparâmetros com validação aninhada, o uso de 20 dobras para comparar diretamente com a literatura, a avaliação com contexto apenas passado e com filtragem causal ou de latência controlada, necessária para o uso em tempo real, já que o filtro FIR deste trabalho é de fase zero e usa até 5,5 s de cada lado, o uso dos canais de EOG e EMG para separar N1 e REM, a avaliação em pacientes com distúrbios do sono e em outras bases, e o teste de modelos com atenção, como o AttnSleep e o SleepTransformer, no mesmo protocolo.
