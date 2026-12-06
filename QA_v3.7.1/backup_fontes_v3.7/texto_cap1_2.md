# 1 INTRODUÇÃO

## 1.1 Contexto e motivação

Uma noite de sono não é um bloco homogêneo. Ao longo de cerca de oito horas, o cérebro alterna entre vigília, sono leve, sono profundo e sono REM em ciclos de aproximadamente 90 minutos, e cada um desses estados deixa uma marca própria na atividade elétrica registrada no couro cabeludo (FERNANDES, 2006). O sono participa da consolidação da memória (DIEKELMANN; BORN, 2010), e a sequência de estágios ao longo da noite, chamada hipnograma, é um dos dados de partida para o diagnóstico de distúrbios como insônia e narcolepsia. No caso da apneia, o diagnóstico depende também dos eventos respiratórios, que este trabalho não analisa.

O exame que produz o hipnograma é a polissonografia. Ela registra, durante a noite inteira, o eletroencefalograma (EEG), o eletro-oculograma (EOG), o eletromiograma (EMG) do queixo e outros sinais. Depois do exame, um técnico treinado divide o registro em épocas de 30 s e atribui a cada uma um estágio, seguindo as regras do manual da American Academy of Sleep Medicine, a AASM (AMERICAN ACADEMY OF SLEEP MEDICINE, 2023). Uma noite típica tem perto de mil épocas.

## 1.2 Problema

O estadiamento manual é lento e depende de quem o faz. No programa de confiabilidade da própria AASM, que reuniu mais de 2.500 avaliadores, a concordância média com a pontuação da maioria foi de 82,6 %, e caiu para 63,0 % no estágio N1 e 67,4 % no N3 (ROSENBERG; VAN HOUT, 2013). Num estudo com 56 polissonografias pontuadas por dois técnicos experientes, a concordância entre eles foi de 78,9 % (YOUNES; RANERI; HANLY, 2016). Mesmo entre especialistas, perto de uma em cada cinco épocas recebe nota diferente.

A classificação automática busca reproduzir essa decisão a partir do sinal. Em vez de regras escritas manualmente, um modelo de aprendizado de máquina aprende a relação entre o sinal de cada época e o rótulo dado pelo especialista. Revisões recentes registram muitos sistemas desse tipo, mas também que eles ainda são pouco adotados na clínica (FIORILLO et al., 2019; PHAN; MIKKELSEN, 2022). A pergunta deste trabalho é prática: com um único canal de EEG, numa base pública, e testando sempre em pessoas que o modelo não viu no treino, que desempenho alcançam métodos clássicos (Random Forest e máquina de vetores de suporte) e redes neurais (CNN e LSTM), e em quais estágios cada um erra?

## 1.3 Objetivos

### 1.3.1 Objetivo geral

Desenvolver e avaliar um sistema baseado em aprendizado de máquina para a classificação automática, offline, dos estados de sono (W, N1, N2, N3 e REM) a partir de um canal de EEG, em registros previamente delimitados.

### 1.3.2 Objetivos específicos

Os objetivos específicos, que seguem o Plano de Monografia aprovado, são:

- estudar os fundamentos do EEG e dos estágios do sono;
- pré-processar os sinais de EEG da base Sleep-EDF Expanded (filtragem, segmentação em épocas de 30 s e normalização);
- extrair características espectrais e temporais de cada época (densidade espectral de potência, potência por banda, razões entre bandas e parâmetros no tempo);
- implementar os modelos Random Forest, SVM, CNN e LSTM;
- avaliar o desempenho dos modelos com acurácia, F1-score por classe, F1-macro, kappa de Cohen e matriz de confusão;
- comparar as abordagens sob o mesmo protocolo de validação por sujeito, com teste estatístico das diferenças.

## 1.4 Justificativa

Um classificador automático reduz o tempo de análise de uma polissonografia e oferece uma segunda leitura, sempre igual para o mesmo sinal, que pode ser revisada pelo técnico. O uso de um único canal (Fpz-Cz) aproxima o estudo de equipamentos portáteis e vestíveis, que costumam ter poucos eletrodos. Esse canal está em todos os registros da base usada e foi proposto como alternativa às derivações centrais clássicas para o estadiamento automático (VAN SWEDEN et al., 1990).

A base Sleep-EDF Expanded é pública e foi usada por vários trabalhos de referência na área (TSINALIS; MATTHEWS; GUO, 2016; SUPRATAK et al., 2017; MOUSAVI; AFGHAH; ACHARYA, 2019; ELDELE et al., 2021). Isso permite que qualquer pessoa repita os experimentos e compare números com a literatura, desde que o protocolo de avaliação seja o mesmo. Do ponto de vista acadêmico, o tema une processamento de sinais e aprendizado de máquina, conteúdos do curso de Engenharia Elétrica, e corresponde à linha de pesquisa do orientador em processamento de sinais biomédicos.

## 1.5 Visão geral do método e organização do trabalho

A Figura 1 resume o caminho seguido. Do mesmo sinal saem duas representações: 19 características calculadas por época, que alimentam o Random Forest e os SVMs, e o sinal bruto normalizado, que alimenta a CNN e a CNN com LSTM. Todos os modelos passam pelas mesmas cinco dobras agrupadas por sujeito e pelas mesmas métricas.

O Capítulo 2 apresenta a fisiologia do sono, o EEG, as características extraídas, os modelos, as métricas, os testes estatísticos e os trabalhos relacionados. O Capítulo 3 descreve a base de dados, o pré-processamento, o protocolo de validação e a configuração de cada modelo. O Capítulo 4 traz os resultados, o teste estatístico, a discussão e uma avaliação ampliada, na mesma coorte, com os 78 sujeitos do Sleep Cassette e uma análise de sensibilidade ao tamanho do contexto, e o Capítulo 5, as conclusões e os trabalhos futuros.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f01_fluxograma.png | Figura 1 – Fluxo de trabalho do experimento principal, com os 20 sujeitos, 39 noites e 5 dobras. A avaliação ampliada nos 78 sujeitos da mesma coorte segue o mesmo caminho, com 10 dobras (seção 4.10) | Fonte: elaborado pelo autor (2026).

# 2 FUNDAMENTAÇÃO TEÓRICA

## 2.1 O sono e seus estágios

O sono é um estado fisiológico cíclico. No ser humano ele se divide em sono sem movimentos oculares rápidos (não REM) e sono REM (do inglês *rapid eye movement*), que se diferenciam pelo padrão do EEG, pela presença ou ausência de movimentos rápidos dos olhos e pelo tônus muscular (FERNANDES, 2006). À medida que o sono não REM se aprofunda, o EEG fica mais lento e de maior amplitude. No sono REM, a atividade volta a ser rápida e de baixa voltagem, parecida com a da vigília, enquanto o tônus do queixo cai.

O manual de Rechtschaffen e Kales (1968) dividia o sono não REM em quatro estágios (1, 2, 3 e 4). O manual atual da AASM (AMERICAN ACADEMY OF SLEEP MEDICINE, 2023) junta os estágios 3 e 4 num único estágio N3 e trabalha com cinco classes. O Quadro 1 resume o que o técnico procura em cada uma; é um resumo didático e não substitui as regras completas de continuidade e de transição do manual.

[TAB] Quadro 1 – Principais critérios de pontuação de cada estágio pela AASM | Fonte: elaborado pelo autor (2026), com base em American Academy of Sleep Medicine (2023) e Fernandes (2006).
Estágio | O que caracteriza a época | Sinais usados pelo técnico
W (vigília) | ritmo alfa (8 a 12 Hz) posterior em mais da metade da época, com olhos fechados; piscadas e movimentos oculares de leitura | EEG, EOG, EMG
N1 | alfa atenuado e substituído por atividade de baixa amplitude e frequência mista (4 a 7 Hz) em mais da metade da época; ondas agudas do vértex; movimentos oculares lentos | EEG, EOG
N2 | fusos do sono (trens de 11 a 16 Hz, com pelo menos 0,5 s) ou complexos K (onda negativa aguda seguida de componente positivo, com pelo menos 0,5 s) | EEG
N3 | ondas lentas de 0,5 a 2 Hz com amplitude pico a pico acima de 75 µV, medidas na região frontal, ocupando pelo menos 20 % da época | EEG
REM | EEG de baixa amplitude e frequência mista, movimentos oculares rápidos e tônus do queixo baixo; ondas em dente de serra | EEG, EOG, EMG

Duas observações do Quadro 1 importam para este trabalho. A primeira é que N1 e REM têm EEG parecido (baixa amplitude, frequência mista) e se separam principalmente pelo EOG e pelo EMG, que não são usados aqui. A segunda é que as ondas lentas do N3 e os complexos K são máximos na região frontal, o que favorece um canal que passa pela testa, como o Fpz-Cz. A Figura 2 mostra uma época de cada estágio tirada de um registro da base usada.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f03_exemplo_sinal_estagios.png | Figura 2 – Uma época de 30 s de cada estágio no canal Fpz-Cz (registro SC4001E, época do meio de cada estágio) | Fonte: elaborado pelo autor (2026), com dados de Kemp et al. (2018).

Um adulto saudável passa a maior parte da noite em N2. O N1 é curto e aparece nas transições. Na Sleep-EDF-20 é a classe com menos épocas (6,63 % do total); na Sleep-EDF-78 isso não vale, porque o N3 tem 6,67 % das épocas e o N1, 11,01 %. No programa da AASM, foi também o estágio de menor concordância entre avaliadores (63,0 %), perto do N3 (67,4 %), contra 82,6 % no conjunto (ROSENBERG; VAN HOUT, 2013). Uma metanálise posterior achou κ de 0,24 no N1, o menor entre os cinco estágios, contra 0,57 no N2 e no N3 (LEE et al., 2022). Entre os classificadores deste trabalho, o N1 foi o estágio de menor F1.

## 2.2 Eletroencefalografia e o sistema 10-20

O EEG mede, com eletrodos no couro cabeludo, a diferença de potencial produzida pela atividade sincronizada de grandes populações de neurônios do córtex. A amplitude típica fica na casa das dezenas de microvolts, de modo que o sinal precisa de amplificação alta e é sensível a interferências, como o movimento dos olhos, a atividade muscular e a rede elétrica.

A posição dos eletrodos segue o sistema internacional 10-20 (THE TEN..., 1961). O nome vem das distâncias: os eletrodos ficam a 10 % ou 20 % do comprimento de linhas de referência medidas em cada pessoa, a que vai do nasion (raiz do nariz) ao inion (saliência da nuca) e a que liga os dois pontos pré-auriculares. Como as distâncias são proporcionais, o mesmo nome indica a mesma região do córtex em cabeças de tamanhos diferentes. A letra indica a região (Fp, frontopolar; F, frontal; C, central; T, temporal; P, parietal; O, occipital). Números ímpares ficam à esquerda, pares à direita, e a letra z marca a linha média.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f02_sistema_10_20.png | Figura 3 – Vista superior esquemática do sistema 10-20, com os eletrodos Fpz e Cz da derivação usada | Fonte: elaborado pelo autor (2026), com base em The Ten... (1961).

Cada canal de EEG é a diferença entre dois eletrodos. O canal Fpz-Cz, usado neste trabalho, mede a diferença entre o eletrodo frontopolar da linha média (Fpz, na testa) e o central da linha média (Cz, no alto da cabeça), como mostra a Figura 3. É uma derivação bipolar, sem eletrodo de referência na orelha ou na mastoide.

## 2.3 Bandas de frequência e densidade espectral de potência

A análise do EEG do sono costuma ser feita por bandas de frequência. Neste trabalho foram usadas as faixas delta (0,5 a 4 Hz), teta (4 a 8 Hz), alfa (8 a 12 Hz), sigma (12 a 16 Hz) e beta (16 a 30 Hz). O Plano de Monografia previa as quatro bandas clássicas. A banda sigma foi acrescentada porque contém a frequência dos fusos do sono, a marca do estágio N2.

A potência em cada banda é estimada a partir da densidade espectral de potência (PSD). O método de Welch (1967) divide o sinal $x[n]$ em $K$ trechos de $L$ amostras, com sobreposição, multiplica cada trecho por uma janela $w[n]$, calcula o periodograma com a transformada rápida de Fourier (FFT) e tira a média dos periodogramas:

[EQ] P(f)=\frac{1}{K}\sum_{k=1}^{K}\frac{\left|\sum_{n=0}^{L-1}w[n]\,x_k[n]\,e^{-j2\pi f n/f_s}\right|^{2}}{f_s\sum_{n=0}^{L-1}{w[n]}^{2}}

em que $x_k[n]$ é o $k$-ésimo trecho do sinal, $w[n]$ é a janela, $L$ é o número de amostras de cada trecho, $K$ é o número de trechos, $f_s$ é a frequência de amostragem e $j$ é a unidade imaginária. A média de $K$ periodogramas reduz a variância da estimativa. O preço é a resolução: cada trecho tem $L$ amostras, então o espaçamento entre as frequências da FFT (os bins) é $f_s/L$. Com $f_s = 100$ Hz e trechos de 4 s ($L = 400$ amostras), esse espaçamento é de 0,25 Hz, o valor de $\Delta f$ usado nas equações da seção 2.5.1. A resolução espectral efetiva é um pouco mais larga que esse espaçamento, porque a janela de Hann, padrão da função welch do SciPy usada no código, alarga o lóbulo principal do periodograma. Numa época de 3.000 amostras, com sobreposição de 50 %, cabem $K = 14$ trechos.

A equação (1) é a forma bilateral da PSD, definida para frequências positivas e negativas. O código usa a função welch do SciPy, que, para sinais reais e na configuração padrão, devolve a PSD unilateral: nas frequências estritamente positivas o valor já vem multiplicado por 2, de modo que a integral de 0 Hz até a frequência de Nyquist recupera a potência total do sinal; em 0 Hz e na Nyquist o fator 2 não se aplica (VIRTANEN et al., 2020). As bandas usadas neste trabalho estão entre 0,5 e 30 Hz, portanto todas as frequências da soma já incluem esse fator.

[FIG] /workspace/tcc-ufma/monografia/figuras_v2/f04_espectro_medio_estagios.png | Figura 4 – PSD relativa média por estágio (1.000 épocas sorteadas de cada estágio, Welch com trechos de 4 s), com as cinco bandas sombreadas | Fonte: elaborado pelo autor (2026).

A Figura 4, calculada com os dados deste trabalho, mostra por que as bandas funcionam como características. O N3 concentra potência abaixo de 2 Hz e tem a menor potência relativa acima de 8 Hz. O N2 tem um pico próprio entre 12 e 15 Hz, que é a assinatura dos fusos. W, N1 e REM ficam próximos entre si em quase todo o espectro, o que antecipa a confusão entre eles que aparece nos resultados. O pico alfa da vigília, típico de eletrodos occipitais, é pouco visível no Fpz-Cz.

## 2.4 Polissonografia e estadiamento manual

Na polissonografia, o técnico lê o registro em telas de 30 s e decide o estágio de cada época pelas regras da AASM. A decisão usa o EEG, o EOG (para os movimentos oculares do REM) e o EMG (para o tônus muscular). O técnico também olha as épocas vizinhas: há regras de continuidade segundo as quais, por exemplo, uma época de baixa amplitude sem fusos nem complexos K que vem depois de épocas N2 continua a ser pontuada como N2 (AMERICAN ACADEMY OF SLEEP MEDICINE, 2023).

A pontuação humana não é um padrão-ouro perfeito. No estudo de Younes, Raneri e Hanly (2016), 28 % das épocas foram classificadas como equívocas, isto é, receberam notas inconsistentes do mesmo técnico e entre técnicos. Essa discordância é uma fonte de incerteza dos rótulos: o modelo aprende o padrão de um avaliador, e parte do erro observado pode ser desacordo entre pessoas, e não falha do algoritmo. Isso não impede, em princípio, que um modelo concorde com um avaliador específico acima da concordância típica entre dois avaliadores, se ele reproduzir o estilo daquele avaliador.

Dois pontos dessa prática orientam as escolhas deste trabalho. O primeiro é que a unidade de decisão é a época de 30 s, e o classificador automático deve trabalhar na mesma unidade. O segundo é que o contexto conta: a nota de uma época depende em parte das vizinhas, o que motiva tanto as características de contexto (seção 3.4) quanto o uso de uma rede recorrente (seção 3.7).

## 2.5 Características extraídas de cada época

Os modelos clássicos não recebem o sinal, e sim um vetor de características que descreve cada época. Foram usadas 19, todas calculadas sobre a época de 3.000 amostras já filtrada. Esta seção dá a fórmula e o significado de cada uma, porque é delas que o Random Forest e o SVM tiram toda a informação.

### 2.5.1 Características espectrais

A partir da PSD $P(f)$ da equação (1), a potência total é a integral da PSD entre 0,5 e 30 Hz, e a potência de uma banda $b$, entre $f_1$ e $f_2$, é a integral dentro da banda. Com a PSD discreta, isso corresponde à soma dos valores multiplicada pela resolução em frequência $\Delta f$:

[EQ] P_{\mathrm{tot}}=\sum_{0,5\,\le\,f\,\le\,30\ \mathrm{Hz}}P(f)\,\Delta f\qquad P_b=\sum_{f_1\,\le\,f<f_2}P(f)\,\Delta f

em que $f$ é a frequência em hertz, $f_1$ e $f_2$ são os limites inferior e superior da banda $b$, $\Delta f$ é o espaçamento entre as frequências da PSD (0,25 Hz neste trabalho) e as somas percorrem as frequências discretas da PSD.

A potência relativa da banda é a fração da potência total que ela contém:

[EQ] P_{\mathrm{rel},b}=\frac{P_b}{P_{\mathrm{tot}}}

em que $P_b$ e $P_{\mathrm{tot}}$ são as potências da banda e total, definidas na equação (2).

São cinco características, uma por banda (delta, teta, alfa, sigma e beta), e elas somam quase 1. A potência relativa foi preferida à absoluta porque a amplitude do EEG varia entre pessoas, entre noites e com a impedância dos eletrodos. A sexta característica guarda a informação de amplitude que a normalização tira: o logaritmo decimal da potência total, $\log_{10}(P_{\mathrm{tot}})$. O logaritmo comprime a escala, já que a potência do N3 pode ser dezenas de vezes maior que a da vigília.

No código (Apêndice A), a soma foi feita sem o fator $\Delta f$. Como a resolução é constante, as potências relativas, as razões entre bandas e as frequências $f_{50}$ e $f_{95}$ não mudam, porque o fator se cancela. O logaritmo calculado pelo código fica acima do logaritmo da potência física por uma constante: $\log_{10}(P_{\mathrm{código}})=\log_{10}(P_{\mathrm{tot}})-\log_{10}(\Delta f)$. Com $\Delta f = 0,25$ Hz, $\log_{10}(0,25)=-0,60206$, então o valor usado nos modelos é 0,60206 maior que $\log_{10}(P_{\mathrm{tot}})$. Essa constante é a mesma para todas as épocas e não altera as divisões do Random Forest, que só comparam valores de uma mesma característica, nem o SVM, que recebe as características já padronizadas em cada dobra (média zero e desvio unitário). A interpretação física da potência absoluta, porém, exige o $\Delta f$.

Três razões entre bandas medem a forma do espectro:

[EQ] R_{\theta/\delta}=\frac{P_\theta}{P_\delta}\qquad R_{\alpha/\theta}=\frac{P_\alpha}{P_\theta}\qquad R_{\beta/\delta}=\frac{P_\beta}{P_\delta}

em que $P_\delta$, $P_\theta$, $P_\alpha$ e $P_\beta$ são as potências nas bandas delta, teta, alfa e beta, obtidas como na equação (2), e $R$ indica cada razão entre duas bandas.

A razão teta/delta cresce do N3 para o N1 e o REM. A razão alfa/teta cai quando o alfa da vigília some no adormecer. A razão beta/delta é alta na vigília e muito baixa no N3, e por isso separa os extremos.

As duas últimas características espectrais são frequências de corte da potência acumulada. A frequência mediana $f_{50}$ e a frequência de borda de 95 % $f_{95}$ são as menores frequências em que a potência acumulada a partir de 0,5 Hz atinge 50 % e 95 % do total:

[EQ] f_q=\min\left\{f\,:\,\sum_{f'=0,5}^{f}P(f')\,\Delta f\ge q\,P_{\mathrm{tot}}\right\},\qquad q\in\{0,50;\ 0,95\}

em que $f$ e $f'$ são frequências da PSD, $q$ é a fração da potência total que se quer acumular, $P_{\mathrm{tot}}$ é a da equação (2) e $f_{50}$ e $f_{95}$ são os valores de $f_q$ para $q = 0,50$ e $q = 0,95$. Como $\Delta f$ é constante, a desigualdade é a mesma se a soma e o total forem calculados sem esse fator, que é o que o código faz (Apêndice A): a acumulada é normalizada pela soma dos valores da PSD.

Elas resumem o espectro num só número: quanto mais profundo o sono não REM, menores são $f_{50}$ e $f_{95}$. Com a resolução de 0,25 Hz, essas frequências variam em passos de 0,25 Hz.

### 2.5.2 Características no domínio do tempo

Sobre as amostras $x_1,\ldots,x_N$ da época ($N = 3.000$), foram calculadas a média $\mu$, o desvio padrão $\sigma$, a assimetria e a curtose:

[EQ] \mu=\frac{1}{N}\sum_{i=1}^{N}x_i\qquad \sigma=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(x_i-\mu\right)^{2}}

em que $x_i$ é a $i$-ésima amostra da época e $N$ é o número de amostras.

[EQ] \text{assimetria}=\frac{1}{N}\sum_{i=1}^{N}\frac{\left(x_i-\mu\right)^{3}}{\sigma^{3}} \\ \text{curtose}=\frac{1}{N}\sum_{i=1}^{N}\frac{\left(x_i-\mu\right)^{4}}{\sigma^{4}}-3

em que $\mu$ e $\sigma$ são a média e o desvio padrão da equação (6).

A média fica perto de zero depois do filtro passa-alta e serve principalmente para detectar desvios de linha de base. O desvio padrão mede a amplitude e cresce com as ondas lentas do N3. A assimetria indica se o sinal tem mais picos de um lado, como acontece com ondas lentas e complexos K. A curtose (na forma de excesso, que vale zero para uma distribuição normal) cresce quando a época tem eventos isolados de grande amplitude, como complexos K e artefatos de movimento. A amplitude pico a pico é $\max(x)-\min(x)$.

Os parâmetros de Hjorth (1970) descrevem o sinal pelas variâncias dele e de suas diferenças. Com $x'$ e $x''$ sendo a primeira e a segunda diferença discreta do sinal ($x'_i = x_{i+1} - x_i$), a mobilidade e a complexidade são:

[EQ] \text{mobilidade}=\sqrt{\frac{\mathrm{var}(x')}{\mathrm{var}(x)}} \\ \text{complexidade}=\frac{\text{mobilidade}(x')}{\text{mobilidade}(x)}

em que $\mathrm{var}(\cdot)$ é a variância das amostras e $x'$ é a primeira diferença do sinal. Na complexidade, a mobilidade é calculada sobre $x'$ no numerador e sobre $x$ no denominador.

No tempo contínuo, com a derivada no lugar da diferença, a mobilidade é proporcional à frequência quadrática média do sinal. Com a diferença discreta usada aqui, a relação é aproximada: para uma senoide de frequência $f$ amostrada a $f_s$, a mobilidade vale aproximadamente $2\pi f/f_s$. A complexidade mede o quanto o sinal se afasta de uma senoide pura e vale 1 para uma senoide. O terceiro parâmetro de Hjorth, a atividade, é a variância, e não foi incluído porque é o quadrado do desvio padrão, já presente.

A última característica é a taxa de cruzamentos por zero: o número de trocas de sinal de $x - \mu$ dividido por $N$. Ela é outra medida simples de frequência dominante. Um sinal rápido cruza a média muitas vezes; uma onda lenta de 1 Hz cruza poucas.

## 2.6 Aprendizado supervisionado e validação por sujeito

No aprendizado supervisionado, o modelo recebe exemplos já rotulados (aqui, épocas com o estágio dado pelo especialista) e ajusta seus parâmetros para acertar o rótulo de exemplos novos. O que interessa é o desempenho em dados que o modelo não viu no treino. Por isso a forma de separar treino e teste é tão importante quanto o modelo escolhido.

Há duas famílias de abordagem. Na primeira, o engenheiro define as características que descrevem cada época, como as da seção 2.5, e um classificador clássico aprende a separar as classes nesse espaço. Na segunda, uma rede neural profunda recebe o sinal bruto e aprende as próprias características (LECUN; BENGIO; HINTON, 2015; GOODFELLOW; BENGIO; COURVILLE, 2016). Este trabalho compara as duas.

Na validação cruzada em $k$ dobras, os dados são divididos em $k$ partes; cada parte é usada uma vez como teste, com o modelo treinado nas outras $k-1$. No sono, as épocas de uma mesma pessoa não são independentes. Épocas vizinhas são muito parecidas, e a mesma pessoa tem um padrão de amplitude e de espectro próprio. Se as épocas forem sorteadas entre treino e teste, o modelo pode acertar por reconhecer a pessoa, e o resultado fica otimista para um paciente novo. Esse é um caso de vazamento de dados (KAUFMAN et al., 2012), um problema que Kapoor e Narayanan (2023) encontraram em 294 artigos de 17 áreas que usam aprendizado de máquina.

A solução é a validação agrupada por sujeito: todas as épocas de uma pessoa ficam no mesmo lado da divisão. O custo é que as estimativas variam mais, porque cada dobra testa poucas pessoas. Varoquaux (2018) mostra que, com amostras pequenas, as barras de erro da validação cruzada são largas e que o erro padrão calculado entre dobras as subestima. Essa é a razão do teste estatístico por sujeito da seção 2.12.

## 2.7 Random Forest

O Random Forest é um conjunto de árvores de decisão (BREIMAN, 2001). Uma árvore de classificação divide o espaço das características com perguntas do tipo "a característica $j$ é maior que o limiar $t$?". Em cada nó, a pergunta escolhida é a que mais reduz a impureza dos dois grupos resultantes. A medida de impureza usada é o índice de Gini:

[EQ] G=1-\sum_{k=1}^{5}p_k^{2}

em que $p_k$ é a fração de exemplos da classe $k$ no nó e a soma percorre as cinco classes. $G$ vale zero quando todas as épocas do nó são do mesmo estágio. A divisão escolhida maximiza a redução ponderada $\Delta G = G_{\mathrm{pai}} - \frac{n_{\mathrm{esq}}}{n}\,G_{\mathrm{esq}} - \frac{n_{\mathrm{dir}}}{n}\,G_{\mathrm{dir}}$, em que $n$ é o número de exemplos do nó e $n_{\mathrm{esq}}$ e $n_{\mathrm{dir}}$ são os números de exemplos enviados a cada filho.

Uma árvore sozinha superajusta com facilidade. O Random Forest treina muitas árvores, cada uma com uma amostra sorteada com reposição dos dados de treino (bootstrap) e, em cada nó, só com um subconjunto sorteado de características. No scikit-learn, o padrão para classificação é sortear $\sqrt{d}$ características por nó, o que dá 4 das 19 ou 9 das 95 (PEDREGOSA et al., 2011). A previsão final combina as árvores pela média das probabilidades. O sorteio torna as árvores pouco correlacionadas entre si, e a média de muitas árvores pouco correlacionadas tem variância menor que a de uma árvore.

Duas propriedades pesaram na escolha do Random Forest como modelo de referência. Ele não depende da escala das características, porque cada divisão só compara valores de uma mesma característica. E ele fornece uma medida de importância de cada característica, a redução média da impureza de Gini somada sobre os nós em que ela é usada, que ajuda a interpretar o modelo.

## 2.8 Máquina de vetores de suporte (SVM)

A máquina de vetores de suporte (SVM) procura a fronteira que separa duas classes com a maior margem possível (CORTES; VAPNIK, 1995). Para exemplos $x_i$ com rótulos $y_i \in \{-1, +1\}$, a versão com margem flexível resolve

[EQ] \min_{w,b,\xi}\ \frac{1}{2}\left\lVert w\right\rVert^{2}+C\sum_{i=1}^{n}\xi_i \\ \text{sujeito a}\quad y_i\left(w^{\top}\varphi(x_i)+b\right)\ge 1-\xi_i,\quad \xi_i\ge 0

em que $w$ é o vetor de pesos do hiperplano, $b$ é o termo de viés, $n$ é o número de exemplos, $\varphi$ leva os exemplos a um espaço de características, as folgas $\xi_i$ medem quanto cada exemplo viola a margem e $C$ regula a tolerância a erros no treino. $C$ grande tenta acertar quase todos os exemplos e pode superajustar; $C$ pequeno aceita mais erros em troca de uma margem mais larga.

A solução do problema dual escreve a decisão só em termos de produtos internos, que são trocados por um kernel $K$:

[EQ] f(x)=\mathrm{sinal}\left(\sum_{i=1}^{n}\alpha_i\,y_i\,K(x_i,x)+b\right)

em que $\alpha_i$ são os multiplicadores de Lagrange do problema dual (um por exemplo de treino), $K$ é o kernel, $b$ é o viés e sinal é a função que devolve +1 ou −1. Os exemplos com $\alpha_i > 0$ são os vetores de suporte. O kernel RBF (função de base radial) é

[EQ] K(x,x')=\exp\left(-\gamma\left\lVert x-x'\right\rVert^{2}\right)

em que $x$ e $x'$ são dois exemplos, $\left\lVert\cdot\right\rVert$ é a norma euclidiana e $\gamma$ controla o alcance da influência de cada vetor de suporte. No scikit-learn, a opção $\gamma$ = "scale" usa $\gamma = 1/(d \cdot \mathrm{var}(X))$, em que $d$ é o número de características. Com os dados padronizados (variância 1), isso dá $\gamma \approx 1/19$ sem contexto e 1/95 com contexto. Como o SVM trabalha com distâncias, as características precisam estar na mesma escala, o que exige padronização: z = (x − média do treino)/(desvio do treino).

Para mais de duas classes, a implementação SVC do scikit-learn treina um classificador para cada par de classes (um contra um), o que dá 5 · 4/2 = 10 classificadores, e combina os votos (PEDREGOSA et al., 2011). Os pesos de classe balanceados multiplicam $C$, para a classe $k$, por $n/(5\,n_k)$, de modo que errar uma época de N1 custa mais que errar uma de N2.

## 2.9 Redes neurais convolucionais (CNN)

Uma rede neural convolucional (CNN) aplica ao sinal filtros curtos, cujos coeficientes são aprendidos no treino. Em uma dimensão, a saída do filtro $c$ na posição $t$ de uma camada com passo $s$ e núcleo de comprimento $L$ é

[EQ] y[c,t]=b_c+\sum_{c'}\sum_{k=0}^{L-1}w[c,c',k]\,x[c',\,s\,t+k]

em que $c$ indexa os filtros de saída, $c'$ os canais de entrada, $b_c$ é o viés do filtro $c$, $w[c,c',k]$ são os coeficientes do filtro, $x$ é a entrada, $t$ é a posição de saída, $s$ é o passo, $L$ é o comprimento do núcleo e $k$ vai de 0 a $L-1$. É uma correlação cruzada discreta, o mesmo cálculo de um filtro FIR, com coeficientes aprendidos. Sem preenchimento nas bordas, a saída tem $\mathrm{int}\left(\frac{N-L}{s}\right)+1$ posições, em que $\mathrm{int}$ é a parte inteira da divisão (arredondamento para baixo); com $N = 3.000$, $L = 50$ e $s = 6$, são 492. Cada filtro responde forte onde encontra a forma que aprendeu, como um fuso ou uma onda lenta.

Depois da convolução vêm uma não linearidade, a ReLU, dada por $\max(0, z)$, e uma camada de agrupamento máximo (max pooling), que guarda o maior valor de cada bloco de posições. O agrupamento reduz o comprimento da saída e torna a resposta menos sensível à posição exata do padrão na época. Empilhando várias camadas, a rede combina padrões simples em padrões mais complexos (LECUN; BENGIO; HINTON, 2015).

Três recursos ajudam o treino. A normalização em lote (batch normalization) padroniza a saída de cada filtro com a média e a variância do lote e aplica uma escala e um deslocamento aprendidos, o que estabiliza o treino (GOODFELLOW; BENGIO; COURVILLE, 2016). O dropout desliga neurônios ao acaso durante o treino, com probabilidade $p$, e reduz o superajuste (SRIVASTAVA et al., 2014). A camada final da rede devolve cinco valores, os logits $z_k$, um por classe, sem normalização. A função softmax transforma esses logits em probabilidades:

[EQ] p_k=\frac{\exp(z_k)}{\sum_{j=1}^{5}\exp(z_j)}

em que $z_k$ é o logit da classe $k$ e $p_k$ é a probabilidade atribuída a ela. As cinco probabilidades somam 1. No código, a softmax não é uma camada à parte: a função de perda (entropia cruzada do PyTorch, CrossEntropyLoss) aplica a log-softmax internamente aos logits. Na inferência, a classe prevista é a de maior logit, o que equivale à de maior probabilidade.

A rede é treinada minimizando a entropia cruzada. Na versão ponderada, cada exemplo $i$, de classe $y_i$, tem peso $w(y_i)$:

[EQ] \mathcal{L}=-\frac{\sum_{i=1}^{n}w(y_i)\,\log p_{y_i}(x_i)}{\sum_{i=1}^{n}w(y_i)}

em que $n$ é o número de exemplos do lote, $y_i$ é a classe real do exemplo $i$, $w(y_i)$ é o peso dessa classe e $p_{y_i}(x_i)$ é a probabilidade que a rede atribui à classe correta.

Os pesos maiores nas classes com menos épocas fazem o erro nelas pesar mais; na Sleep-EDF-20, isso vale sobretudo para o N1. O gradiente da perda em relação a cada parâmetro da rede é calculado por retropropagação e usado pelo otimizador Adam (KINGMA; BA, 2014), que mantém médias móveis do gradiente $g_t$ e do seu quadrado:

[EQ] m_t=\beta_1 m_{t-1}+(1-\beta_1)\,g_t \\ v_t=\beta_2 v_{t-1}+(1-\beta_2)\,g_t^{2} \\ \theta_t=\theta_{t-1}-\eta\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}

em que $m_t$ e $v_t$ são as médias móveis do gradiente e do seu quadrado, $\beta_1$ e $\beta_2$ são as taxas de decaimento dessas médias, $\hat{m}_t$ e $\hat{v}_t$ são as mesmas médias corrigidas pelo viés inicial, $\theta_t$ são os parâmetros da rede no passo $t$, $\eta$ é a taxa de aprendizado e $\epsilon$ é uma constante pequena que evita divisão por zero. A divisão por $\sqrt{\hat{v}_t}$ dá a cada parâmetro um passo próprio, o que torna o otimizador Adam menos sensível à escolha de $\eta$.

A vantagem da CNN em relação às características definidas manualmente é que a rede pode descobrir padrões que o engenheiro não previu. O custo é a necessidade de mais dados, de GPU para treinar em tempo razoável e de cuidados contra o superajuste.

## 2.10 Redes LSTM e LSTM bidirecional

Redes recorrentes processam sequências mantendo um estado interno que resume o que já foi visto. Numa rede recorrente simples, o gradiente que volta pelo tempo é multiplicado várias vezes pela mesma matriz e tende a desaparecer ou a explodir, o que dificulta aprender dependências longas. A LSTM (*long short-term memory*) resolve isso com uma célula de memória $c_t$ controlada por portas (HOCHREITER; SCHMIDHUBER, 1997). Para a entrada $x_t$ e a saída anterior $h_{t-1}$:

[EQ] f_t=\sigma\left(W_f\left[h_{t-1},x_t\right]+b_f\right) \\ i_t=\sigma\left(W_i\left[h_{t-1},x_t\right]+b_i\right) \\ o_t=\sigma\left(W_o\left[h_{t-1},x_t\right]+b_o\right)

[EQ] \tilde{c}_t=\tanh\left(W_c\left[h_{t-1},x_t\right]+b_c\right) \\ c_t=f_t\odot c_{t-1}+i_t\odot\tilde{c}_t \\ h_t=o_t\odot\tanh(c_t)

em que $\sigma$ é a função logística, $\odot$ é o produto elemento a elemento, $W_f$, $W_i$, $W_o$ e $W_c$ são matrizes de pesos, $b_f$, $b_i$, $b_o$ e $b_c$ são vieses, $[h_{t-1}, x_t]$ é a concatenação da saída anterior com a entrada atual e $\tilde{c}_t$ é o candidato a novo conteúdo da célula. A porta de esquecimento $f_t$ decide quanto da memória antiga fica, a porta de entrada $i_t$ decide quanto do candidato $\tilde{c}_t$ entra, e a porta de saída $o_t$ decide quanto da memória aparece em $h_t$. Como $c_t$ é atualizada por soma, e não só por multiplicação repetida, a LSTM mitiga o desaparecimento do gradiente ao longo de muitos passos. A mitigação não é garantia: a magnitude do gradiente que ainda atravessa a célula depende dos valores da porta de esquecimento $f_t$.

Na versão bidirecional (BiLSTM), uma LSTM lê a sequência do início para o fim e outra do fim para o início, e a saída em cada posição é a concatenação das duas, $[h_t^{\mathrm{fw}}, h_t^{\mathrm{bw}}]$, em que $h_t^{\mathrm{fw}}$ é a saída da leitura para a frente e $h_t^{\mathrm{bw}}$, a da leitura para trás (SCHUSTER; PALIWAL, 1997). No sono isso faz sentido porque o técnico olha tanto as épocas anteriores quanto as seguintes. Uma BiLSTM que recebe uma representação de cada época consegue aprender regras de transição, como a de que N3 costuma vir depois de N2 e de que o REM tende a durar vários minutos seguidos, de modo parecido com o técnico (SUPRATAK et al., 2017).

## 2.11 Métricas de avaliação

As métricas partem da matriz de confusão $C$, em que $C_{kj}$ é o número de épocas da classe real $k$ previstas como $j$. A acurácia é a fração de acertos:

[EQ] \text{acurácia}=\frac{\sum_{k=1}^{5}C_{kk}}{N}

em que $C_{kk}$ é o número de acertos da classe $k$ (a diagonal da matriz) e $N$ é o número total de épocas.

A acurácia pode ser pouco representativa em bases desbalanceadas: um modelo que errasse todo o N1, cerca de 7 % das épocas na Sleep-EDF-20, ainda poderia ter acurácia alta. Por isso usam-se também métricas por classe (SOKOLOVA; LAPALME, 2009). Para cada classe $k$, a precisão é a fração das previsões $k$ que estavam corretas, e a revocação é a fração das épocas $k$ que o modelo encontrou:

[EQ] P_k=\frac{C_{kk}}{\sum_{i=1}^{5}C_{ik}}\qquad R_k=\frac{C_{kk}}{\sum_{j=1}^{5}C_{kj}}

em que o denominador de $P_k$ é o total de épocas previstas como $k$ e o de $R_k$ é o total de épocas cuja classe real é $k$.

O F1 é a média harmônica das duas, e o F1-macro é a média simples dos F1 das cinco classes:

[EQ] \mathrm{F1}_k=\frac{2\,P_k R_k}{P_k+R_k}\qquad \text{F1-macro}=\frac{1}{5}\sum_{k=1}^{5}\mathrm{F1}_k

em que $P_k$ e $R_k$ são a precisão e a revocação da equação (20).

No F1-macro cada classe pesa igual, e um N1 ruim aparece no número final. A média harmônica pune o desequilíbrio: um modelo que prevê N1 em excesso tem revocação alta e precisão baixa, e o F1 fica perto da menor das duas.

O kappa de Cohen mede a concordância entre o modelo e o especialista descontando a concordância esperada por acaso (COHEN, 1960):

[EQ] \kappa=\frac{p_o-p_e}{1-p_e} \\ p_e=\frac{1}{N^{2}}\sum_{k=1}^{5}\left(\sum_{j=1}^{5}C_{kj}\right)\left(\sum_{i=1}^{5}C_{ik}\right)

em que $p_o$ é a concordância observada (a acurácia), $p_e$ é a concordância esperada se as previsões fossem sorteadas com as mesmas proporções de cada classe, e $N$ e $C_{kj}$ são os da matriz de confusão. Pela escala de Landis e Koch (1977), valores de 0,61 a 0,80 indicam concordância substancial. O κ, como a acurácia, pesa mais as classes frequentes, mas também depende das proporções de cada classe tanto na referência quanto nas previsões: duas matrizes com a mesma acurácia podem ter κ diferentes se as marginais forem outras. Por isso acurácia e κ costumam andar juntos, sem serem a mesma coisa.

## 2.12 Comparação estatística entre modelos

Dois modelos avaliados nas mesmas dobras geram pares de resultados, e a pergunta é se a diferença entre eles é maior que a variação esperada entre grupos de pessoas. Foram usados três procedimentos.

O primeiro é o teste $t$ pareado sobre as diferenças $d_i$ entre os modelos em cada uma das $n$ dobras:

[EQ] t=\frac{\bar{d}}{s_d/\sqrt{n}}

em que $\bar{d}$ e $s_d$ são a média e o desvio padrão das diferenças $d_i$, $n$ é o número de dobras e o teste usa $n-1$ graus de liberdade. Ele supõe que as diferenças têm distribuição aproximadamente normal, o que não dá para verificar com cinco valores.

O segundo é o teste de postos sinalizados de Wilcoxon (WILCOXON, 1945), que não supõe normalidade, mas supõe que, sob a hipótese nula, as diferenças $d_i$ sejam simétricas em torno de zero. Essa simetria também não dá para verificar com cinco valores. Ele ordena os $\left|d_i\right|$, soma os postos das diferenças positivas e compara com a distribuição dessa soma quando os sinais são aleatórios. Com $n = 5$ há só $2^5$ = 32 combinações de sinais igualmente prováveis, e o menor p bilateral possível é 2/32 = 0,0625. Com cinco dobras, esse teste não atinge p < 0,05, mesmo que um modelo vença em todas.

O terceiro é o bootstrap por sujeito (EFRON, 1979). As previsões fora da dobra de cada sujeito ficam fixas; sorteiam-se 20 sujeitos com reposição, recalcula-se a métrica dos dois modelos sobre as épocas sorteadas e guarda-se a diferença. Repetindo B vezes, os percentis 2,5 % e 97,5 % das diferenças formam um intervalo de confiança de 95 % (IC95%). A unidade sorteada é o sujeito, e não a época, pelo mesmo motivo da validação por sujeito: as épocas de uma pessoa não são independentes. Esse intervalo mede a incerteza devida a quais pessoas foram testadas. Ele não inclui a variação que viria de treinar as redes de novo com outra semente.

Os testes $t$ pareado e de Wilcoxon aplicados às dobras pressupõem que as diferenças $d_i$ sejam independentes. Na validação cruzada isso não se cumpre por completo: os conjuntos de teste não se sobrepõem, mas os de treino compartilham a maior parte dos sujeitos (BENGIO; GRANDVALET, 2004). Isso pode tornar os valores-p por dobra um pouco otimistas. O bootstrap por sujeito preserva a dependência entre épocas de um mesmo indivíduo e estima a variabilidade das métricas condicionada às previsões fora da dobra. Ele não incorpora por completo a dependência que vem da sobreposição dos conjuntos de treinamento, nem a variabilidade que viria de treinar os modelos de novo.

Quando várias métricas e várias comparações são testadas na mesma família de hipóteses, os valores-p também foram ajustados pelo procedimento de Holm (HOLM, 1979), que controla a taxa de erro familiar e é um pouco menos conservador que a correção de Bonferroni. A seção 3.9 define as famílias usadas, e as seções 4.8 e 4.10 trazem os valores ajustados.

## 2.13 Trabalhos relacionados

Os trabalhos sobre estadiamento automático com um canal de EEG se dividem nas duas famílias da seção 2.6. Do lado das características definidas manualmente, Hassan e Bhuiyan (2016) combinaram decomposição empírica de modos com bagging de árvores, e Tsinalis, Matthews e Guo (2016) extraíram características tempo-frequência guiadas pelo manual da AASM e classificaram com autoencoders esparsos empilhados, chegando a 78 % de acurácia em 20 adultos jovens saudáveis da Sleep-EDF.

Do lado das redes, o DeepSleepNet (SUPRATAK et al., 2017) recebe o EEG bruto de um canal. Uma CNN extrai características de cada época, e uma LSTM bidirecional aprende as transições entre épocas. Na Sleep-EDF, com o canal Fpz-Cz, os autores relatam acurácia de 82,0 % e F1-macro de 76,9 %. O protocolo de recorte da vigília adotado aqui (30 min antes e depois do período de sono) segue esse estudo. Sors et al. (2018) usaram uma CNN sobre o EEG bruto de um canal, e Chambon et al. (2018) uma rede que aprende filtros espaciais sobre vários canais de EEG, EOG e EMG. O SleepEEGNet (MOUSAVI; AFGHAH; ACHARYA, 2019) combina CNN com um modelo sequência a sequência e relata acurácia de 84,26 %, F1-macro de 79,66 % e κ = 0,79. O SeqSleepNet (PHAN et al., 2019) trata o problema como classificação de sequência para sequência, com uma rede recorrente hierárquica, e relata 87,1 % de acurácia numa base de 200 sujeitos que não é a Sleep-EDF.

Os trabalhos mais recentes reduziram o tamanho das redes ou trocaram a recorrência por atenção. O TinySleepNet (SUPRATAK; GUO, 2020) é uma versão menor do DeepSleepNet. O IITNet (SEO et al., 2020) usa características de trechos menores que a época. O AttnSleep (ELDELE et al., 2021) combina uma CNN de várias resoluções com atenção de várias cabeças, e o SleepTransformer (PHAN et al., 2022) usa o Transformer (VASWANI et al., 2017) tanto dentro da época quanto entre épocas. O U-Sleep (PERSLEV et al., 2021) foi treinado com mais de 15 mil participantes de 16 estudos clínicos. Revisões recentes reúnem esses métodos (FAUST et al., 2019; FIORILLO et al., 2019; LOH et al., 2020; PHAN; MIKKELSEN, 2022). Phan e Mikkelsen (2022) observam que os sistemas automáticos já se aproximam do desempenho de especialistas em sujeitos saudáveis, mas ainda não foram adotados de forma ampla na clínica.

Depois de 2022, a literatura passou a explorar redes com atenção mais leves, convoluções temporais dilatadas e modelos de fundação pré-treinados em grandes volumes de polissonografia. O SleepMFormer (LI et al., 2026) combina um encoder de atenção com aprendizado contrastivo supervisionado para um canal de EEG. O ADG-SleepNet (SUN; ZHAO, 2025) usa convoluções temporais dilatadas em várias escalas e atenção adaptativa, e relata 87,1 % de acurácia e F1-macro de 84,0 % na Sleep-EDF-20, e 85,1 % e 81,1 % na Sleep-EDF-78. Huang et al. (2026) apresentaram o SleepGPT, um modelo de fundação no domínio tempo-frequência pré-treinado com 86.335 horas de polissonografia de 8.377 pessoas. Esses trabalhos saem do recorte experimental deste estudo, que se concentrou em comparar, no mesmo protocolo, métodos clássicos com uma CNN e uma CNN seguida de LSTM bidirecional, próximas do DeepSleepNet. Eles entram aqui para situar o recorte, e não para uma comparação numérica direta.

A Tabela 1 reúne os números publicados na Sleep-EDF com o canal Fpz-Cz. Todos os valores foram conferidos no artigo original ou na tabela divulgada pelos próprios autores. Os modelos também diferem no contexto que usam: o DeepSleepNet, o TinySleepNet, o SleepEEGNet e o AttnSleep de 3 épocas recebem sequências de épocas, e não uma época isolada.

[TAB] Tabela 1 – Resultados publicados na Sleep-EDF com o canal Fpz-Cz | Fonte: elaborado pelo autor (2026), com dados dos trabalhos citados. Sleep-EDF-20: 20 sujeitos; Sleep-EDF-78: 78 sujeitos. (a) κ e F1 do N1 conforme Supratak e Guo (2020). (b) Valores da versão final dos autores (arXiv 2105.11043v3, de 26/01/2022), que traz o aviso de publicação na IEEE Transactions on Biomedical Engineering e o DOI do artigo; modelo treinado só na Sleep-EDF-78. (c) Versão do AttnSleep com 3 épocas de entrada (Tabela VI do artigo), usada aqui por ser a que o próprio artigo compara com redes sequenciais; a versão de 1 época (Tabela V do artigo) tem 84,4 %, 78,1 %, κ de 0,79 e F1 do N1 de 42,6 % na Sleep-EDF-20, e 81,3 %, 75,1 %, 0,74 e 42,0 % na Sleep-EDF-78. {larg=2.85;2.75;2.3;1.5;1.75;1.8;1.55;1.5}
Trabalho | Modelo | Base | Dobras | Acurácia (%) | F1-macro (%) | κ | F1 N1 (%)
Supratak et al. (2017) | CNN + BiLSTM | Sleep-EDF-20 | 20 | 82,0 | 76,9 | 0,76 (a) | 46,6 (a)
Mousavi, Afghah e Acharya (2019) | CNN + codificador-decodificador | Sleep-EDF-20 | 20 | 84,3 | 79,7 | 0,79 | 52,2
Supratak e Guo (2020) | TinySleepNet | Sleep-EDF-20 | 20 | 85,4 | 80,5 | 0,80 | 51,4
Eldele et al. (2021) | AttnSleep, 3 épocas de entrada | Sleep-EDF-20 | 20 | 85,6 (c) | 80,9 (c) | 0,80 (c) | 47,9 (c)
Eldele et al. (2021) | AttnSleep, 3 épocas de entrada | Sleep-EDF-78 | 20 | 82,9 (c) | 78,1 (c) | 0,77 (c) | 47,4 (c)
Supratak e Guo (2020) | TinySleepNet | Sleep-EDF-78 | 10 | 83,1 | 78,1 | 0,77 | 51,0
Phan et al. (2022) | SleepTransformer | Sleep-EDF-78 | 10 | 81,4 (b) | 74,3 (b) | 0,743 (b) | 40,4 (b)

Esses números não podem ser comparados diretamente com os deste trabalho. Cada estudo usa um número de sujeitos, uma forma de dividir treino e teste e uma versão da base diferentes. Com 20 dobras na Sleep-EDF-20, o protocolo leave-one-subject-out deixaria 19 sujeitos disponíveis para ajuste e validação, contra 16 aqui (14 no ajuste das redes e 2 na parada antecipada). Nem todos os trabalhos deixam explícito como esses 19 foram divididos entre ajuste dos pesos e validação, então essa diferença de protocolo deve ser lida com essa ressalva. Eldele et al. (2021) também informam que escolheram os hiperparâmetros da rede pelo desempenho nas próprias dobras de avaliação. A comparação feita aqui é interna e se dá sob as mesmas partições de teste: todos os modelos deste trabalho usam os mesmos 20 sujeitos, as mesmas dobras e as mesmas métricas. As seções 4.9 e 4.10 voltam à Tabela 1 com os resultados obtidos nas duas bases.
