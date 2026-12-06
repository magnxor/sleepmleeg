#!/usr/bin/env python3
"""Aplica as substituições da v3.7 (acabamento). Cada âncora precisa ocorrer exatamente uma vez."""
from pathlib import Path
AQUI = Path("/workspace/tcc-ufma/monografia/trabalho_v3")

def sub(path, old, new, label):
    p = AQUI / path
    t = p.read_text()
    n = t.count(old)
    if n != 1:
        raise SystemExit(f"FALHOU {label}: {n} ocorrências em {path}\nÂNCORA: {old[:180]!r}")
    p.write_text(t.replace(old, new, 1))
    print("ok", label)

C12 = "texto_cap1_2.md"; C35 = "texto_cap3_5.md"

# ---- Ponto 2: N1 não é a classe mais rara na Sleep-EDF-78 ----
sub(C12, "O N1 é curto e aparece nas transições, por isso é a classe mais rara. No programa",
    "O N1 é curto e aparece nas transições. Na Sleep-EDF-20 é a classe com menos épocas (6,63 % do total); na Sleep-EDF-78 isso não vale, porque o N3 tem 6,67 % das épocas e o N1, 11,01 %. No programa",
    "N1 mais rara (2.1)")
sub(C12, "Os pesos maiores nas classes raras fazem o erro no N1 pesar mais.",
    "Os pesos maiores nas classes com menos épocas fazem o erro nelas pesar mais; na Sleep-EDF-20, isso vale sobretudo para o N1.",
    "pesos classes raras (2.x)")
sub(C12, "um modelo que errasse todo o N1, cerca de 7 % das épocas, ainda poderia ter acurácia alta.",
    "um modelo que errasse todo o N1, cerca de 7 % das épocas na Sleep-EDF-20, ainda poderia ter acurácia alta.",
    "7 % N1 (2.11)")
sub(C35, "porque trata melhor o N1, a classe rara.",
    "porque trata melhor o N1, a classe com menos épocas na Sleep-EDF-20.",
    "N1 classe rara (4.4)")
sub(C35, "Essa diferença de mais de seis vezes explica o uso de pesos de classe em todos os modelos e o destaque dado ao F1-macro.",
    "Essa diferença de mais de seis vezes explica o uso de pesos de classe em todos os modelos e o destaque dado ao F1-macro. O N1 é a classe com menos épocas nesta base; na Sleep-EDF-78 (seção 4.10), a menor é o N3.",
    "N1 menos épocas (3.x tabela 3)")
sub(C35, "Eldele et al. (2021) relatam 195.479 épocas para a mesma base,",
    "Aqui, diferentemente da Sleep-EDF-20, a classe com menos épocas é o N3 (6,67 %), e não o N1 (11,01 %). Eldele et al. (2021) relatam 195.479 épocas para a mesma base,",
    "N3 menor na 78")

# ---- Ponto 1: F1-macro global x por sujeito (Sleep-EDF-78) ----
sub(C35, "Esses valores ficam abaixo dos globais (0,752, 0,688 e 0,717), em parte porque seis sujeitos não têm N3 e recebem F1 zero nessa classe.",
    "Esses valores são médias por sujeito, em que cada pessoa pesa igual, e ficam abaixo dos valores globais da Tabela 12, calculados com todas as épocas juntas (0,752, 0,690 e 0,705, na mesma ordem), em parte porque seis sujeitos não têm N3 e recebem F1 zero nessa classe.",
    "F1 global x sujeito")

# ---- Ponto 3: 'isola o efeito da representação' ----
sub(C35, "A comparação da CNN que isola o efeito da representação é com esses dois modelos sem contexto, e a conclusão é que, com 14 sujeitos de treino, aprender as características a partir do sinal bruto não superou as 19 características definidas manualmente.",
    "A comparação mais direta da CNN é com esses dois modelos sem contexto, que também decidem cada época isoladamente. Ela não isola o efeito da representação, porque os modelos diferem também na capacidade, no otimizador, na parada antecipada e no número de sujeitos no ajuste (14 contra 16). Nessa configuração, com 14 sujeitos de treino, aprender as características a partir do sinal bruto não superou as 19 características definidas manualmente.",
    "isola o efeito")

# ---- Ponto 4: regras fixas, valores efetivos mudam com a dimensão ----
sub(C35, "Parte dos valores é o padrão da biblioteca (C = 1 e γ = scale no SVM); outros foram fixados sem varredura,",
    "Parte dos valores é o padrão da biblioteca (C = 1 e γ = scale no SVM, max_features = \"sqrt\" no Random Forest). O que ficou fixo, nesses dois casos, foram as regras, e não os valores efetivos, que mudam com o número de características d: o Random Forest sorteia int(√d) características por nó (4, 9 e 16 com d = 19, 95 e 285), e o γ do SVM RBF vale 1/(d · variância de X), isto é, 1/d com as características padronizadas (cerca de 0,053, 0,011 e 0,0035). Os demais valores foram fixados sem varredura,",
    "regras fixas 3.6")
sub(C35, "√d características por nó; class_weight",
    "max_features = sqrt (√d características por nó); class_weight", "tabela 2 RF")
sub(C35, "C = 1; γ = scale; class_weight = balanced; um contra um",
    "C = 1; γ = scale (1/d com dados padronizados); class_weight = balanced; um contra um", "tabela 2 SVM")
sub(C35, "as dobras, o pré-processamento e os hiperparâmetros são os mesmos, e só o número de épocas vizinhas muda.",
    "as dobras, o pré-processamento e as regras de hiperparâmetros são os mesmos, e só o número de épocas vizinhas muda. Os valores efetivos de max_features e de γ acompanham a dimensão da entrada: com ±2 (d = 95) o Random Forest sorteia 9 características por nó e γ = 1/95, e com ±7 (d = 285) sorteia 16 e γ = 1/285.",
    "4.11 regras")
sub(C35, "O SVM com ±7 usou o mesmo C e os mesmos demais hiperparâmetros do ±2, sem ajuste.",
    "O SVM com ±7 usou o mesmo C e as mesmas regras de hiperparâmetros do ±2, sem ajuste; com γ = scale, o γ efetivo mudou de 1/95 para 1/285.",
    "4.11 SVM frase")

# ---- Ponto 5: 19 sujeitos ----
sub(C12, "o protocolo leave-one-subject-out deixaria 19 sujeitos para o ajuste, contra 16 aqui (14 para as redes). Nem todos os trabalhos deixam explícito se os 19 entraram de fato no ajuste dos pesos, então essa diferença de protocolo deve ser lida com essa ressalva.",
    "o protocolo leave-one-subject-out deixaria 19 sujeitos disponíveis para ajuste e validação, contra 16 aqui (14 no ajuste das redes e 2 na parada antecipada). Nem todos os trabalhos deixam explícito como esses 19 foram divididos entre ajuste dos pesos e validação, então essa diferença de protocolo deve ser lida com essa ressalva.",
    "19 sujeitos 2.13")
sub(C35, "Trabalho | Dobras (sujeitos de treino) | Acurácia (%)", "Trabalho | Dobras (sujeitos disponíveis para ajuste e validação) | Acurácia (%)", "tabela 11 cabeçalho")
sub(C35, "Este trabalho: CNN+LSTM | 5 (14) |", "Este trabalho: CNN+LSTM | 5 (16) |", "tabela 11 CNN+LSTM")
sub(C35, "com dados da Tabela 1. {larg=6.8;2.0;2.0;2.1;1.5;1.6}",
    "com dados da Tabela 1. Nos trabalhos publicados, o número entre parênteses vem do protocolo de 20 dobras, que deixa 19 sujeitos; nem todos informam como os dividiram entre ajuste e validação. Neste trabalho, as redes usaram 14 dos 16 no ajuste dos pesos e 2 na parada antecipada, e o Random Forest usou os 16 no ajuste. {larg=5.8;3.0;2.0;2.1;1.5;1.6}",
    "tabela 11 fonte")
sub(C35, "as redes treinaram com 14 sujeitos por dobra, e não 19;",
    "as redes tinham 16 sujeitos disponíveis por dobra (14 no ajuste dos pesos), contra 19 nos estudos com 20 dobras;",
    "19 sujeitos 4.9")
sub(C35, "com mais sujeitos de treino por dobra, e a versão de 3 épocas",
    "com mais sujeitos disponíveis por dobra, e a versão de 3 épocas", "19 sujeitos 4.10 lit")

# ---- Ponto 6: contexto implícito do FIR de fase zero ----
sub(C35, "mantendo as bandas de interesse do sono, que vão até 30 Hz.",
    "mantendo as bandas de interesse do sono, que vão até 30 Hz. A filtragem foi feita no registro contínuo, antes do recorte da vigília e da divisão em épocas. Como o filtro tem fase zero e 1.101 amostras, cada amostra filtrada depende de até 550 amostras (5,5 s) de cada lado, com pesos menores nas pontas da janela. Os trechos perto das bordas de uma época de 30 s refletem, portanto, um pouco do sinal das épocas vizinhas, em todos os modelos, inclusive nos que não recebem contexto explícito. Esse contexto implícito vem do pré-processamento e tem alcance de no máximo 5,5 s de cada lado; o contexto explícito, descrito na seção 3.4, acrescenta épocas inteiras vizinhas como entrada. Como cada registro é filtrado por inteiro e pertence a um único sujeito, o efeito não atravessa sujeitos nem a fronteira entre treino e teste. Não se mediu quanto ele contribui para o desempenho.",
    "FIR contexto implícito 3.2")
sub(C35, "Dois pontos precisam ficar claros. O primeiro é que",
    "Três pontos precisam ficar claros. O primeiro é que", "3.4 três pontos")
sub(C35, "embora a previsão da rede ainda alcance até 14 épocas de cada lado.",
    "embora a previsão da rede ainda alcance até 14 épocas de cada lado. O terceiro é que todos os modelos, mesmo sem contexto explícito, recebem um contexto implícito do filtro FIR de fase zero (seção 3.2), de no máximo 5,5 s de cada lado de cada amostra; ele não foi medido nem removido, e é menor que o contexto explícito de épocas inteiras.",
    "3.4 contexto implícito")
sub(C35, "O descarte de épocas de movimento e sem pontuação no meio da noite",
    "O filtro FIR de fase zero, aplicado ao registro contínuo, dá a todos os modelos um contexto implícito de até 5,5 s de cada lado, cuja contribuição não foi medida (seção 3.2). O descarte de épocas de movimento e sem pontuação no meio da noite",
    "limitações contexto implícito")

# ---- Ponto 7 ----
sub(C35, "Essa variação indica que dois sujeitos de validação são pouco", "Essa variação sugere que dois sujeitos de validação são pouco", "indica->sugere")

# ---- Ponto 8: previsões regeneradas ----
sub(C35, "As duas regenerações reproduziram exatamente as métricas globais já publicadas (por exemplo, acurácia de 0,8084 para a CNN+LSTM e de 0,8152 para o Random Forest com contexto), o que garante que o teste usa as mesmas previsões das tabelas.",
    "As duas regenerações reproduziram as métricas globais já publicadas (por exemplo, acurácia de 0,8084 para a CNN+LSTM e de 0,8152 para o Random Forest com contexto) e também as matrizes de confusão completas, célula a célula, para a CNN+LSTM, a CNN por época e o Random Forest com contexto. Métricas e matrizes iguais são compatíveis com previsões iguais, mas não as garantem: os vetores de previsão originais da Sleep-EDF-20 não foram guardados, e por isso a comparação época a época não pôde ser feita.",
    "previsões regeneradas")

# ---- Ponto 9 (menor, da conferência de texto): 'confirmou' na 78 ----
sub(C35, "Na Sleep-EDF-78, com 10 dobras, ela se confirmou em todas as métricas (seção 4.10).",
    "Na Sleep-EDF-78, com 10 dobras, a mesma direção apareceu em todas as métricas (seção 4.10).",
    "confirmou->apareceu")

# ---- ajuste posterior: cabeçalho mais curto na Tabela 11, expressão completa na nota ----
sub(C35, "Dobras (sujeitos disponíveis para ajuste e validação)", "Dobras (sujeitos disponíveis)", "tabela 11 cabeçalho curto")
sub(C35, "Nos trabalhos publicados, o número entre parênteses vem do protocolo de 20 dobras, que deixa 19 sujeitos; nem todos informam como os dividiram entre ajuste e validação.",
    "O número entre parênteses é o de sujeitos disponíveis para ajuste e validação. Nos trabalhos publicados, vem do protocolo de 20 dobras, que deixa 19 sujeitos; nem todos informam como os dividiram entre ajuste e validação.", "tabela 11 nota")
sub(C35, "{larg=5.8;3.0;2.0;2.1;1.5;1.6}", "{larg=6.0;2.8;2.0;2.1;1.5;1.6}", "tabela 11 larguras")

# ===================== v3.7b: ajustes menores da seção 3 da auditoria =====================
sub(C12, "Figura 1 – Fluxo de trabalho deste estudo, com o experimento principal nos 20 sujeitos e a avaliação ampliada nos 78 sujeitos da mesma coorte",
    "Figura 1 – Fluxo de trabalho do experimento principal, com os 20 sujeitos, 39 noites e 5 dobras. A avaliação ampliada nos 78 sujeitos da mesma coorte segue o mesmo caminho, com 10 dobras (seção 4.10)",
    "Fig. 1 legenda")

sub(C12, "A média de $K$ periodogramas reduz a variância da estimativa e reduz também a resolução em frequência, que passa a ser $f_s/L$. Com $f_s = 100$ Hz e trechos de 4 s ($L = 400$ amostras), a resolução é de 0,25 Hz. Numa época de 3.000 amostras, com sobreposição de 50 %, cabem $K = 14$ trechos.",
    "A média de $K$ periodogramas reduz a variância da estimativa. O preço é a resolução: cada trecho tem $L$ amostras, então o espaçamento entre as frequências da FFT (os bins) é $f_s/L$. Com $f_s = 100$ Hz e trechos de 4 s ($L = 400$ amostras), esse espaçamento é de 0,25 Hz, o valor de $\\Delta f$ usado nas equações da seção 2.5.1. A resolução espectral efetiva é um pouco mais larga que esse espaçamento, porque a janela de Hann, padrão da função welch do SciPy usada no código, alarga o lóbulo principal do periodograma. Numa época de 3.000 amostras, com sobreposição de 50 %, cabem $K = 14$ trechos.",
    "resolução vs bins")

sub(C12, r"$\Delta f$ é a resolução da PSD (0,25 Hz neste trabalho)",
    r"$\Delta f$ é o espaçamento entre as frequências da PSD (0,25 Hz neste trabalho)",
    "Delta f espaçamento 2.5.1")

sub(C12, "A mobilidade é proporcional à frequência quadrática média do sinal: para uma senoide de frequência $f$ amostrada a $f_s$, ela vale aproximadamente $2\\pi f/f_s$.",
    "No tempo contínuo, com a derivada no lugar da diferença, a mobilidade é proporcional à frequência quadrática média do sinal. Com a diferença discreta usada aqui, a relação é aproximada: para uma senoide de frequência $f$ amostrada a $f_s$, a mobilidade vale aproximadamente $2\\pi f/f_s$.",
    "Hjorth discreta")

sub(C12, "E a camada final usa a função softmax, que transforma as saídas $z_k$ em probabilidades:",
    "A camada final da rede devolve cinco valores, os logits $z_k$, um por classe, sem normalização. A função softmax transforma esses logits em probabilidades:",
    "CNN logits intro")

sub(C12, "em que $z_k$ é a saída (logit) da classe $k$ e $p_k$ é a probabilidade atribuída a ela. As cinco probabilidades somam 1.",
    "em que $z_k$ é o logit da classe $k$ e $p_k$ é a probabilidade atribuída a ela. As cinco probabilidades somam 1. No código, a softmax não é uma camada à parte: a função de perda (entropia cruzada do PyTorch, CrossEntropyLoss) aplica a log-softmax internamente aos logits. Na inferência, a classe prevista é a de maior logit, o que equivale à de maior probabilidade.",
    "CNN softmax implícita")

sub(C12, "O segundo é o teste de postos sinalizados de Wilcoxon (WILCOXON, 1945), que não supõe normalidade. Ele ordena os $\\left|d_i\\right|$, soma os postos das diferenças positivas e compara com a distribuição dessa soma quando os sinais são aleatórios.",
    "O segundo é o teste de postos sinalizados de Wilcoxon (WILCOXON, 1945), que não supõe normalidade, mas supõe que, sob a hipótese nula, as diferenças $d_i$ sejam simétricas em torno de zero. Essa simetria também não dá para verificar com cinco valores. Ele ordena os $\\left|d_i\\right|$, soma os postos das diferenças positivas e compara com a distribuição dessa soma quando os sinais são aleatórios.",
    "Wilcoxon simetria")

sub(C35, "dentro de famílias definidas de antemão.",
    "dentro de famílias fixadas depois da escolha exploratória das duas comparações e das quatro métricas, e antes do cálculo do ajuste de Holm. Essas famílias não foram definidas antes de se verem os resultados.",
    "famílias Holm")

sub(C35, "A Tabela 6 coloca lado a lado as melhores variantes de cada modelo clássico, ambas com contexto.",
    "A Tabela 6 coloca lado a lado o Random Forest e o SVM RBF, ambos com contexto de ±2 épocas. O RBF foi o SVM de maior F1-macro e F1 do N1; o linear com o mesmo contexto teve acurácia um pouco maior (0,796 contra 0,790, Tabela 5). Qual é a melhor variante do SVM depende, portanto, da métrica.",
    "melhores variantes")

sub(C35, "não tem como distinguir um N1 de um REM ou de uma vigília tranquila, que têm EEG parecido (Quadro 1).",
    "tem dificuldade em distinguir um N1 de um REM ou de uma vigília tranquila, que têm EEG parecido (Quadro 1).",
    "dificuldade em distinguir")

sub(C35, "Todos os modelos tiveram desempenho menor que na Sleep-EDF-20. O Random Forest com contexto passou de 81,5 % para 77,5 % de acurácia, e a CNN+LSTM, de 80,8 % para 79,4 %. A queda também aparece na literatura:",
    "Todos os modelos apresentaram menor acurácia que na Sleep-EDF-20. O Random Forest com contexto passou de 81,5 % para 77,5 %, e a CNN+LSTM, de 80,8 % para 79,4 %. O F1 do N1, porém, subiu nos três modelos principais: de 0,285 para 0,3075 no Random Forest com contexto, de 0,411 para 0,4270 no SVM RBF com contexto e de 0,437 para 0,5162 na CNN+LSTM. A queda da acurácia também aparece na literatura:",
    "menor acurácia 78")

sub(C35, "Os dados sustentam, portanto, uma conclusão em duas partes. A CNN+LSTM é superior ao SVM com contexto em todas as métricas e superior ao Random Forest com contexto em F1-macro e N1, com o κ também favorável, mas com evidência um pouco menor.",
    "Os dados sustentam, portanto, uma conclusão em duas partes, restrita às configurações avaliadas e à análise exploratória da seção 3.9. A CNN+LSTM foi superior ao SVM com contexto ±2 em todas as métricas e superior ao Random Forest com contexto ±2 em F1-macro e N1, com o κ também favorável, mas com evidência um pouco menor.",
    "superioridade qualificada")

sub(C35, "O acréscimo de contexto temporal melhorou todos os modelos, e a análise de sensibilidade da seção 4.11 é compatível com",
    "O acréscimo de contexto de ±2 épocas melhorou os modelos nas comparações principais (acurácia, F1-macro e κ). Isso não vale para todas as métricas nem para todos os tamanhos de janela: no Random Forest, passar de ±2 para ±7 baixou o F1-macro e o F1 do N1 (seção 4.11). A análise de sensibilidade da seção 4.11 é compatível com",
    "contexto comparações principais")

sub(C35, "a avaliação com contexto apenas passado, que permitiria o uso em tempo real,",
    "a avaliação com contexto apenas passado e com filtragem causal ou de latência controlada, necessária para o uso em tempo real, já que o filtro FIR deste trabalho é de fase zero e usa até 5,5 s de cada lado,",
    "tempo real filtro causal")
