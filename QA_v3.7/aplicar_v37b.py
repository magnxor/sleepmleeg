#!/usr/bin/env python3
"""Aplica os ajustes menores da seção 3 (v3.7b). Cada âncora precisa ocorrer exatamente uma vez."""
from pathlib import Path
AQUI = Path("/workspace/tcc-ufma/monografia/trabalho_v3")

def sub(path, old, new, label):
    p = AQUI / path
    txt = p.read_text()
    n = txt.count(old)
    if n != 1:
        raise SystemExit(f"FALHOU {label}: {n} ocorrências em {path}\nÂNCORA: {old[:180]!r}")
    p.write_text(txt.replace(old, new, 1))
    print("ok", label)

C12 = "texto_cap1_2.md"; C35 = "texto_cap3_5.md"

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
