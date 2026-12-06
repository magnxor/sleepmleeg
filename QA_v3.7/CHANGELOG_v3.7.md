# O que mudou na v3.7 (e por que)

A v3.6 passou por uma terceira revisão externa. Esta versão é só de acabamento: não houve experimento novo nem retrino. Cada ponto foi conferido no texto, no código e nos arquivos de resultado. Só entrou o que procedia.

A monografia ficou com 87 páginas físicas (era 85 na v3.6). O acréscimo vem da distinção entre métricas globais e por sujeito, da especificação do contexto implícito do filtro, das ressalvas de redação e dos ajustes menores da seção 3 da auditoria.

Commit correspondente: o desta versão no repositório magnxor/sleepmleeg, ramo main (mensagem: v3.7: acabamento da monografia).

## Correções de números e de redação (pontos 1 a 8)

- **F1-macro na Sleep-EDF-78 (pág. 63 da v3.6).** O texto trazia 0,688 e 0,717 como valores globais do Random Forest e do SVM RBF, números que não aparecem nos resultados dessa base. Os globais da Tabela 12 estão certos: 0,7522, 0,6903 e 0,7052 (CNN+LSTM, RF com contexto e SVM RBF com contexto). As médias por sujeito, em que cada pessoa pesa igual, são 0,709, 0,630 e 0,661. O texto agora distingue as duas coisas e usa 0,752, 0,690 e 0,705 para os globais.
- **N1 como “classe mais rara”.** Vale só na Sleep-EDF-20 (6,63 % das épocas). Na Sleep-EDF-78 a menor é o N3 (13.039 épocas, 6,67 %), e o N1 tem 21.521 (11,01 %). Seis trechos foram reescritos.
- **“Isola o efeito da representação”.** Reescrito. A CNN e os clássicos sem contexto também diferem em capacidade, otimizador, parada antecipada e número de sujeitos no ajuste (14 contra 16).
- **Regras de hiperparâmetros, não valores efetivos.** No código, o Random Forest usa o padrão `max_features="sqrt"` e o SVM RBF usa `gamma="scale"`. Com d = 19, 95 e 285, o RF sorteia 4, 9 e 16 características por nó, e o γ vale 1/d com os dados padronizados. O texto das seções 3.6 e 4.11 e a Tabela 2 passam a dizer que o que ficou fixo foram as regras.
- **“19 sujeitos”.** Trocado por “sujeitos disponíveis para ajuste e validação” na seção 2.13, na Tabela 11 e nas seções 4.9 e 4.10. As redes deste trabalho tinham 16 disponíveis por dobra (14 no ajuste dos pesos e 2 na parada antecipada).
- **Contexto implícito do FIR.** O código aplica `raw.filter` no registro contínuo, antes do recorte da vigília e da divisão em épocas. O filtro de fase zero tem 1.101 amostras, então cada amostra depende de até 5,5 s de cada lado. Isso vale para todos os modelos, inclusive os sem contexto explícito, e não foi medido. Entrou nas seções 3.2 e 3.4 e nas limitações.
- **“Indica” na pág. 53 da v3.6.** Trocado por “sugere”, na variação do ponto de parada com dois sujeitos de validação.
- **Previsões regeneradas (pág. 45 da v3.6).** Os vetores originais de previsão da Sleep-EDF-20 não foram guardados, então não deu para comparar época a época. As matrizes de confusão regeneradas da CNN+LSTM, da CNN por época e do Random Forest com contexto são idênticas, célula a célula, às matrizes originais (`codigo/confere_matrizes_confusao.py`, `resultados/v37/`). O texto descreve o que foi verificado e não afirma mais que métricas iguais garantem previsões iguais.
- Extra: “ela se confirmou” na Sleep-EDF-78 passou a “a mesma direção apareceu”.

## Ajustes menores da seção 3 da auditoria

Todos os 12 itens procediam e foram aplicados. A Figura 1 não foi redesenhada; só a legenda mudou.

- Pág. 14. A figura mostra o experimento principal (20 sujeitos, 39 noites, 42.307 épocas, 5 dobras). A legenda agora diz isso e remete a avaliação dos 78 sujeitos à seção 4.10.
- Pág. 18. O espaçamento entre os bins da FFT é fs/L = 0,25 Hz (o Δf das equações). A resolução espectral efetiva é um pouco mais larga, por causa da janela de Hann, padrão da função `welch` do SciPy usada no código. A média dos periodogramas reduz a variância; o espaçamento vem do comprimento do trecho, não da média. A definição de Δf na seção 2.5.1 foi alinhada a isso.
- Pág. 23. A proporcionalidade da mobilidade de Hjorth à frequência quadrática média vale no tempo contínuo, com a derivada. Com a diferença discreta usada aqui, a relação é aproximada (para uma senoide, cerca de 2πf/fs).
- Pág. 26. A CNN devolve logits. A softmax não é uma camada à parte: o `CrossEntropyLoss` do PyTorch aplica a log-softmax internamente. Na inferência, a classe prevista é a de maior logit.
- Pág. 30. O Wilcoxon não supõe normalidade, mas supõe simetria das diferenças em torno de zero sob a hipótese nula; com cinco valores isso também não dá para verificar.
- Pág. 45. As famílias do Holm foram fixadas depois da escolha exploratória das duas comparações e das quatro métricas, e antes do cálculo do ajuste. Não foram definidas antes de se verem os resultados. Saiu a expressão “definidas de antemão”.
- Pág. 50. “Melhores variantes” dependia da métrica: o SVM linear com ±2 tem acurácia 0,796, contra 0,790 do RBF, que leva em F1-macro e N1 (Tabela 5). A Tabela 6 agora apresenta o RF e o SVM RBF com essa ressalva.
- Pág. 52. “Não tem como distinguir” passou a “tem dificuldade em distinguir”.
- Pág. 62. Todos apresentaram menor acurácia na Sleep-EDF-78, mas o F1 do N1 subiu nos três modelos principais: 0,285 → 0,3075 (RF), 0,411 → 0,4270 (SVM RBF) e 0,437 → 0,5162 (CNN+LSTM).
- Pág. 65. A superioridade ficou restrita às configurações avaliadas e à análise exploratória da seção 3.9, e explicitamente ao contexto ±2 na comparação com o SVM.
- Pág. 73. O ganho do contexto vale nas comparações principais com ±2 (acurácia, F1-macro e κ). No Random Forest, passar de ±2 para ±7 baixou o F1-macro e o F1 do N1.
- Pág. 73. A proposta de classificação em tempo real inclui filtragem causal ou de latência controlada, porque o FIR deste trabalho é de fase zero e usa até 5,5 s de cada lado.

## Conferências

- Os 53 DOIs de `referencias.md` foram resolvidos no doi.org e conferidos no Crossref (`codigo/confere_dois.py`, `resultados/v37/dois_resolucao.json`). Lee 2022, SleepMFormer, ADG-SleepNet, SleepGPT, Rosenberg 2013 e Strobl 2007 batem com título, ano, periódico, volume e páginas. O DOI do PhysioNet é do DataCite e resolve no doi.org.
- Os arquivos de resultado do commit 7a2052b são idênticos aos de `/workspace/tcc-ufma/resultados` (nenhum arquivo de dados difere). Os números corrigidos nesta versão saíram desses mesmos arquivos. Não foi feita uma varredura automática de todos os números do texto, nem a reconferência da conta de 959.941 parâmetros.

## Kit de defesa

O kit em https://tcc.wowlytics.tech foi atualizado (versão `27ae0092`): N1 e N3 nas duas bases, contexto implícito do filtro, distinção entre espaçamento dos bins e resolução efetiva, e a correção das contagens de lacunas (61/57 e 288), que no kit ainda estavam nos valores da v3.5. Há 192 questões (uma a mais: classe com menos épocas na Sleep-EDF-78).

## Arquivos

- PDF e docx no box: `/workspace/tcc-ufma/monografia/monografia_rascunho_v3.7.pdf` (87 páginas) e `.docx`. Fontes em `trabalho_v3/`. Backup da v3.6 em `QA_v3.7/backup_fontes_v3.6/`. Scripts de edição: `aplicar_v37.py` e `aplicar_v37b.py`.
- Scripts novos de conferência: `codigo/confere_matrizes_confusao.py`, `codigo/confere_dois.py`; saídas em `resultados/v37/`.
- Drive (pasta `1V-VRFFscIurvlRTtjiKKZb7UAh37VuE3`, arquivos novos):
  - PDF: `1cdKr3gUbMIlxD4Wf_eIZSM62bqfMONwN`
  - docx: `1cKxQwZEbhR_lWg8yakq5BwAOLzL7qKeJ`
  - Google Doc: `1j7-Ah0Lj01o4av6QkQVvx_5j0rWp34zIPLNJGww51SQ`
