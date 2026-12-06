# Changelog da monografia v3.7.1

Acabamento da v3.7, sem experimento novo, a partir do parecer final do ChatGPT (conteúdo científico encerrado; quatro retoques de baixa gravidade) e da checagem de integridade que tinha ficado pendente. A tag anotada `v3.7.1` aponta para o commit desta versão no repositório https://github.com/magnxor/sleepmleeg.

## Redação

1. **Pág. 12 (justificativa).** O classificador *pode vir a* apoiar a análise ou reduzir o tempo de revisão, e oferece uma segunda leitura, sempre igual para o mesmo sinal, que o técnico pode revisar. Ficou explícito que a redução de tempo não foi medida neste trabalho.
2. **Págs. 30 e 47.** A ressalva da seção 2.12 sobre a dependência das diferenças (sobreposição dos treinos na validação cruzada; sujeitos da mesma dobra avaliados pelo mesmo modelo) vale também para o Wilcoxon por sujeito. O trecho foi acrescentado na fundamentação e repetido, de forma explícita, na seção 3.9.
3. **Págs. 48 e 78.** Texto e referência bibliográfica (CUNHA, 2026) apontam para a mesma tag: `https://github.com/magnxor/sleepmleeg/tree/v3.7.1`. A tag foi criada depois do commit desta versão.
4. **Pág. 76.** A afirmação de melhoria com contexto ±2 ficou limitada aos modelos clássicos, nas comparações principais (acurácia, F1-macro e κ), com a ressalva já existente de que isso não vale para todas as métricas nem para todos os tamanhos de janela. A BiLSTM foi separada: ela recebe sequências de 15 épocas e, no modo agregado, combina previsões que chegam a 14 épocas de cada lado.

Pré-textuais (ficha catalográfica e banca) continuam em `[PREENCHER]`, a cargo do Allan e da biblioteca.

O PDF da v3.7.1 tem 88 páginas (a v3.7 tinha 87). O acréscimo veio dos parágrafos acima: a conclusão começa na página impressa 75, as referências na 78 e o apêndice na 84 (um a mais que na v3.7). O código do apêndice termina na página impressa 86.

## Integridade

### Parâmetros da CNN+LSTM

O modelo foi instanciado a partir das classes `EpocaCNN` e `SeqLSTM` de `codigo/redes78_nucleo.py` (as classes foram copiadas para `codigo/conta_parametros.py`; o módulo original não foi importado, porque inicia o treino). Com um lote fictício, a CNN mapeia épocas de 3.000 amostras para embeddings de 128 dimensões, e a LSTM devolve logits de 15 passos.

| Contagem | Valor |
|---|---|
| CNN completa (com classificador por época) | 299.845 |
| Classificador da CNN (`cls`, não usado na inferência da CNN+LSTM) | 645 |
| CNN sem o classificador | 299.200 |
| LSTM completa | 660.741 |
| Soma das duas redes completas | 960.586 |
| **Parâmetros efetivos na inferência (CNN sem `cls` + LSTM)** | **959.941** |

O número 959.941 do texto está confirmado. O 960.586 inclui o classificador da CNN, que não entra no encadeamento.

### Varredura dos números

Script: `codigo/varredura_numeros_v371.py`. Saída: `resultados/v371/varredura_numeros.json` e `resultados/v371/nota_varredura.md`.

- Tabelas principais (221 células conferidas contra `resultados/`): nenhuma divergência verdadeira. Os “verificar” iniciais da Tabela 3 eram números com ponto de milhar (8.284 = 8.284 épocas, etc.).
- Afirmações conferidas (42.307 e 195.462 épocas, 1.514 previsões afetadas, 959.941 parâmetros, tempos 66,1 s, 290,9 s, 511,2 s = 295,9 + 195,6 + 19,7, métricas centrais, Holm da Tabela 14): conferem com os arquivos em `resultados/`.
- Médias e desvios da Tabela 12 (3 sementes): conferem com `resultados/sleepedf78/estatistica_sleepedf78.json` (`sementes_CNN+LSTM`), que usa os valores de precisão plena. Recalcular o desvio e a média só a partir das células já arredondadas a 4 casas dava 0,0018 no dp do κ e 0,8021 na média do F1 do N2; os valores impressos (0,0017 e 0,8020) são o arredondamento correto das estatísticas oficiais (dp do κ = 0,001747…; média do F1 do N2 = 0,802034…). Nada foi alterado.
- Tabela 8, LSTM dobra 0: o texto traz 15 (10). No CSV das curvas, com F1 arredondado a 3 casas, as passadas 8 e 10 empatam em 0,705. O treino só atualiza o melhor se o ganho for maior que 10^{-4}, então o 10 pode estar certo no log original. Não alterei.

Nenhum número do texto precisou ser corrigido.

## Kit de defesa

Uma resposta da arguição (“Qual a aplicação prática disso?”) repetia que o classificador reduz o tempo de análise. Foi alinhada à justificativa da monografia (pode vir a apoiar ou reduzir; a redução não foi medida). As demais respostas numéricas não mudaram.
