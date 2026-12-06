# sleepmleeg: classificação de estágios do sono com EEG (Random Forest, SVM, CNN e CNN+LSTM)

Repositório: https://github.com/magnxor/sleepmleeg

Código do Trabalho de Conclusão de Curso **"Aplicação de métodos de aprendizado de máquina na classificação de estados de sono usando sinais de EEG"**, de Mattheus Magno Santos Cunha (Engenharia Elétrica, Universidade Federal do Maranhão), sob orientação do Prof. Dr. Allan Kardec Duailibe Barros Filho.

O trabalho classifica os cinco estágios do sono (W, N1, N2, N3 e REM, padrão AASM) em épocas de 30 s do canal Fpz-Cz da base pública Sleep-EDF Expanded. Compara Random Forest e SVM (19 características espectrais e temporais por época, com e sem contexto de ±2 épocas) com uma CNN 1D sobre o sinal bruto e uma CNN seguida de LSTM bidirecional sobre sequências de 15 épocas. A validação é sempre por sujeito (GroupKFold): ninguém aparece no treino e no teste da mesma dobra.

- **Experimento principal:** Sleep-EDF-20 (20 sujeitos, 39 noites, 42.307 épocas), 5 dobras.
- **Validação adicional:** Sleep-EDF-78 (78 sujeitos, 153 noites, 195.462 épocas), 10 dobras, CNN+LSTM com 3 sementes (42, 43 e 44).

## Dados

Os dados não estão neste repositório. Eles vêm da [Sleep-EDF Database Expanded, versão 1.0.0, no PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/) (subconjunto Sleep Cassette; DOI 10.13026/C2X676). Os scripts `baixar_dados.py` e `baixar_dados78.py` baixam os registros pela função `mne.datasets.sleep_physionet` do MNE-Python para a pasta `dados/` (cerca de 1,9 GB para 20 sujeitos e bem mais para os 78).

## Ambiente

- **Modelos clássicos, características e estatística:** CPU, Python 3.13.5 e as versões de `requirements.txt` (MNE 1.13.2, scikit-learn 1.9.1, NumPy 2.5.4, SciPy 1.18.1, Pandas 3.1.1, Matplotlib 3.11.2).
- **Redes neurais:** Kaggle, GPU NVIDIA Tesla T4, Python 3.13.16, PyTorch 2.11.0, scikit-learn 1.6.1, NumPy 2.1.3 e Pandas 2.3.3 (`requirements-redes.txt`). Sementes 42 na Sleep-EDF-20 e 42, 43 e 44 na Sleep-EDF-78. O cuDNN foi configurado em modo determinístico, mas uma nova execução na GPU pode variar nos últimos dígitos.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Os scripts calculam a raiz do projeto como a pasta acima de `codigo/`, e criam `dados/` e `resultados/` ali. Rode-os a partir de qualquer pasta, por exemplo `python codigo/pipeline_semana1.py`.

## Ordem dos scripts

### Sleep-EDF-20 (experimento principal)

1. `codigo/baixar_dados.py` baixa os 20 sujeitos.
2. `codigo/pipeline_semana1.py` pré-processa o canal Fpz-Cz (filtro de 0,3 a 35 Hz, corte da vigília a 30 min, épocas de 30 s), extrai as 19 características e roda o Random Forest com e sem contexto.
3. `codigo/pipeline_semana2_svm.py` roda os SVMs linear e RBF nas mesmas dobras. `codigo/metricas_por_dobra_classicos.py` gera as métricas por dobra.
4. `codigo/preparar_sinal_bruto.py` extrai o sinal bruto (3.000 amostras por época) e gera `dados/epocas_brutas_semana2.npz`.
5. **Kaggle:** envie o `.npz` como dataset privado e rode `codigo/kaggle_kernel/semana2_cnn_lstm_kaggle.ipynb` (gerado por `gerar_notebook_kaggle.py`) com GPU T4. Os resultados da CNN e da CNN+LSTM ficam em `resultados/semana2/kaggle/`.
6. `codigo/tabela_4_modelos.py` junta a tabela comparativa. `codigo/predicoes_rf_contexto.py` e `codigo/predicoes_redes_cpu.py` regeneram as previsões época a época (as redes, a partir dos pesos salvos, que não estão neste repositório; o arquivo `resultados/estatistica/predicoes_redes_cpu.npz` já traz o resultado).
7. `codigo/teste_estatistico.py` faz Wilcoxon, t pareado e bootstrap por sujeito (10.000 reamostragens).
8. `codigo/gerar_figuras_v2.py` gera as figuras 1 a 16 em `figuras/`.

### Sleep-EDF-78 (validação adicional)

1. `codigo/baixar_dados78.py` baixa os 78 sujeitos.
2. `codigo/prep78.py` repete o pré-processamento e grava as características, `kaggle_dataset78/epocas_brutas_78.npz` e as 10 dobras fixas em `kaggle_dataset78/folds78.json`.
3. `codigo/classicos78.py RF_baseline RF_contexto_pm2 SVM_RBF_baseline SVM_RBF_contexto_pm2 ...` roda os modelos clássicos.
4. **Kaggle:** `codigo/gerar_script_kaggle78.py` gera os scripts de `codigo/kaggle_kernel78/` (a rede está em `redes78_nucleo.py`). Rode `seed42` e `seed43-44` com os dois arquivos de `kaggle_dataset78/` como dataset anexado. Troque `magnomatth` pelo seu usuário do Kaggle nos arquivos `kernel-metadata.json` e em `gerar_script_kaggle78.py`. Baixe as saídas para `resultados/sleepedf78/kaggle/`.
5. `codigo/estat78.py` e `codigo/estat78_sujeitos.py` fazem a estatística nas 10 dobras e nos 78 sujeitos. `codigo/tabela_final78.py` gera a tabela final e a comparação com a literatura. `codigo/gerar_figura17_v3.py` gera a Figura 17.

Os notebooks `semana1_baseline_colab.ipynb`, `semana2_cnn_lstm_colab.ipynb` e `semana2_cnn_lstm_kaggle.ipynb` são as versões para Colab e Kaggle do mesmo código.

### Monografia v3.5 (Holm e janela central)

Estes scripts não retreinam os modelos. Usam os p-valores e os pesos já salvos.

9. `codigo/holm_comparacoes_multiplas.py` aplica o procedimento de Holm às famílias de 8 hipóteses já testadas (4 métricas × 2 comparações). A saída é `resultados/v35/holm.json`.
10. `codigo/avaliacao_janela_central.py` reavalia a CNN+BiLSTM na Sleep-EDF-20 com os mesmos pesos, dobras e semente 42, usando só a previsão central de cada janela de 15 épocas (sem agregar logits sobrepostos). A saída é `resultados/v35/janela_central.json` e `resultados/v35/predicoes_janela_central.npz`. Requer `dados/epocas_brutas_semana2.npz` e os checkpoints em `resultados/semana2/kaggle/` (os pesos não estão neste repositório; as previsões já estão).
11. `codigo/verifica_delta_f.py` confere que a PSD do SciPy é unilateral e que omitir o fator Δf (0,25 Hz) desloca o logaritmo da potência total. Como log10(0,25) = −0,60206, o valor do código fica 0,60206 acima do logaritmo da potência física.

### Monografia v3.7.1 (acabamento)

Ajustes de redação sobre a redução de tempo (não medida), a ressalva de dependência no Wilcoxon por sujeito, a citação pela tag `v3.7.1` e o alcance do contexto ±2 (modelos clássicos; a BiLSTM usa janela de 15 / ±14 no modo agregado). A instância do modelo confirma 959.941 parâmetros efetivos da CNN+LSTM. A varredura dos números do texto contra `resultados/` não encontrou divergência que pedisse correção. Detalhe em `QA_v3.7.1/CHANGELOG_v3.7.1.md`.

### Monografia v3.7 (acabamento)

Versão só de redação e conferência, sem experimento novo. Corrige o F1-macro global da Sleep-EDF-78 no texto (0,752 / 0,690 / 0,705, distintos das médias por sujeito 0,709 / 0,630 / 0,661), distingue N1 e N3 nas duas bases, o contexto implícito do filtro FIR de fase zero (até 5,5 s de cada lado, no registro contínuo), as regras `max_features="sqrt"` e `gamma="scale"`, e os ajustes menores da terceira auditoria (legenda da Figura 1, espaçamento dos bins vs. resolução efetiva, logits e softmax da perda, simetria do Wilcoxon, famílias do Holm). Scripts: `codigo/confere_matrizes_confusao.py`, `codigo/confere_dois.py`. Detalhe em `QA_v3.7/CHANGELOG_v3.7.md`.

### Monografia v3.6 (lacunas, filtro FIR e métricas por sujeito)

Estes scripts também não retreinam os modelos.

12. `codigo/conta_lacunas.py` reconstrói a posição original das épocas a partir dos hipnogramas e conta as lacunas deixadas pelo descarte de movimento e de trechos sem pontuação. A saída é `resultados/v36/conta_lacunas.json`. Requer os registros em `dados/physionet-sleep-data/` e `mne`.
13. `codigo/sensibilidade_lacunas.py` marca as previsões da Sleep-EDF-20 cuja janela de ±14 atravessa alguma lacuna e recalcula as métricas sem elas. A saída é `resultados/v36/sensibilidade_lacunas.json`. Requer os mesmos registros, as previsões já publicadas e `mne`.
14. `codigo/resumo_metricas_por_sujeito.py` calcula média, desvio, mediana e quartis das métricas por sujeito. A saída é `resultados/v36/resumo_por_sujeito.json`.
15. `codigo/especificacao_filtro.py` documenta o filtro FIR realmente usado pelo MNE (`raw.filter(0.3, 35, fir_design="firwin")`). A saída é `resultados/v36/filtro_fir.json`.

## Resultados (métricas globais, calculadas sobre todas as previsões fora da dobra)

Tabelas copiadas dos arquivos `resultados/semana2/kaggle/tabela_comparativa_4_modelos.csv` e `resultados/sleepedf78/tabela_modelos_sleepedf78.csv`.

**Sleep-EDF-20 (5 dobras por sujeito)**

| Modelo | Acurácia | F1-macro | κ | F1 do N1 |
|---|---|---|---|---|
| RF (sem contexto) | 0,7827 | 0,6927 | 0,7026 | 0,2474 |
| RF + contexto ±2 | 0,8152 | 0,7274 | 0,7457 | 0,2847 |
| SVM RBF (sem contexto) | 0,7511 | 0,6945 | 0,6703 | 0,3241 |
| SVM RBF + contexto ±2 | 0,7904 | 0,7405 | 0,7210 | 0,4108 |
| CNN por época | 0,7334 | 0,6883 | 0,6519 | 0,3220 |
| CNN+LSTM (sequência de 15 épocas) | 0,8084 | 0,7648 | 0,7440 | 0,4373 |

**Sleep-EDF-78 (10 dobras por sujeito)**

| Modelo | Acurácia | F1-macro | κ | F1 do N1 |
|---|---|---|---|---|
| RF (sem contexto) | 0,7387 | 0,6497 | 0,6362 | 0,2431 |
| RF + contexto ±2 | 0,7749 | 0,6903 | 0,6849 | 0,3075 |
| SVM RBF (sem contexto) | 0,6950 | 0,6505 | 0,5984 | 0,3574 |
| SVM RBF + contexto ±2 | 0,7499 | 0,7052 | 0,6679 | 0,4270 |
| SVM linear (sem contexto) | 0,7045 | 0,6170 | 0,5939 | 0,2306 |
| SVM linear + contexto ±2 | 0,7475 | 0,6714 | 0,6539 | 0,3215 |
| CNN (semente 42) | 0,7072 | 0,6652 | 0,6187 | 0,4163 |
| CNN+LSTM (semente 42) | 0,7945 | 0,7522 | 0,7258 | 0,5162 |

Com três sementes (42, 43 e 44), a CNN+LSTM na Sleep-EDF-78 teve acurácia de 0,7965 ± 0,0018, F1-macro de 0,7519 ± 0,0004, κ de 0,7278 ± 0,0017 e F1 do N1 de 0,5146 ± 0,0019 (média ± desvio entre as sementes). Os testes estatísticos completos estão em `resultados/sleepedf78/estatistica_sleepedf78.json` e `resultados/estatistica/teste_estatistico.json`, e as tabelas em `resultados/sleepedf78/tabela_final_sleepedf78.md`.

Em ambas as bases, a CNN+LSTM teve o melhor F1-macro e o melhor F1 do N1. O Random Forest com contexto ficou próximo em acurácia e continuou melhor em N2 e N3. Detalhes, limitações e a discussão estão na monografia.

## Previsões incluídas e como reproduzir a estatística

As previsões fora da dobra estão versionadas em `resultados/`:
`resultados/sleepedf78/classicos/pred_*.npz` (modelos clássicos, 195.462 épocas), `resultados/sleepedf78/kaggle/seed*/**/predicoes_oof.npz` (CNN e CNN+LSTM, sementes 42, 43 e 44) e `resultados/estatistica/*.npz` (Sleep-EDF-20). Com elas, `python codigo/estat78.py` e `python codigo/estat78_sujeitos.py` rodam sem retreinar. `estat78.py` também lê `kaggle_dataset78/folds78.json` (versionado; é o arquivo gerado por `prep78.py`, com as dobras fixas por sujeito). Os pesos das redes e os dados da Sleep-EDF não estão aqui.

## Análise de sensibilidade ao tamanho do contexto (±7 épocas)

`codigo/sens_contexto.py BASE 7 MODELO...` refaz RF e SVMs com ±7 épocas de contexto (285 características) e `codigo/sens_bootstrap.py BASE` calcula a diferença para a CNN+LSTM com bootstrap por sujeito. Resultados em `resultados/sensibilidade_contexto/`. Sleep-EDF-20: RF ±7 com acurácia 0,8171, F1-macro 0,7229 e F1 do N1 0,2519; SVM linear ±7 com 0,8085, 0,7486 e 0,4309; SVM RBF ±7 com 0,7979, 0,7475 e 0,4287. Sleep-EDF-78: RF ±7 com 0,7797, 0,6966 e 0,3206. Na Sleep-EDF-20, a diferença da CNN+LSTM para os dois SVMs com ±7 tem IC95% que inclui zero; para o RF, a vantagem em F1-macro e N1 se mantém. SVM RBF e SVM linear ±7 na Sleep-EDF-78 não foram executados (tempo de CPU).

## Estrutura

```
codigo/        scripts, notebooks e kernels do Kaggle
resultados/    tabelas, métricas, estatística e as previsões época a época em .npz (cerca de 26 MB no total)
               necessárias para rodar estat78.py, estat78_sujeitos.py e teste_estatistico.py sem retreinar
               (não há pesos de rede, checkpoints nem dados brutos)
figuras/       figuras da monografia geradas pelos scripts
```

## Licença

[MIT](LICENSE). Os dados da Sleep-EDF seguem a licença do PhysioNet; cite Kemp et al. (2000) e Goldberger et al. (2000) ao usá-los.
