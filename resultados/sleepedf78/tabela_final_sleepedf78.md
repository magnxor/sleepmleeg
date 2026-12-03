# Sleep-EDF-78: tabela final

78 sujeitos, 153 noites, 195462 épocas; GroupKFold de 10 dobras por sujeito, semente 42.
Global = métricas sobre todas as previsões fora da dobra juntas. Dobras = média ± desvio-padrão (populacional, ddof=0) das 10 dobras.

## Métricas globais

| Modelo | Acurácia | F1-macro | Kappa | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |
|---|---|---|---|---|---|---|---|---|
| RF (sem contexto) | 0,7387 | 0,6497 | 0,6362 | 0,8511 | 0,2431 | 0,8109 | 0,7834 | 0,5599 |
| RF + contexto (±2 épocas) | 0,7749 | 0,6903 | 0,6849 | 0,8765 | 0,3075 | 0,8285 | 0,7946 | 0,6443 |
| SVM RBF (sem contexto) | 0,6950 | 0,6505 | 0,5984 | 0,8321 | 0,3574 | 0,7624 | 0,7323 | 0,5684 |
| SVM RBF + contexto (±2 épocas) | 0,7499 | 0,7052 | 0,6679 | 0,8742 | 0,4270 | 0,7941 | 0,7556 | 0,6750 |
| CNN (semente 42) | 0,7072 | 0,6652 | 0,6187 | 0,8698 | 0,4163 | 0,7288 | 0,6497 | 0,6614 |
| CNN+LSTM (semente 42) | 0,7945 | 0,7522 | 0,7258 | 0,9149 | 0,5162 | 0,7996 | 0,7077 | 0,8226 |

## Média ± desvio nas 10 dobras

| Modelo | Acurácia | F1-macro | Kappa | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |
|---|---|---|---|---|---|---|---|---|
| RF (sem contexto) | 0,7385 ± 0,0254 | 0,6484 ± 0,0257 | 0,6354 ± 0,0348 | 0,8510 ± 0,0177 | 0,2409 ± 0,0457 | 0,8102 ± 0,0284 | 0,7818 ± 0,0285 | 0,5579 ± 0,0431 |
| RF + contexto (±2 épocas) | 0,7747 ± 0,0261 | 0,6891 ± 0,0284 | 0,6839 ± 0,0365 | 0,8767 ± 0,0191 | 0,3066 ± 0,0524 | 0,8277 ± 0,0285 | 0,7924 ± 0,0273 | 0,6421 ± 0,0408 |
| SVM RBF (sem contexto) | 0,6950 ± 0,0338 | 0,6493 ± 0,0276 | 0,5978 ± 0,0410 | 0,8303 ± 0,0327 | 0,3570 ± 0,0351 | 0,7614 ± 0,0338 | 0,7316 ± 0,0398 | 0,5663 ± 0,0514 |
| SVM RBF + contexto (±2 épocas) | 0,7500 ± 0,0359 | 0,7047 ± 0,0297 | 0,6677 ± 0,0439 | 0,8723 ± 0,0359 | 0,4289 ± 0,0370 | 0,7929 ± 0,0362 | 0,7561 ± 0,0385 | 0,6736 ± 0,0438 |
| CNN (semente 42) | 0,7074 ± 0,0362 | 0,6655 ± 0,0315 | 0,6188 ± 0,0423 | 0,8677 ± 0,0429 | 0,4147 ± 0,0391 | 0,7279 ± 0,0425 | 0,6538 ± 0,0762 | 0,6635 ± 0,0505 |
| CNN+LSTM (semente 42) | 0,7946 ± 0,0301 | 0,7529 ± 0,0300 | 0,7258 ± 0,0372 | 0,9137 ± 0,0296 | 0,5168 ± 0,0402 | 0,7994 ± 0,0262 | 0,7110 ± 0,0682 | 0,8236 ± 0,0349 |

## Variação entre sementes (42, 43, 44), métricas globais, média ± desvio amostral (ddof=1)

| Rede | Acurácia | F1-macro | Kappa | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |
|---|---|---|---|---|---|---|---|---|
| CNN | 0,7121 ± 0,0052 | 0,6698 ± 0,0057 | 0,6245 ± 0,0062 | 0,8726 ± 0,0026 | 0,4163 ± 0,0068 | 0,7353 ± 0,0073 | 0,6561 ± 0,0098 | 0,6684 ± 0,0063 |
| CNN+LSTM | 0,7965 ± 0,0018 | 0,7519 ± 0,0004 | 0,7278 ± 0,0017 | 0,9162 ± 0,0012 | 0,5146 ± 0,0019 | 0,8020 ± 0,0034 | 0,7047 ± 0,0035 | 0,8221 ± 0,0048 |

## Estatística: CNN+LSTM (semente 42) contra cada referência

### contra RF + contexto (±2 épocas)

| Métrica | Dif. média nas dobras | Dobras em que a rede ganhou | Wilcoxon p (10 dobras) | t pareado p | Dif. bootstrap [IC95%] | Sujeitos em que a rede ganhou (de 78) |
|---|---|---|---|---|---|---|
| acuracia | +0,0199 | 8/10 | 0,0488 | 0,0411 | +0,0195 [+0,0050; +0,0344] | 48 (Wilcoxon 78 sujeitos p = 2,0e-02) |
| f1_macro | +0,0638 | 10/10 | 0,0020 | 0,0001 | +0,0620 [+0,0450; +0,0795] | 66 (Wilcoxon 78 sujeitos p = 9,4e-12) |
| kappa | +0,0419 | 9/10 | 0,0098 | 0,0036 | +0,0409 [+0,0220; +0,0607] | 55 (Wilcoxon 78 sujeitos p = 3,7e-05) |
| f1_N1 | +0,2103 | 10/10 | 0,0020 | 0,0000 | +0,2087 [+0,1795; +0,2387] | 75 (Wilcoxon 78 sujeitos p = 3,8e-14) |

### contra SVM RBF + contexto (±2 épocas)

| Métrica | Dif. média nas dobras | Dobras em que a rede ganhou | Wilcoxon p (10 dobras) | t pareado p | Dif. bootstrap [IC95%] | Sujeitos em que a rede ganhou (de 78) |
|---|---|---|---|---|---|---|
| acuracia | +0,0446 | 10/10 | 0,0020 | 0,0001 | +0,0446 [+0,0316; +0,0581] | 63 (Wilcoxon 78 sujeitos p = 5,2e-09) |
| f1_macro | +0,0482 | 10/10 | 0,0020 | 0,0001 | +0,0470 [+0,0332; +0,0612] | 63 (Wilcoxon 78 sujeitos p = 6,1e-10) |
| kappa | +0,0581 | 10/10 | 0,0020 | 0,0000 | +0,0579 [+0,0417; +0,0747] | 63 (Wilcoxon 78 sujeitos p = 6,5e-10) |
| f1_N1 | +0,0879 | 10/10 | 0,0020 | 0,0000 | +0,0892 [+0,0671; +0,1107] | 70 (Wilcoxon 78 sujeitos p = 2,3e-12) |

