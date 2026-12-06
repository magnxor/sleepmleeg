# Nota da varredura de números (v3.7.1)

Nenhuma divergência no texto exigiu correção.

Os dois alertas do recálculo a partir das células já arredondadas da Tabela 12 (dp do κ 0,0017 vs. 0,001767… e média do F1 do N2 0,8020 vs. 0,802066…) desaparecem quando se usam a média e o desvio-padrão de `estatistica_sleepedf78.json` (`sementes_CNN+LSTM`): dp do κ = 0,001747… → 0,0017; média do F1 do N2 = 0,802034… → 0,8020.

Na Tabela 8, a LSTM da dobra 0 está como 15 (10). O CSV das curvas, com F1 a 3 casas, empata as passadas 8 e 10 em 0,705. Sem o log de precisão plena, o 10 não foi alterado.
