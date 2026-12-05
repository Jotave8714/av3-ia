# Parte 1 - Problemas 3 (Ackley) e 4 (Rastrigin 2D)

Gerado por `src/parte1/run_p3_p4.py` (sementes fixas, reprodutível).

## Configuração e justificativas

- Iterações máximas: **1000**; rodadas por algoritmo: **100**.
- Parada antecipada: **t = 300** iterações consecutivas sem melhoria. Nas duas funções a busca aleatória perto do ótimo raramente melhora (a região de melhoria é pequena em relação à vizinhança amostrada), então t = 100 interrompia as rodadas cedo demais e piorava a média de f (ver tabela de sensibilidade abaixo). t = 300 (30% do orçamento) dá chance de refinar a solução sem desperdiçar o orçamento quando o algoritmo já estagnou num mínimo local.
- **Moda**: calculada sobre x arredondado em **1 casa decimal**. Os mínimos locais de Ackley e Rastrigin ficam praticamente numa grade de inteiros (espaçamento 1), logo 0,1 distingue bacias de atração diferentes e, ao mesmo tempo, absorve o erro residual estocástico (~1e-2) que faz soluções 'iguais' diferirem na 3ª casa. Com 3 casas a moda vira praticamente aleatória (frequência 1, ver coluna 'moda 3 casas'). Reportamos f(moda x) e, para não esconder a dispersão, média, desvio-padrão, melhor e pior f das 100 rodadas.
- **Critério de 'encontrou o ótimo'**: moda de x (1 casa) = (0,0), onde f* = 0 nas duas funções.
- Hill Climbing parte do limite inferior do domínio, vizinhança y ~ U(x - eps, x + eps) (|x_best - y| <= eps). eps varrido de 0,10 a 1,50 (passo 0,05) e 2,0; 3,0.
- LRS: x0 ~ U(domínio), y = x_best + N(0, sigma); sigma varrido de 0,05 a 0,95 (passo 0,05) e 0,99.
- GRS: candidatos uniformes no domínio (sem hiperparâmetro).
- Robustez: o hiperparâmetro escolhido foi re-executado com 5 sementes extras [11, 22, 33, 44, 55]; reportamos em quantas a moda também caiu em (0,0).

## Problema 3 - Ackley (minimização, domínio [-8.0, 8.0]²)

### Busca de eps (HC)

| eps | moda x (1 casa) | freq. | f média | ótimo? |
|---|---|---|---|---|
| 0.10 | (-8.0, -8.0) | 100 | 15.9596 | não |
| 0.15 | (-8.0, -8.0) | 100 | 15.9600 | não |
| 0.20 | (-8.0, -8.0) | 100 | 15.9603 | não |
| 0.25 | (-8.0, -8.0) | 100 | 15.9604 | não |
| 0.30 | (-8.0, -8.0) | 100 | 15.9604 | não |
| 0.35 | (-8.0, -8.0) | 100 | 15.9604 | não |
| 0.40 | (-8.0, -8.0) | 100 | 15.9605 | não |
| 0.45 | (-8.0, -8.0) | 100 | 15.9605 | não |
| 0.50 | (-8.0, -8.0) | 100 | 15.9605 | não |
| 0.55 | (-8.0, -8.0) | 100 | 15.9606 | não |
| 0.60 | (-8.0, -8.0) | 100 | 15.9606 | não |
| 0.65 | (-8.0, -8.0) | 100 | 15.9606 | não |
| 0.70 | (-8.0, -8.0) | 100 | 15.9606 | não |
| 0.75 | (-8.0, -8.0) | 100 | 15.9607 | não |
| 0.80 | (-8.0, -8.0) | 100 | 15.9607 | não |
| 0.85 | (-8.0, -8.0) | 100 | 15.9607 | não |
| 0.90 | (0.0, 0.0) | 59 | 1.4748 | sim |
| 0.95 | (0.0, 0.0) | 71 | 0.1793 | sim |
| 1.00 | (0.0, 0.0) | 67 | 0.2037 | sim |
| 1.05 | (0.0, 0.0) | 67 | 0.2066 | sim |
| 1.10 | (0.0, 0.0) | 59 | 0.2322 | sim |
| 1.15 | (0.0, 0.0) | 55 | 0.2940 | sim |
| 1.20 | (0.0, 0.0) | 63 | 0.2195 | sim |
| 1.25 | (0.0, 0.0) | 51 | 0.2981 | sim |
| 1.30 | (0.0, 0.0) | 57 | 0.2614 | sim |
| 1.35 | (0.0, 0.0) | 42 | 0.3274 | sim |
| 1.40 | (0.0, 0.0) | 45 | 0.3109 | sim |
| 1.45 | (0.0, 0.0) | 49 | 0.3073 | sim |
| 1.50 | (0.0, 0.0) | 44 | 0.3043 | sim |
| 2.00 | (0.0, 0.0) | 23 | 0.5168 | sim |
| 3.00 | (0.0, 0.0) | 15 | 0.8416 | sim |

**Menor eps que encontra o ótimo: 0.9** (robustez: 5/5 sementes extras com moda em (0,0)).

### Busca de sigma (LRS)

| sigma | moda x (1 casa) | freq. | f média | ótimo? |
|---|---|---|---|---|
| 0.05 | (1.0, 6.0) | 3 | 10.4990 | não |
| 0.10 | (5.0, -4.0) | 3 | 10.8566 | não |
| 0.15 | (-1.0, 7.0) | 4 | 11.6169 | não |
| 0.20 | (6.0, -3.0) | 4 | 10.9106 | não |
| 0.25 | (0.0, 0.0) | 10 | 9.9975 | sim |
| 0.30 | (0.0, 0.0) | 43 | 6.4633 | sim |
| 0.35 | (0.0, 0.0) | 77 | 2.1466 | sim |
| 0.40 | (0.0, 0.0) | 96 | 0.2220 | sim |
| 0.45 | (0.0, 0.0) | 98 | 0.0898 | sim |
| 0.50 | (0.0, 0.0) | 91 | 0.1176 | sim |
| 0.55 | (0.0, 0.0) | 92 | 0.1144 | sim |
| 0.60 | (0.0, 0.0) | 91 | 0.1232 | sim |
| 0.65 | (0.0, 0.0) | 88 | 0.1381 | sim |
| 0.70 | (0.0, 0.0) | 78 | 0.1705 | sim |
| 0.75 | (0.0, 0.0) | 81 | 0.1554 | sim |
| 0.80 | (0.0, 0.0) | 73 | 0.1808 | sim |
| 0.85 | (0.0, 0.0) | 66 | 0.2147 | sim |
| 0.90 | (0.0, 0.0) | 61 | 0.2321 | sim |
| 0.95 | (0.0, 0.0) | 56 | 0.2717 | sim |
| 0.99 | (0.0, 0.0) | 50 | 0.2741 | sim |

**Menor sigma que encontra o ótimo: 0.25** (robustez: 5/5 sementes extras com moda em (0,0)).

### Sensibilidade ao t da parada antecipada (hiperparâmetros finais)

| t | HC f média | HC freq. moda | LRS f média | LRS freq. moda | GRS f média |
|---|---|---|---|---|---|
| 100 | 9.8318 | 18 | 10.8662 | 3 | 3.0960 |
| 200 | 2.4377 | 54 | 9.7169 | 14 | 2.6713 |
| 300 | 1.4748 | 59 | 9.9975 | 10 | 2.3685 |

### Resultado final (100 rodadas, moda)

| Algoritmo | Hiperparâmetro | moda x (1 casa) | f(moda x) | freq. da moda | f média classe modal | f média | f desvio | f melhor | f pior | moda 3 casas (freq.) |
|---|---|---|---|---|---|---|---|---|---|---|
| HC | eps=0.9 | (0.0, 0.0) | 0.0000 | 59/100 | 0.1311 | 1.4748 | 3.7948 | 0.0364 | 15.5648 | (0.007, 0.039) (1) |
| LRS | sigma=0.25 | (0.0, 0.0) | 0.0000 | 10/100 | 0.0626 | 9.9975 | 4.2302 | 0.0245 | 15.1337 | (-4.980, 1.992) (1) |
| GRS | - | (0.3, 0.1) | 2.3090 | 5/100 | 2.2974 | 2.3685 | 0.8295 | 0.3853 | 3.9903 | (-0.236, 0.096) (1) |
| HC (recomendado) | eps=0.95 | (0.0, 0.0) | 0.0000 | 71/100 | 0.1173 | 0.1793 | 0.1206 | 0.0024 | 0.5592 | (-0.064, -0.009) (1) |
| LRS (recomendado) | sigma=0.45 | (0.0, 0.0) | 0.0000 | 98/100 | 0.0861 | 0.0898 | 0.0574 | 0.0009 | 0.2775 | (0.019, 0.015) (2) |

As linhas '(recomendado)' usam o eps/sigma da grade com menor f média entre os que acertam o ótimo; as três primeiras linhas usam o **menor** eps/sigma, como pede o enunciado.

Figuras: `figures/p3_superficie.png`, `figures/p3_solucoes.png`, `figures/p3_convergencia.png`, `figures/p3_busca_hp.png`.

### Análise

A função Ackley é altamente multimodal: possui um mínimo local aproximadamente em cada ponto de coordenadas inteiras do domínio, e apenas (0,0) é o mínimo global (f* = 0). O Hill Climbing, que obrigatoriamente parte do canto inferior (-8.00, -8.00), fica preso no mínimo local mais próximo do ponto inicial para vizinhanças pequenas: com eps <= 0.85 a moda das 100 rodadas permanece no mínimo local junto ao canto (-8.0, -8.0) (f ~ 15.96), pois nenhum vizinho a distância <= eps é melhor que a bacia atual. Somente quando eps alcança **0.9** - da ordem do espaçamento entre mínimos locais (1,0) - a vizinhança passa a 'saltar' para bacias vizinhas melhores, e o HC consegue descer em direção a (0,0). Ou seja, o HC encontra o ótimo neste problema, mas apenas porque eps é grande o suficiente para atravessar as barreiras entre mínimos locais; com o eps mínimo, a moda (0,0) aparece em 59/100 rodadas e f média = 1.4748 (desvio 3.7948, pior 15.5648), mostrando que parte das rodadas ainda termina em mínimos locais. Esse eps está no limiar de transição (robustez: moda em (0,0) em 5/5 sementes extras); o eps de menor f média na grade (eps=0.95) dá moda (0,0) em 71/100 rodadas e f média 0.1793.

O LRS, por iniciar em ponto aleatório e usar perturbação gaussiana (cauda ilimitada), escapa de mínimos locais mais facilmente; o menor sigma que leva a moda a (0,0) é **0.25**. Para sigma menores a perturbação raramente ultrapassa a bacia de atração inicial, e cada rodada termina num mínimo local diferente (moda com frequência muito baixa, f média alta). No sigma escolhido, 10/100 rodadas caem na bacia de (0,0) (moda por maioria relativa: as demais se espalham por vários mínimos locais), f média = 9.9975; com sigma=0.45 (menor f média) a frequência sobe para 98/100 e a f média cai para 0.0898. O GRS, que não usa informação local, chega a regiões próximas do ótimo (melhor f = 0.3853), mas não refina a solução: suas soluções se espalham ao redor de (0,0) sem se concentrar em nenhum ponto, e a moda tem frequência de apenas 5/100 em (0.3, 0.1), que não é o ótimo. Com os hiperparâmetros mínimos, a ordem por f média é HC < GRS < LRS; com os recomendados, HC e LRS superam claramente o GRS (0.1793 e 0.0898 vs 2.3685). Em resumo: em funções multimodais, a escala da perturbação (eps/sigma) em relação à distância entre mínimos locais é o fator decisivo, e o ponto inicial fixo no limite inferior penaliza o HC.

## Problema 4 - Rastrigin 2D (minimização, domínio [-5.12, 5.12]²)

### Busca de eps (HC)

| eps | moda x (1 casa) | freq. | f média | ótimo? |
|---|---|---|---|---|
| 0.10 | (-5.0, -5.0) | 100 | 49.7531 | não |
| 0.15 | (-5.0, -5.0) | 100 | 49.7571 | não |
| 0.20 | (-5.0, -5.0) | 100 | 49.7685 | não |
| 0.25 | (-5.0, -5.0) | 99 | 49.7788 | não |
| 0.30 | (-5.0, -5.0) | 97 | 49.7884 | não |
| 0.35 | (-5.0, -5.0) | 96 | 49.8117 | não |
| 0.40 | (-5.0, -5.0) | 81 | 49.8330 | não |
| 0.45 | (-5.0, -5.0) | 86 | 49.8770 | não |
| 0.50 | (-5.0, -5.0) | 87 | 49.8710 | não |
| 0.55 | (-5.0, -5.0) | 83 | 49.9170 | não |
| 0.60 | (-5.0, -5.0) | 76 | 49.7354 | não |
| 0.65 | (-5.0, -5.0) | 67 | 48.9961 | não |
| 0.70 | (-5.0, -5.0) | 60 | 47.0546 | não |
| 0.75 | (-5.0, -5.0) | 25 | 38.0482 | não |
| 0.80 | (-4.0, -3.0) | 13 | 23.6143 | não |
| 0.85 | (-2.0, -2.0) | 12 | 11.3003 | não |
| 0.90 | (-1.0, -1.0) | 17 | 4.7654 | não |
| 0.95 | (0.0, 0.0) | 25 | 1.9535 | sim |
| 1.00 | (0.0, 0.0) | 54 | 0.7389 | sim |
| 1.05 | (0.0, 0.0) | 64 | 0.5296 | sim |
| 1.10 | (0.0, 0.0) | 61 | 0.5755 | sim |
| 1.15 | (0.0, 0.0) | 58 | 0.5879 | sim |
| 1.20 | (0.0, 0.0) | 58 | 0.5574 | sim |
| 1.25 | (0.0, 0.0) | 55 | 0.6110 | sim |
| 1.30 | (0.0, 0.0) | 54 | 0.5975 | sim |
| 1.35 | (0.0, 0.0) | 43 | 0.6904 | sim |
| 1.40 | (0.0, 0.0) | 46 | 0.6922 | sim |
| 1.45 | (0.0, 0.0) | 40 | 0.7470 | sim |
| 1.50 | (0.0, 0.0) | 44 | 0.7401 | sim |
| 2.00 | (0.0, 0.0) | 26 | 1.0484 | sim |
| 3.00 | (0.0, 0.0) | 18 | 1.4015 | sim |

**Menor eps que encontra o ótimo: 0.95** (robustez: 3/5 sementes extras com moda em (0,0)).

### Busca de sigma (LRS)

| sigma | moda x (1 casa) | freq. | f média | ótimo? |
|---|---|---|---|---|
| 0.05 | (0.0, 3.0) | 5 | 18.0707 | não |
| 0.10 | (3.0, 4.0) | 6 | 17.9381 | não |
| 0.15 | (1.0, 3.0) | 6 | 18.5311 | não |
| 0.20 | (2.0, 3.0) | 3 | 17.3198 | não |
| 0.25 | (-3.0, 3.0) | 4 | 17.5674 | não |
| 0.30 | (0.0, 2.0) | 6 | 12.1616 | não |
| 0.35 | (-1.0, 1.0) | 7 | 6.1587 | não |
| 0.40 | (0.0, 0.0) | 18 | 3.1304 | sim |
| 0.45 | (0.0, 0.0) | 35 | 1.6073 | sim |
| 0.50 | (0.0, 0.0) | 42 | 1.1968 | sim |
| 0.55 | (0.0, 0.0) | 51 | 0.7646 | sim |
| 0.60 | (0.0, 0.0) | 56 | 0.6464 | sim |
| 0.65 | (0.0, 0.0) | 57 | 0.7018 | sim |
| 0.70 | (0.0, 0.0) | 53 | 0.6740 | sim |
| 0.75 | (0.0, 0.0) | 64 | 0.5754 | sim |
| 0.80 | (0.0, 0.0) | 47 | 0.7677 | sim |
| 0.85 | (0.0, 0.0) | 46 | 0.7547 | sim |
| 0.90 | (0.0, 0.0) | 51 | 0.8385 | sim |
| 0.95 | (0.0, 0.0) | 45 | 0.8045 | sim |
| 0.99 | (0.0, 0.0) | 44 | 0.7954 | sim |

**Menor sigma que encontra o ótimo: 0.4** (robustez: 5/5 sementes extras com moda em (0,0)).

### Sensibilidade ao t da parada antecipada (hiperparâmetros finais)

| t | HC f média | HC freq. moda | LRS f média | LRS freq. moda | GRS f média |
|---|---|---|---|---|---|
| 100 | 6.3858 | 6 | 8.2910 | 6 | 4.0058 |
| 200 | 2.9533 | 15 | 4.1827 | 10 | 2.8763 |
| 300 | 1.9535 | 25 | 3.1304 | 18 | 2.6250 |

### Resultado final (100 rodadas, moda)

| Algoritmo | Hiperparâmetro | moda x (1 casa) | f(moda x) | freq. da moda | f média classe modal | f média | f desvio | f melhor | f pior | moda 3 casas (freq.) |
|---|---|---|---|---|---|---|---|---|---|---|
| HC | eps=0.95 | (0.0, 0.0) | 0.0000 | 25/100 | 0.2178 | 1.9535 | 2.0733 | 0.0011 | 10.0192 | (-0.072, -1.003) (1) |
| LRS | sigma=0.4 | (0.0, 0.0) | 0.0000 | 18/100 | 0.1707 | 3.1304 | 3.4290 | 0.0023 | 18.3223 | (0.013, 0.978) (1) |
| GRS | - | (0.1, -1.0) | 2.9198 | 6/100 | 2.3101 | 2.6250 | 1.3546 | 0.2308 | 6.6229 | (0.034, -0.089) (1) |
| HC (recomendado) | eps=1.05 | (0.0, 0.0) | 0.0000 | 64/100 | 0.2394 | 0.5296 | 0.4373 | 0.0030 | 1.6393 | (-0.010, 0.010) (1) |
| LRS (recomendado) | sigma=0.75 | (0.0, 0.0) | 0.0000 | 64/100 | 0.2539 | 0.5754 | 0.5064 | 0.0024 | 2.2092 | (0.019, -0.017) (1) |

As linhas '(recomendado)' usam o eps/sigma da grade com menor f média entre os que acertam o ótimo; as três primeiras linhas usam o **menor** eps/sigma, como pede o enunciado.

Figuras: `figures/p4_superficie.png`, `figures/p4_solucoes.png`, `figures/p4_convergencia.png`, `figures/p4_busca_hp.png`.

### Análise

A função Rastrigin 2D é altamente multimodal: possui um mínimo local aproximadamente em cada ponto de coordenadas inteiras do domínio, e apenas (0,0) é o mínimo global (f* = 0). O Hill Climbing, que obrigatoriamente parte do canto inferior (-5.12, -5.12), fica preso no mínimo local mais próximo do ponto inicial para vizinhanças pequenas: com eps <= 0.75 a moda das 100 rodadas permanece no mínimo local junto ao canto (-5.0, -5.0) (f ~ 49.75), pois nenhum vizinho a distância <= eps é melhor que a bacia atual. Com eps um pouco maior (0.80, 0.85, 0.90) o HC já escapa do canto, mas para em mínimos locais intermediários ((-4.0, -3.0), (-2.0, -2.0), (-1.0, -1.0)). Somente quando eps alcança **0.95** - da ordem do espaçamento entre mínimos locais (1,0) - a vizinhança passa a 'saltar' para bacias vizinhas melhores, e o HC consegue descer em direção a (0,0). Ou seja, o HC encontra o ótimo neste problema, mas apenas porque eps é grande o suficiente para atravessar as barreiras entre mínimos locais; com o eps mínimo, a moda (0,0) aparece em 25/100 rodadas e f média = 1.9535 (desvio 2.0733, pior 10.0192), mostrando que parte das rodadas ainda termina em mínimos locais. Esse eps está no limiar de transição (robustez: moda em (0,0) em 3/5 sementes extras); o eps de menor f média na grade (eps=1.05) dá moda (0,0) em 64/100 rodadas e f média 0.5296.

O LRS, por iniciar em ponto aleatório e usar perturbação gaussiana (cauda ilimitada), escapa de mínimos locais mais facilmente; o menor sigma que leva a moda a (0,0) é **0.4**. Para sigma menores a perturbação raramente ultrapassa a bacia de atração inicial, e cada rodada termina num mínimo local diferente (moda com frequência muito baixa, f média alta). No sigma escolhido, 18/100 rodadas caem na bacia de (0,0) (moda por maioria relativa: as demais se espalham por vários mínimos locais), f média = 3.1304; com sigma=0.75 (menor f média) a frequência sobe para 64/100 e a f média cai para 0.5754. O GRS, que não usa informação local, chega a regiões próximas do ótimo (melhor f = 0.2308), mas não refina a solução: suas soluções se espalham ao redor de (0,0) sem se concentrar em nenhum ponto, e a moda tem frequência de apenas 6/100 em (0.1, -1.0), que não é o ótimo. Com os hiperparâmetros mínimos, a ordem por f média é HC < GRS < LRS; com os recomendados, HC e LRS superam claramente o GRS (0.5296 e 0.5754 vs 2.6250). Em resumo: em funções multimodais, a escala da perturbação (eps/sigma) em relação à distância entre mínimos locais é o fator decisivo, e o ponto inicial fixo no limite inferior penaliza o HC.
