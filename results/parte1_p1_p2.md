# Parte 1 — Problemas 1 e 2 (resultados)

Gerado automaticamente por `src/parte1/run_p1_p2.py` (R = 100 rodadas, máx. 1000 iterações, parada antecipada t = 100, semente da busca = 0, semente do experimento final = 2026).

## Decisões metodológicas

- **Parada antecipada (t = 100).** O algoritmo para se passar 100 iterações consecutivas sem melhoria (10% do orçamento de 1000 iterações). Com perturbações aleatórias, a probabilidade de gerar um candidato melhor perto de um ótimo local é pequena mas não nula; 100 tentativas seguidas sem sucesso são evidência forte de estagnação, e ainda sobra orçamento para o refinamento. A tabela de sensibilidade mostra que t ∈ {50, 100, 200} quase não muda o HC e o LRS (no P1 eles são limitados pelas 1000 iterações, não por t; no P2 a estagnação é no ótimo local); t maior beneficia principalmente o GRS e o HC com ε grande, que se aproximam de uma busca aleatória com orçamento completo.
- **Arredondamento para a moda.** Como x e f são contínuos, duas rodadas praticamente nunca produzem o mesmo valor exato. A moda é calculada sobre (x₁, x₂, f) arredondados com resolução proporcional ao domínio: **1 casa decimal no P1** (domínio de largura 200 → resolução de 0,05% da largura) e **2 casas decimais no P2** (largura 6–7 → ≈0,15%).
- **"Encontrar o ótimo".** Uma rodada *atinge o ótimo* se |f(x) − f*| ≤ 0,01. Para cada hiperparâmetro usamos dois critérios: (i) **critério da moda** — a moda das 100 rodadas coincide com o ótimo (definição literal do enunciado); (ii) **critério robusto** — critério da moda **e** pelo menos 50% das rodadas atingem o ótimo. O critério robusto evita escolher um valor cuja moda caiu no ótimo com frequência 2 ou 3 apenas por acaso. O hiperparâmetro do experimento final é o **menor que satisfaz o critério robusto**; a busca usa uma semente e o experimento final outra, para não ajustar o hiperparâmetro a uma sequência aleatória específica.
- O HC parte sempre do limite inferior do domínio; o LRS e o GRS partem de x₀ ~ U(domínio). Candidatos fora do domínio são recortados para o limite.

## Problema 1 — Esfera (minimização)

Domínio: x₁ ∈ [-100, 100], x₂ ∈ [-100, 100]. Ótimo de referência: x* = (0.0000, 0.0000), f* = 0.0000.

### Busca de ε — HC (semente 0)

| ε | moda x | moda f | freq. moda | média f | taxa de sucesso | crit. moda | crit. robusto |
|---|---|---|---|---|---|---|---|
| 0.1 | (-84.0, -84.1) | 14141.8 | 1 | 1.391e+04 | 0.00 | não | não |
| 0.15 | (-76.1, -76.2) | 11593.0 | 1 | 1.128e+04 | 0.00 | não | não |
| 0.2 | (-68.2, -68.2) | 9297.1 | 1 | 8926 | 0.00 | não | não |
| 0.25 | (-60.2, -60.3) | 7255.4 | 1 | 6850 | 0.00 | não | não |
| 0.3 | (-52.5, -52.1) | 5467.1 | 1 | 5050 | 0.00 | não | não |
| 0.35 | (-44.3, -44.4) | 3934.0 | 1 | 3528 | 0.00 | não | não |
| 0.4 | (-36.3, -36.5) | 2653.5 | 1 | 2282 | 0.00 | não | não |
| 0.45 | (-28.6, -28.4) | 1623.8 | 1 | 1311 | 0.00 | não | não |
| 0.5 | (-20.9, -20.3) | 845.9 | 1 | 615 | 0.00 | não | não |
| 0.55 | (-12.9, -12.4) | 319.8 | 1 | 193.2 | 0.01 | não | não |
| 0.6 | (0.0, 0.0) | 0.0 | 13 | 25.33 | 0.20 | sim | não |
| 0.65 | (0.0, 0.0) | 0.0 | 38 | 0.331 | 0.61 | sim | sim |
| 0.7 | (0.0, 0.0) | 0.0 | 50 | 0.005225 | 0.87 | sim | sim |
| 0.75 | (0.0, 0.0) | 0.0 | 40 | 0.005391 | 0.89 | sim | sim |
| 0.8 | (0.0, 0.0) | 0.0 | 51 | 0.005552 | 0.80 | sim | sim |
| 0.85 | (0.0, 0.0) | 0.0 | 52 | 0.004037 | 0.91 | sim | sim |
| 0.9 | (0.0, 0.0) | 0.0 | 33 | 0.005715 | 0.85 | sim | sim |
| 0.95 | (0.0, 0.0) | 0.0 | 43 | 0.007129 | 0.75 | sim | sim |
| 1 | (0.0, 0.0) | 0.0 | 37 | 0.006392 | 0.81 | sim | sim |

Menor ε (critério da moda): **0.6**; menor ε (critério robusto): **0.65**.

### Busca de σ — LRS (semente 0)

| σ | moda x | moda f | freq. moda | média f | taxa de sucesso | crit. moda | crit. robusto |
|---|---|---|---|---|---|---|---|
| 0.001 | (27.2, -45.7) | 2828.0 | 1 | 6564 | 0.00 | não | não |
| 0.002 | (26.9, -45.4) | 2786.1 | 1 | 6503 | 0.00 | não | não |
| 0.005 | (26.2, -44.5) | 2662.2 | 1 | 6322 | 0.00 | não | não |
| 0.01 | (25.0, -42.9) | 2462.0 | 1 | 6027 | 0.00 | não | não |
| 0.02 | (22.7, -39.6) | 2085.4 | 1 | 5462 | 0.00 | não | não |
| 0.03 | (20.4, -36.4) | 1740.3 | 1 | 4929 | 0.00 | não | não |
| 0.05 | (0.0, 0.0) | 0.0 | 2 | 3960 | 0.02 | sim | não |
| 0.1 | (0.0, 0.0) | 0.0 | 12 | 1964 | 0.13 | sim | não |
| 0.15 | (0.0, 0.0) | 0.0 | 26 | 772.7 | 0.26 | sim | não |
| 0.2 | (0.0, 0.0) | 0.0 | 45 | 293.4 | 0.46 | sim | não |
| 0.3 | (0.0, 0.0) | 0.0 | 83 | 4.857 | 0.94 | sim | sim |
| 0.4 | (0.0, 0.0) | 0.0 | 76 | 0.002205 | 0.99 | sim | sim |
| 0.5 | (0.0, 0.0) | 0.0 | 63 | 0.003128 | 0.96 | sim | sim |
| 0.6 | (0.0, 0.0) | 0.0 | 55 | 0.005295 | 0.87 | sim | sim |
| 0.7 | (0.0, 0.0) | 0.0 | 39 | 0.006582 | 0.76 | sim | sim |
| 0.8 | (0.0, 0.0) | 0.0 | 29 | 0.008594 | 0.69 | sim | sim |
| 0.9 | (0.0, 0.0) | 0.0 | 30 | 0.01023 | 0.63 | sim | sim |

Menor σ (critério da moda): **0.05**; menor σ (critério robusto): **0.3**.

### Experimento final (100 rodadas, semente 2026)

| Algoritmo | hiperparâmetro | moda x | moda f | freq. moda | média f | desvio f | melhor f | pior f | taxa de sucesso | iter. médias |
|---|---|---|---|---|---|---|---|---|---|---|
| HC | ε = 0.65 | (0.0, 0.0) | 0.0 | 28/100 | 0.498 | 3.827 | 5.674e-05 | 37.66 | 0.65 | 999 |
| LRS | σ = 0.3 | (0.0, 0.0) | 0.0 | 84/100 | 2.498 | 17.49 | 3.416e-05 | 143.6 | 0.96 | 788 |
| GRS | — | (-5.4, 11.7) | 165.1 | 1/100 | 85.04 | 104.1 | 0.6468 | 692.2 | 0.00 | 182 |

### Sensibilidade ao critério de parada t

| Algoritmo | t | média f | taxa de sucesso | iter. médias |
|---|---|---|---|---|
| HC (ε=0.65) | 50 | 0.4577 | 0.63 | 987 |
| HC (ε=0.65) | 100 | 0.498 | 0.65 | 999 |
| HC (ε=0.65) | 200 | 0.5577 | 0.63 | 1000 |
| LRS (σ=0.3) | 50 | 2.327 | 0.95 | 748 |
| LRS (σ=0.3) | 100 | 2.498 | 0.96 | 788 |
| LRS (σ=0.3) | 200 | 0.2237 | 0.99 | 911 |
| GRS | 50 | 168.5 | 0.00 | 92 |
| GRS | 100 | 85.04 | 0.00 | 182 |
| GRS | 200 | 40.43 | 0.00 | 337 |

Figuras: `figures/p1_superficie.png`, `figures/p1_solucoes.png`, `figures/p1_convergencia.png`, `figures/p1_busca_hp.png`.

## Problema 2 — Duas gaussianas (maximização)

Domínio: x₁ ∈ [-2, 4], x₂ ∈ [-2, 5]. Ótimo de referência: x* = (1.6974, 1.6974), f* = 2.0031.

### Busca de ε — HC (semente 0)

| ε | moda x | moda f | freq. moda | média f | taxa de sucesso | crit. moda | crit. robusto |
|---|---|---|---|---|---|---|---|
| 0.1 | (0.01, 0.01) | 1.01 | 30 | 1.006 | 0.00 | não | não |
| 0.2 | (0.02, 0.02) | 1.01 | 11 | 1.006 | 0.00 | não | não |
| 0.3 | (0.00, 0.02) | 1.01 | 10 | 1.006 | 0.00 | não | não |
| 0.4 | (0.03, -0.01) | 1.01 | 4 | 1.005 | 0.00 | não | não |
| 0.5 | (-0.01, 0.01) | 1.01 | 4 | 1.005 | 0.00 | não | não |
| 0.6 | (0.02, 0.04) | 1.01 | 4 | 1.014 | 0.00 | não | não |
| 0.7 | (-0.01, -0.03) | 1.00 | 4 | 1.003 | 0.00 | não | não |
| 0.8 | (0.00, 0.00) | 1.01 | 3 | 1.011 | 0.00 | não | não |
| 0.9 | (0.03, -0.06) | 1.00 | 3 | 1.04 | 0.04 | não | não |
| 1 | (0.01, 0.03) | 1.01 | 2 | 1.147 | 0.06 | não | não |
| 1.5 | (1.66, 1.67) | 2.00 | 2 | 1.961 | 0.23 | sim | não |
| 2 | (1.76, 1.67) | 1.99 | 2 | 1.943 | 0.13 | não | não |
| 2.5 | (1.80, 1.83) | 1.95 | 2 | 1.919 | 0.12 | não | não |
| 3 | (1.69, 1.66) | 2.00 | 2 | 1.886 | 0.14 | sim | não |
| 3.5 | (2.08, 1.17) | 1.31 | 1 | 1.814 | 0.05 | não | não |
| 4 | (1.65, 1.79) | 1.98 | 2 | 1.799 | 0.04 | não | não |
| 5 | (2.50, 1.38) | 0.95 | 1 | 1.73 | 0.05 | não | não |

Menor ε (critério da moda): **1.5**; menor ε (critério robusto): **None**.

### Busca de σ — LRS (semente 0)

| σ | moda x | moda f | freq. moda | média f | taxa de sucesso | crit. moda | crit. robusto |
|---|---|---|---|---|---|---|---|
| 0.001 | (1.70, 1.70) | 2.00 | 2 | 0.4026 | 0.03 | sim | não |
| 0.002 | (0.01, 0.01) | 1.01 | 9 | 0.6708 | 0.05 | não | não |
| 0.005 | (1.70, 1.70) | 2.00 | 36 | 1.304 | 0.36 | sim | não |
| 0.01 | (1.70, 1.70) | 2.00 | 56 | 1.619 | 0.60 | sim | sim |
| 0.02 | (1.70, 1.70) | 2.00 | 69 | 1.774 | 0.77 | sim | sim |
| 0.03 | (1.70, 1.70) | 2.00 | 44 | 1.644 | 0.64 | sim | sim |
| 0.05 | (1.70, 1.70) | 2.00 | 25 | 1.624 | 0.62 | sim | sim |
| 0.1 | (1.70, 1.70) | 2.00 | 13 | 1.604 | 0.60 | sim | sim |
| 0.15 | (1.70, 1.70) | 2.00 | 6 | 1.644 | 0.64 | sim | sim |
| 0.2 | (0.02, 0.01) | 1.01 | 6 | 1.604 | 0.60 | não | não |
| 0.3 | (1.69, 1.70) | 2.00 | 4 | 1.702 | 0.69 | sim | sim |
| 0.4 | (1.68, 1.71) | 2.00 | 4 | 1.721 | 0.66 | sim | sim |
| 0.5 | (-0.01, 0.03) | 1.01 | 3 | 1.609 | 0.53 | não | não |
| 0.6 | (1.64, 1.71) | 2.00 | 3 | 1.796 | 0.52 | sim | sim |
| 0.7 | (1.76, 1.67) | 1.99 | 2 | 1.87 | 0.42 | não | não |
| 0.8 | (1.72, 1.68) | 2.00 | 2 | 1.924 | 0.35 | sim | não |
| 0.9 | (1.72, 1.80) | 1.98 | 2 | 1.962 | 0.35 | não | não |

Menor σ (critério da moda): **0.001**; menor σ (critério robusto): **0.01**.

### Experimento final (100 rodadas, semente 2026)

| Algoritmo | hiperparâmetro | moda x | moda f | freq. moda | média f | desvio f | melhor f | pior f | taxa de sucesso | iter. médias |
|---|---|---|---|---|---|---|---|---|---|---|
| HC | ε = 0.1 | (0.01, 0.01) | 1.01 | 36/100 | 1.006 | 8.613e-05 | 1.006 | 1.006 | 0.00 | 299 |
| HC | ε = 1.5 | (1.73, 1.64) | 1.99 | 2/100 | 1.97 | 0.03168 | 2.002 | 1.866 | 0.23 | 212 |
| LRS | σ = 0.01 | (1.70, 1.70) | 2.00 | 52/100 | 1.59 | 0.4899 | 2.003 | 1.006 | 0.55 | 688 |
| GRS | — | (1.84, 1.76) | 1.96 | 2/100 | 1.828 | 0.1715 | 2.002 | 1.146 | 0.05 | 179 |

### Sensibilidade ao critério de parada t

| Algoritmo | t | média f | taxa de sucesso | iter. médias |
|---|---|---|---|---|
| HC (ε=0.1) | 50 | 1.006 | 0.00 | 212 |
| HC (ε=0.1) | 100 | 1.006 | 0.00 | 299 |
| HC (ε=0.1) | 200 | 1.006 | 0.00 | 486 |
| HC (ε=1.5) | 50 | 1.908 | 0.15 | 112 |
| HC (ε=1.5) | 100 | 1.97 | 0.23 | 212 |
| HC (ε=1.5) | 200 | 1.987 | 0.51 | 386 |
| LRS (σ=0.01) | 50 | 1.589 | 0.56 | 575 |
| LRS (σ=0.01) | 100 | 1.59 | 0.55 | 688 |
| LRS (σ=0.01) | 200 | 1.644 | 0.63 | 829 |
| GRS | 50 | 1.647 | 0.04 | 86 |
| GRS | 100 | 1.828 | 0.05 | 179 |
| GRS | 200 | 1.913 | 0.15 | 361 |

Figuras: `figures/p2_superficie.png`, `figures/p2_solucoes.png`, `figures/p2_convergencia.png`, `figures/p2_busca_hp.png`.

## Análise

**Problema 1 (esfera).** A função é convexa e unimodal, logo não há ótimo local que prenda os
métodos locais: a única dificuldade é a *distância* a percorrer. O HC parte de (−100, −100), a
≈141 unidades do ótimo, e a cada iteração anda no máximo ε em cada coordenada; com ε ≤ 0,55 as
1000 iterações simplesmente não bastam para chegar à origem (com ε = 0,1 a moda fica em
≈(−84, −84)). O menor ε cuja moda coincide com o ótimo é **0,6**, mas só 20% das rodadas chegam
lá; adotamos **ε = 0,65**, o menor que também leva a maioria das rodadas (≥ 50%) ao ótimo. No
experimento final o HC (ε = 0,65) tem moda (0,0; 0,0) com f = 0,0 em 28/100 rodadas e 65% de
sucesso; as rodadas restantes esgotaram o orçamento (≈999 iterações em média) ainda a caminho da
origem. O LRS, por partir de um ponto uniforme (em média mais próximo do ótimo), precisa de passos
menores: o critério da moda é satisfeito já com σ = 0,05, mas de forma frágil (moda com frequência
2); o menor σ robusto é **σ = 0,3**, com moda (0,0; 0,0) em 84/100 rodadas e 96% de sucesso. O GRS
não explora a vizinhança da melhor solução: com 1000 amostras uniformes em [−100, 100]² a chance de
cair a menos de 0,1 da origem é desprezível, por isso nenhuma rodada atinge o ótimo (melhor f ≈ 0,65,
média ≈ 85) e a "moda" tem frequência 1 — as soluções não se repetem, o que mostra que a moda não
é uma estatística informativa para o GRS neste problema. Conclusão: LRS > HC ≫ GRS em precisão e
confiabilidade.

**Problema 2 (duas gaussianas).** A função é bimodal: um máximo local em ≈(0, 0), com f ≈ 1,006,
e o máximo global em ≈(1,70; 1,70), com f* ≈ 2,003, separados por um vale. O HC parte de
(−2, −2), que está na bacia de atração do máximo local; com ε pequeno ele sobe até (0,0; 0,0) e
fica preso ali (ε = 0,1: moda (0,01; 0,01), f = 1,01, 36/100, **0% de sucesso**). Para sair da
bacia, o passo precisa ser comparável à distância entre os picos (≈2,4): só com ε ≥ 0,9 algumas
rodadas chegam ao máximo global, mas aí o HC passa a se comportar como uma busca aleatória grosseira,
com baixa precisão final, e a taxa de sucesso não passa de 23%. **Nenhum ε da grade (0,1 a 5,0)
satisfaz o critério robusto**; os ε que puseram a moda no ótimo na busca (1,5 e 3,0) o fizeram com
frequência 2, por acaso, e isso não se repetiu com a semente final (ε = 1,5: moda f = 1,99). Concluímos honestamente que o HC,
com o ponto inicial fixo no limite inferior, **não encontra de forma confiável o ótimo global do
P2**: o resultado é determinado pelo ponto de partida, que está na bacia do ótimo local. O LRS
começa em x₀ uniforme; as rodadas que começam na bacia do pico global convergem para ele e as que
começam na bacia do pico local ficam presas (σ pequeno não permite atravessar o vale). Por isso a
taxa de sucesso fica em ≈52–77% para 0,01 ≤ σ ≤ 0,6, limitada pela fração do domínio que pertence à
bacia do pico global; com σ < 0,01 os passos são curtos demais para chegar ao pico em 1000
iterações, e com σ ≥ 0,7 alguns saltos atravessam o vale (a média de f sobe) mas a precisão final
cai (a taxa de sucesso desce para ≈35–42%). O menor σ robusto é **σ = 0,01** (σ = 0,001 e 0,005
põem a moda no ótimo, mas com 3% e 36% de sucesso):
moda (1,70; 1,70), f = 2,00, em 52/100 rodadas (55% de sucesso, média f = 1,59, desvio 0,49 —
desvio alto por ser uma mistura das duas bacias). O GRS é o único que nunca fica preso no máximo
local (pior f = 1,15, acima do valor do pico local; média 1,83), mas sua precisão é limitada: só 5% das
rodadas ficam a 0,01 de f*, e a moda (1,84; 1,76) tem frequência 2. Conclusão: para o P2 o LRS
fornece a moda correta; o GRS dá a melhor média, mas sem precisão; o HC fica preso no ótimo local.

**Observação sobre a moda.** Em problemas contínuos a moda depende do arredondamento adotado. Por
isso reportamos, junto com ela, a frequência da moda, a taxa de sucesso e média/desvio/melhor/pior
de f: uma moda com frequência 1 ou 2 (GRS, HC com ε grande) indica soluções dispersas e não deve ser
lida como "o algoritmo encontrou aquele ponto".
