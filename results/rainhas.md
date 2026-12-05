# Parte 2.1 — 8 rainhas com Têmpera Simulada (Simulated Annealing)

Código: `src/parte2/rainhas_sa.py` (execução: `.venv/bin/python -m src.parte2.rainhas_sa`, semente fixa `42`).
Dados brutos: `results/rainhas.json`. Figuras: `figures/rainhas_convergencia.png`,
`figures/rainhas_tabuleiro.png`, `figures/rainhas_92_progresso.png`.

## Representação

- Colunas numeradas da esquerda para a direita (1..8); linhas numeradas de forma decrescente de cima
  para baixo (linha 8 no topo, linha 1 na base).
- Uma rainha por coluna; o candidato é um vetor `x ∈ {1..8}^8`, em que o índice é a coluna e o valor
  é a linha. Espaço de estados: 8^8 = 16.777.216 candidatos.
- Exemplo do enunciado `x = [5 1 4 2 6 1 4 7]`: h(x) = 7 pares em ataque, logo f(x) = 21.

## Minimização ou maximização?

**É um problema de MAXIMIZAÇÃO.** A aptidão é f(x) = 28 − h(x), em que h(x) é o número de pares de
rainhas que se atacam (mesma linha ou mesma diagonal; mesma coluna é impossível pela representação).
Como existem C(8,2) = 28 pares, 0 ≤ h ≤ 28 e 0 ≤ f ≤ 28; o ótimo global é **f(x) = 28** (nenhum
ataque). Maximizar f equivale a minimizar h. No critério de aceitação de Metropolis isso se traduz em
aceitar sempre Δ = f(y) − f(x) ≥ 0 e aceitar uma piora (Δ < 0) com probabilidade exp(Δ/T).

## Decisões de projeto

| # | Item | Escolha | Justificativa |
|---|------|---------|---------------|
| 1 | Aptidão | `f(x) = 28 − h(x)`, recebe vetor de 8 componentes e devolve `float` | Conta os 28 pares (i<j): ataque se `x_i = x_j` ou `|x_i − x_j| = j − i`. |
| 2 | Temperatura inicial | **T0 = −Δ̄ / ln(0,8) ≈ 8,08** | Amostraram-se 2000 perturbações de estados aleatórios; a piora média foi Δ̄ ≈ 1,80. T0 foi escolhida para que, no início, uma piora típica seja aceita com probabilidade 0,8 (critério clássico de Kirkpatrick/Johnson): a busca começa praticamente livre (exploração) sem ser um passeio totalmente aleatório. |
| 3 | Escalonamento | Geométrico `T_{k+1} = α·T_k`, **α = 0,995** | Simples e com um único parâmetro. Com α = 0,995, T cai para 1% de T0 em ≈ 919 iterações (T ≈ 0,08, quando uma piora de 1 é aceita com prob. ≈ 4·10⁻⁶), deixando o restante do orçamento para refinamento quase guloso. α = 0,99 resfria rápido demais (mais "congelamentos" em ótimos locais com f = 27); α = 0,999 aumenta a taxa de sucesso, mas gasta mais iterações por solução (ver tabela de sensibilidade). |
| 4 | Perturbação | Sorteia **uma** coluna e move sua rainha para outra linha a no máximo **±k = 3** da atual (dentro de 1..8) | Acessa apenas uma porção controlada do espaço: no máximo 8·2k = 48 vizinhos (distância de Hamming 1, deslocamento ≤ 3) dentre 16,7 milhões de estados. Mantém a localidade exigida pelo SA (vizinho parecido com o atual, Δ pequeno). k = 1 e k = 2 são locais demais e geram muitos ótimos locais; k = 3 foi o menor k com taxa de sucesso razoável. |
| 5 | Parada | **5000 iterações** ou f = 28 (ótimo) | Parada antecipada assim que o ótimo é atingido; o limite de 5000 iterações cobre com folga o período de resfriamento (~900 it) e de refinamento. |

### Estudo de sensibilidade (200 rodadas por par, até 5000 iterações)

| α | k | taxa de sucesso | iterações médias/rodada | iterações por solução ótima |
|---|---|---|---|---|
| 0,990 | 1 | 0,050 | 4768 | 95359 |
| 0,990 | 2 | 0,340 | 3576 | 10518 |
| 0,990 | 3 | 0,675 | 2357 | 3492 |
| 0,990 | 7 | 0,990 | 875 | 884 |
| **0,995** | **3** | **0,725** | **2283** | **3149** |
| 0,995 | 1 | 0,120 | 4471 | 37257 |
| 0,995 | 2 | 0,390 | 3455 | 8858 |
| 0,995 | 7 | 0,945 | 1291 | 1366 |
| 0,999 | 1 | 0,405 | 4042 | 9980 |
| 0,999 | 2 | 0,650 | 3570 | 5492 |
| 0,999 | 3 | 0,805 | 3329 | 4135 |
| 0,999 | 7 | 0,995 | 3013 | 3028 |

Observações: para k = 3, α = 0,995 é o que dá o menor custo por solução. k = 7 equivale a "mover a
rainha para qualquer outra linha da sua coluna" (56 vizinhos); é ainda mais eficiente, mas abandona a
ideia de deslocamento limitado ±k sugerida no enunciado, por isso foi mantido apenas como referência.
A dificuldade com k pequeno vem dos ótimos locais com h = 1 (f = 27), dos quais só se sai com
movimentos "longos" de uma rainha.

## Resultado de uma rodada

Na rodada usada na figura de convergência, o SA atingiu f = 28 em **972 iterações**, com a solução
`x = [3 6 8 1 4 7 5 2]` (`figures/rainhas_tabuleiro.png`). Em `figures/rainhas_convergencia.png`
vê-se a fase quente (T alto, f oscilando entre 16 e 25), a transição (T ≈ 1–3) e a fase fria, em que
o SA só aceita melhoras e chega ao ótimo.

## Busca das 92 soluções e custo computacional

O SA foi repetido (sempre com o mesmo projeto, sementes encadeadas a partir de 42) até coletar as
92 soluções distintas.

| Medida | Valor |
|---|---|
| Rodadas do SA executadas | **876** |
| Rodadas bem-sucedidas (f = 28) | 612 (taxa p ≈ 0,699) |
| Rodadas sem sucesso (5000 it sem atingir 28) | 264 |
| Rodadas bem-sucedidas que repetiram solução já conhecida | **520** (85% dos sucessos) |
| Iterações totais do SA | 2.095.624 (≈ 2392 por rodada) |
| Avaliações de f | 2.096.500 |
| Tempo de parede (Python puro, Apple Silicon) | ≈ 12–16 s (15,8 s na última execução; ≈ 18 ms por rodada) |
| Frequência de cada solução entre os sucessos | mín. 1, máx. 14, média 6,65, desvio 3,48 |

**Discussão (coletor de cupons).** Se cada rodada bem-sucedida devolvesse uma das 92 soluções com
probabilidade uniforme, o número esperado de sucessos até ver todas seria 92·H₉₂ ≈ 92 × 5,10 ≈ **470**;
corrigindo pela taxa de sucesso, ≈ 470 / 0,699 ≈ **672 rodadas**. Foram necessárias 876 rodadas
(612 sucessos), cerca de 30% a mais. A diferença é coerente com a distribuição **não uniforme** do SA
sobre as soluções: o desvio padrão observado das frequências (3,48) é maior que o esperado sob
uniformidade (≈ √6,65 ≈ 2,58), e algumas soluções foram vistas apenas uma vez — a última a aparecer
(rodada 876) foi justamente uma dessas "raras", o que domina o custo da cauda. Em `figures/rainhas_92_progresso.png`
a curva observada fica abaixo da curva esperada sob uniformidade, com longos platôs após ~80 soluções.
Em resumo: 80 soluções aparecem em ~260 rodadas, mas as últimas 12 custam mais de 600 rodadas.

Para comparação, o espaço de estados tem 16,7 milhões de candidatos; o SA avaliou f cerca de 2,1
milhões de vezes no total (≈ 12,5% do espaço, com muitas repetições) para cobrir as 92 soluções —
para encontrar **uma** solução o custo médio é de apenas ≈ 3400 avaliações.

## Verificação independente

Apenas para conferência (não faz parte do método de otimização), as soluções foram enumeradas por
**backtracking** (`forca_bruta_backtracking()`): foram obtidas 92 soluções e o conjunto coincide
exatamente com o conjunto coletado pelo SA; todas têm f = 28.

## As 92 soluções

Vetor `x` (índice = coluna 1..8, valor = linha 1..8), rodada em que cada solução foi encontrada pela
primeira vez e quantas vezes ela foi encontrada.

| # | x | 1ª rodada | vezes encontrada |
|---|---|---|---|
| 1 | [1 5 8 6 3 7 2 4] | 365 | 2 |
| 2 | [1 6 8 3 7 4 2 5] | 57 | 5 |
| 3 | [1 7 4 6 8 2 5 3] | 193 | 3 |
| 4 | [1 7 5 8 2 4 6 3] | 124 | 6 |
| 5 | [2 4 6 8 3 1 7 5] | 18 | 9 |
| 6 | [2 5 7 1 3 8 6 4] | 60 | 8 |
| 7 | [2 5 7 4 1 8 6 3] | 202 | 4 |
| 8 | [2 6 1 7 4 8 3 5] | 112 | 5 |
| 9 | [2 6 8 3 1 4 7 5] | 135 | 6 |
| 10 | [2 7 3 6 8 5 1 4] | 876 | 1 |
| 11 | [2 7 5 8 1 4 6 3] | 15 | 7 |
| 12 | [2 8 6 1 3 5 7 4] | 495 | 3 |
| 13 | [3 1 7 5 8 2 4 6] | 85 | 3 |
| 14 | [3 5 2 8 1 7 4 6] | 62 | 3 |
| 15 | [3 5 2 8 6 4 7 1] | 483 | 2 |
| 16 | [3 5 7 1 4 2 8 6] | 130 | 11 |
| 17 | [3 5 8 4 1 7 2 6] | 65 | 9 |
| 18 | [3 6 2 5 8 1 7 4] | 37 | 4 |
| 19 | [3 6 2 7 1 4 8 5] | 183 | 9 |
| 20 | [3 6 2 7 5 1 8 4] | 41 | 10 |
| 21 | [3 6 4 1 8 5 7 2] | 31 | 6 |
| 22 | [3 6 4 2 8 5 7 1] | 258 | 5 |
| 23 | [3 6 8 1 4 7 5 2] | 765 | 1 |
| 24 | [3 6 8 1 5 7 2 4] | 68 | 13 |
| 25 | [3 6 8 2 4 1 7 5] | 120 | 12 |
| 26 | [3 7 2 8 5 1 4 6] | 510 | 4 |
| 27 | [3 7 2 8 6 4 1 5] | 9 | 8 |
| 28 | [3 8 4 7 1 6 2 5] | 121 | 5 |
| 29 | [4 1 5 8 2 7 3 6] | 107 | 7 |
| 30 | [4 1 5 8 6 3 7 2] | 679 | 1 |
| 31 | [4 2 5 8 6 1 3 7] | 50 | 4 |
| 32 | [4 2 7 3 6 8 1 5] | 100 | 5 |
| 33 | [4 2 7 3 6 8 5 1] | 10 | 8 |
| 34 | [4 2 7 5 1 8 6 3] | 201 | 14 |
| 35 | [4 2 8 5 7 1 3 6] | 116 | 11 |
| 36 | [4 2 8 6 1 3 5 7] | 61 | 8 |
| 37 | [4 6 1 5 2 8 3 7] | 16 | 3 |
| 38 | [4 6 8 2 7 1 3 5] | 156 | 4 |
| 39 | [4 6 8 3 1 7 5 2] | 115 | 3 |
| 40 | [4 7 1 8 5 2 6 3] | 20 | 10 |
| 41 | [4 7 3 8 2 5 1 6] | 323 | 10 |
| 42 | [4 7 5 2 6 1 3 8] | 125 | 3 |
| 43 | [4 7 5 3 1 6 8 2] | 234 | 7 |
| 44 | [4 8 1 3 6 2 7 5] | 6 | 9 |
| 45 | [4 8 1 5 7 2 6 3] | 63 | 10 |
| 46 | [4 8 5 3 1 7 2 6] | 32 | 8 |
| 47 | [5 1 4 6 8 2 7 3] | 154 | 7 |
| 48 | [5 1 8 4 2 7 3 6] | 84 | 8 |
| 49 | [5 1 8 6 3 7 2 4] | 253 | 2 |
| 50 | [5 2 4 6 8 3 1 7] | 22 | 5 |
| 51 | [5 2 4 7 3 8 6 1] | 151 | 3 |
| 52 | [5 2 6 1 7 4 8 3] | 119 | 14 |
| 53 | [5 2 8 1 4 7 3 6] | 12 | 9 |
| 54 | [5 3 1 6 8 2 4 7] | 123 | 8 |
| 55 | [5 3 1 7 2 8 6 4] | 148 | 6 |
| 56 | [5 3 8 4 7 1 6 2] | 249 | 8 |
| 57 | [5 7 1 3 8 6 4 2] | 17 | 5 |
| 58 | [5 7 1 4 2 8 6 3] | 83 | 12 |
| 59 | [5 7 2 4 8 1 3 6] | 30 | 10 |
| 60 | [5 7 2 6 3 1 4 8] | 232 | 4 |
| 61 | [5 7 2 6 3 1 8 4] | 11 | 8 |
| 62 | [5 7 4 1 3 8 6 2] | 25 | 3 |
| 63 | [5 8 4 1 3 6 2 7] | 13 | 3 |
| 64 | [5 8 4 1 7 2 6 3] | 82 | 10 |
| 65 | [6 1 5 2 8 3 7 4] | 182 | 6 |
| 66 | [6 2 7 1 3 5 8 4] | 117 | 6 |
| 67 | [6 2 7 1 4 8 5 3] | 5 | 10 |
| 68 | [6 3 1 7 5 8 2 4] | 47 | 12 |
| 69 | [6 3 1 8 4 2 7 5] | 28 | 11 |
| 70 | [6 3 1 8 5 2 4 7] | 24 | 9 |
| 71 | [6 3 5 7 1 4 2 8] | 157 | 3 |
| 72 | [6 3 5 8 1 4 2 7] | 99 | 8 |
| 73 | [6 3 7 2 4 8 1 5] | 2 | 14 |
| 74 | [6 3 7 2 8 5 1 4] | 55 | 13 |
| 75 | [6 3 7 4 1 8 2 5] | 3 | 7 |
| 76 | [6 4 1 5 8 2 7 3] | 51 | 8 |
| 77 | [6 4 2 8 5 7 1 3] | 38 | 11 |
| 78 | [6 4 7 1 3 5 2 8] | 396 | 1 |
| 79 | [6 4 7 1 8 2 5 3] | 228 | 7 |
| 80 | [6 8 2 4 1 7 5 3] | 70 | 13 |
| 81 | [7 1 3 8 6 4 2 5] | 7 | 8 |
| 82 | [7 2 4 1 8 5 3 6] | 19 | 9 |
| 83 | [7 2 6 3 1 4 8 5] | 845 | 1 |
| 84 | [7 3 1 6 8 5 2 4] | 244 | 4 |
| 85 | [7 3 8 2 5 1 6 4] | 46 | 9 |
| 86 | [7 4 2 5 8 1 3 6] | 425 | 4 |
| 87 | [7 4 2 8 6 1 3 5] | 111 | 7 |
| 88 | [7 5 3 1 6 8 2 4] | 29 | 4 |
| 89 | [8 2 4 1 7 5 3 6] | 89 | 7 |
| 90 | [8 2 5 3 1 7 4 6] | 263 | 1 |
| 91 | [8 3 1 6 2 5 7 4] | 103 | 4 |
| 92 | [8 4 1 3 6 2 7 5] | 687 | 1 |
