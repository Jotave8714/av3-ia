# Parte 1 — Problemas 5 e 6 (HC, LRS, GRS)

Gerado por `src/parte1/run_p5_p6.py` (sementes fixas, reprodutível).

## Configuração experimental

- 100 rodadas por algoritmo/hiperparâmetro; máximo de 1000 iterações; semente base 0 (mesma semente para todos os valores de hiperparâmetro → números aleatórios comuns, comparação mais justa).
- **Parada antecipada t = 500** iterações consecutivas sem melhoria. Justificativa: nestes dois problemas multimodais o progresso acontece por *saltos raros* (HC com eps grande, LRS saindo de uma bacia, GRS acertando uma região melhor). Para a GRS, a chance de a próxima amostra ser um novo recorde após n amostras é ≈ 1/(n+1); com t = 100 a busca é interrompida cedo demais (ver tabela de sensibilidade). t = 500 (metade do orçamento) ainda encerra as rodadas que estagnaram (ex.: HC com eps pequeno preso em máximo local para em ~500 iterações) sem matar buscas que ainda progridem.
- **Moda**: as soluções x são arredondadas em **1 casa decimal** (células de 0,1 × 0,1) e a moda é a célula mais frequente. Justificativa: valores contínuos praticamente nunca se repetem; com 3 casas a moda vira uma solução isolada (freq. 1) escolhida arbitrariamente. Os máximos locais dos problemas 5 e 6 estão separados por ≥ 0,5 em cada coordenada (o período de sen(4πx) é 0,5), logo a resolução 0,1 agrupa as rodadas que convergiram para o *mesmo pico* e separa picos diferentes. O f da moda é reportado como a mediana de f das rodadas daquela célula.
- **Critério "encontra o ótimo"**: a moda é única (sem empate) e coincide com a célula do ótimo de referência. Para não eleger um acaso estatístico, o *menor* hiperparâmetro só é aceito se a moda também cair no ótimo em ≥ 3 de 5 repetições extras do experimento (sementes [1, 2, 3, 4, 5], 100 rodadas cada). Como critério complementar de precisão, informa-se a % de rodadas com |f − f*| ≤ 0,01.
- Varredura de hiperparâmetros: eps ∈ {0,1; 0,2; …; 1,0; 1,5; …; 5,0; 6; …; 20} (começando em 0,1; 20 = largura do domínio do P5) e sigma ∈ {0,01; 0,02; 0,05; 0,10; …; 0,95; 0,99} (0 < sigma < 1). Se nenhum valor encontra o ótimo, a tabela final usa o *melhor valor observado* (maior % de rodadas na célula do ótimo; desempate por f médio) e isso é sinalizado.

## Problema 5 — Cosseno + gaussiana (maximização, domínio [-10, 10]²)

### Ótimo de referência (não é um dos algoritmos avaliados)

Obtido por busca exaustiva em grade 4001x4001 + zoom 12x(201x201): **x\* = (0,0150; 1,0000), f(x\*) = 2,0004** (célula da moda: (0,0; 1,0)). A grade 801×801 detecta 6 máximos locais; os principais:

| # | x | f(x) |
|---|---|---|
| 1 | (0,015; 1,000) | 2,0004 |
| 2 | (-9,733; -10,000) | 1,4370 |
| 3 | (6,729; 10,000) | 0,9765 |
| 4 | (10,000; 10,000) | 0,5805 |
| 5 | (-3,910; -10,000) | 0,5316 |
| 6 | (1,813; 10,000) | 0,1596 |

### Busca do menor eps — HC

| eps | moda x | freq. | f (mediana na moda) | moda = ótimo? | % na célula do ótimo | % precisas (Δf ≤ 0,01) | f médio | iter. médias |
|---|---|---|---|---|---|---|---|---|
| 0,10 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 802 |
| 0,20 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 830 |
| 0,30 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 787 |
| 0,40 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 811 |
| 0,50 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 828 |
| 0,60 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 837 |
| 0,70 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 827 |
| 0,80 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 803 |
| 0,90 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 820 |
| 1,00 | (-9,7; -10,0) | 100 | 1,4370 | não | 0 | 0 | 1,4370 | 838 |
| 1,50 | (-9,7; -10,0) | 99 | 1,4370 | não | 0 | 0 | 1,4370 | 803 |
| 2,00 | (-9,7; -10,0) | 95 | 1,4370 | não | 0 | 0 | 1,4370 | 795 |
| 2,50 | (-9,7; -10,0) | 96 | 1,4370 | não | 0 | 0 | 1,4370 | 791 |
| 3,00 | (-9,7; -10,0) | 95 | 1,4370 | não | 0 | 0 | 1,4370 | 820 |
| 3,50 | (-9,7; -10,0) | 89 | 1,4370 | não | 0 | 0 | 1,4370 | 802 |
| 4,00 | (-9,7; -10,0) | 88 | 1,4370 | não | 0 | 0 | 1,4369 | 812 |
| 4,50 | (-9,7; -10,0) | 90 | 1,4370 | não | 0 | 0 | 1,4369 | 793 |
| 5,00 | (-9,7; -10,0) | 85 | 1,4370 | não | 0 | 0 | 1,4369 | 820 |
| 6,00 | (-9,7; -10,0) | 84 | 1,4370 | não | 0 | 0 | 1,4369 | 810 |
| 7,00 | (-9,7; -10,0) | 79 | 1,4370 | não | 0 | 0 | 1,4369 | 803 |
| 8,00 | (-9,7; -10,0) | 75 | 1,4370 | não | 0 | 0 | 1,4369 | 793 |
| 9,00 | (-9,7; -10,0) | 68 | 1,4370 | não | 0 | 0 | 1,4368 | 805 |
| 10,00 | (-9,7; -10,0) | 70 | 1,4370 | não | 0 | 0 | 1,4368 | 808 |
| 11,00 | (-9,7; -10,0) | 30 | 1,4370 | não | 3 | 3 | 1,6450 | 836 |
| 12,00 | (-9,7; -10,0) | 16 | 1,4370 | não | 0 | 0 | 1,6904 | 821 |
| 13,00 | (-9,7; -10,0) | 11 | 1,4370 | empate | 0 | 2 | 1,6690 | 820 |
| 14,00 | (-9,7; -10,0) | 21 | 1,4369 | não | 0 | 1 | 1,6516 | 810 |
| 15,00 | (-9,7; -10,0) | 28 | 1,4370 | não | 1 | 1 | 1,6050 | 796 |
| 16,00 | (-9,7; -10,0) | 31 | 1,4369 | não | 0 | 3 | 1,6048 | 820 |
| 17,00 | (-9,7; -10,0) | 28 | 1,4370 | não | 3 | 3 | 1,6191 | 816 |
| 18,00 | (-9,7; -10,0) | 32 | 1,4370 | não | 0 | 0 | 1,5674 | 789 |
| 19,00 | (-9,7; -10,0) | 33 | 1,4370 | não | 0 | 0 | 1,5376 | 783 |
| 20,00 | (-9,7; -10,0) | 29 | 1,4369 | não | 1 | 3 | 1,5606 | 766 |

**Nenhum eps da grade encontra o ótimo pela moda de forma reprodutível.** Melhor valor observado: 11,00 (usado na tabela final).

### Busca do menor sigma — LRS

| sigma | moda x | freq. | f (mediana na moda) | moda = ótimo? | % na célula do ótimo | % precisas (Δf ≤ 0,01) | f médio | iter. médias |
|---|---|---|---|---|---|---|---|---|
| 0,01 | (0,0; 1,0) | 9 | 2,0004 | **sim** | 9 | 9 | 0,5710 | 995 |
| 0,02 | (-3,9; -10,0) | 16 | 0,5316 | não | 5 | 5 | 0,6545 | 994 |
| 0,05 | (-3,9; -10,0) | 31 | 0,5316 | não | 9 | 9 | 0,9266 | 968 |
| 0,10 | (-3,9; -10,0) | 44 | 0,5316 | não | 6 | 6 | 0,8983 | 932 |
| 0,15 | (6,7; 10,0) | 34 | 0,9765 | não | 12 | 12 | 1,0437 | 925 |
| 0,20 | (-3,9; -10,0) | 34 | 0,5316 | não | 13 | 13 | 0,9669 | 896 |
| 0,25 | (-3,9; -10,0) | 37 | 0,5316 | não | 13 | 13 | 0,9964 | 859 |
| 0,30 | (-3,9; -10,0) | 41 | 0,5316 | não | 11 | 11 | 0,8971 | 866 |
| 0,35 | (-3,9; -10,0) | 33 | 0,5316 | não | 4 | 4 | 0,8984 | 866 |
| 0,40 | (-3,9; -10,0) | 37 | 0,5316 | não | 5 | 5 | 0,9245 | 872 |
| 0,45 | (-3,9; -10,0) | 41 | 0,5316 | não | 8 | 8 | 0,8981 | 851 |
| 0,50 | (-3,9; -10,0) | 39 | 0,5316 | não | 3 | 5 | 0,9369 | 887 |
| 0,55 | (-3,9; -10,0) | 37 | 0,5316 | não | 12 | 13 | 1,0190 | 857 |
| 0,60 | (-3,9; -10,0) | 35 | 0,5316 | não | 9 | 10 | 1,0156 | 840 |
| 0,65 | (6,7; 10,0) | 43 | 0,9765 | não | 9 | 11 | 1,0291 | 862 |
| 0,70 | (6,7; 10,0) | 43 | 0,9765 | não | 8 | 8 | 0,9725 | 857 |
| 0,75 | (6,7; 10,0) | 37 | 0,9765 | não | 8 | 8 | 0,9946 | 828 |
| 0,80 | (6,7; 10,0) | 43 | 0,9765 | não | 5 | 8 | 0,9451 | 858 |
| 0,85 | (6,7; 10,0) | 41 | 0,9765 | não | 6 | 9 | 1,0234 | 845 |
| 0,90 | (6,7; 10,0) | 44 | 0,9765 | não | 6 | 10 | 1,0639 | 799 |
| 0,95 | (6,7; 10,0) | 41 | 0,9765 | não | 8 | 10 | 1,1051 | 856 |
| 0,99 | (6,7; 10,0) | 40 | 0,9765 | não | 12 | 16 | 1,1705 | 829 |

Valores da grade cuja moda (semente base) é o ótimo: 0,01. Teste de reprodutibilidade em 5 sementes extras (moda = ótimo em quantas): sigma=0,01 → 4/5.

**Menor sigma que encontra o ótimo (de forma reprodutível, ≥ 3/5): 0,01.**

### Tabela final — moda das 100 rodadas (t = 500)

| Algoritmo | hiperparâmetro | moda x | moda f (mediana) | freq. moda | moda = ótimo? | robustez (5 sementes) | f médio | desvio f | melhor f | pior f |
|---|---|---|---|---|---|---|---|---|---|---|
| HC | eps = 11,00 (melhor obs.) | (-9,7; -10,0) | 1,4370 | 30 | não | 0/5 | 1,6450 | 0,2213 | 1,9999 | 1,4308 |
| LRS | sigma = 0,01 | (0,0; 1,0) | 2,0004 | 9 | sim | 4/5 | 0,5710 | 0,5947 | 2,0004 | -1,0928 |
| GRS | — | (0,2; 1,1) | 1,9166 | 4 | não | 0/5 | 1,7688 | 0,1918 | 1,9981 | 1,3414 |
| Referência | grade + zoom | (0,0150; 1,0000) | 2,0004 | — | — | — | — | — | — | — |

### Sensibilidade ao critério de parada t (hiperparâmetro da tabela final)

| Algoritmo | t | moda x | freq. | moda = ótimo? | % na célula do ótimo | f médio | iter. médias |
|---|---|---|---|---|---|---|---|
| HC | 50 | (-10,0; -10,0) | 56 | não | 0 | 1,4391 | 64 |
| HC | 100 | (-10,0; -10,0) | 34 | não | 0 | 1,4699 | 150 |
| HC | 250 | (-9,7; -10,0) | 30 | não | 1 | 1,5627 | 483 |
| HC | 500 | (-9,7; -10,0) | 30 | não | 3 | 1,6450 | 836 |
| HC | 1000 | (-9,7; -10,0) | 27 | não | 2 | 1,6525 | 1000 |
| LRS | 50 | (0,0; 1,0) | 11 | sim | 11 | 0,5455 | 914 |
| LRS | 100 | (6,7; 10,0) | 6 | não | 5 | 0,5037 | 969 |
| LRS | 250 | (6,7; 10,0) | 5 | não | 4 | 0,4793 | 980 |
| LRS | 500 | (0,0; 1,0) | 9 | sim | 9 | 0,5710 | 995 |
| LRS | 1000 | (0,0; 1,0) | 7 | sim | 7 | 0,5298 | 1000 |
| GRS | 50 | (-9,0; -5,9) | 2 | não | 0 | 1,2770 | 91 |
| GRS | 100 | (-0,6; 1,1) | 3 | não | 0 | 1,4316 | 172 |
| GRS | 250 | (0,2; 1,0) | 4 | não | 2 | 1,6220 | 429 |
| GRS | 500 | (0,2; 1,1) | 4 | não | 3 | 1,7688 | 828 |
| GRS | 1000 | (0,1; 1,1) | 4 | não | 3 | 1,7972 | 1000 |

Figuras: `figures/p5_superficie.png`, `figures/p5_solucoes.png`, `figures/p5_convergencia.png`, `figures/p5_busca_hp.png`.

### Análise

**Paisagem.** O ótimo global (x* ≈ (0,015; 1,000), f* ≈ 2,0004) é um pico gaussiano estreito: a parcela 2·exp(−x1² − (x2−1)²) cai abaixo de 0,01 a uma distância ≈ 2,3 do centro, de modo que no resto do domínio a função é dominada por x1·cos(x1)/20 + 0,01·x1·x2, que cria cristas verticais e máximos locais na borda, o mais forte em (−9,73; −10) com f ≈ 1,437. O pico global ocupa uma fração mínima do quadrado [−10, 10]² e não há gradiente apontando para ele a partir de longe.

**Hill Climbing.** Partindo do limite inferior (−10, −10), o HC sobe imediatamente para o máximo local (−9,7; −10). Com eps ≤ 10 nenhum vizinho consegue atingir a região em que a gaussiana supera 1,437 (raio ≈ 0,57 em torno de (0, 1)), e 100% das rodadas ficam presas ali. Com eps ≥ 11 cerca de metade das rodadas salta para a gaussiana, mas com uma vizinhança tão grande o refinamento local é praticamente impossível (probabilidade de cair a < 0,01 do pico é ínfima), e as soluções ficam espalhadas no pico (f mediano ≈ 1,88). A moda continua sendo o máximo local (−9,7; −10). **Conclusão honesta: nenhum eps da grade (0,1 a 20) encontra o ótimo pela moda**; há um conflito estrutural entre eps grande (necessário para escapar do máximo local da borda) e eps pequeno (necessário para refinar).

**LRS.** Com x0 uniforme e sigma < 1, a LRS só encontra o pico se começar perto dele (≈ 5–16% das rodadas, conforme sigma); as demais convergem para os máximos locais de borda (6,7; 10) e (−3,9; −10), que viram a moda para sigma ≥ 0,02. A moda só coincide com o ótimo em sigma = 0,01 (reprodutível em 4/5 sementes extras), mas por um motivo pouco nobre: com passos tão pequenos as rodadas que começam longe **não convergem** em 1000 iterações e ficam espalhadas ao longo das cristas (ver `p5_solucoes.png`), enquanto as ≈ 9% que começam perto do pico convergem todas para a mesma célula. A média de f (0,57) é a pior de todas as configurações. Ou seja, formalmente o menor sigma é 0,01, mas o resultado mostra uma limitação do critério da moda (ele premia a dispersão dos fracassos) e não um bom desempenho do algoritmo.

**GRS.** É o método com melhor desempenho médio (f médio 1,77; 86% das rodadas terminam com f > 1,5, ou seja, dentro do pico global), pois amostra o domínio inteiro e não depende do ponto inicial. Porém, com ≈ 1000 amostras uniformes em uma área de 400, a resolução típica é de alguns décimos, e as soluções ficam espalhadas em várias células vizinhas de (0,0; 1,0); a moda (0,2; 1,1) tem frequência 4 e não coincide com a célula do ótimo. A GRS **localiza a região** do ótimo, mas não o **refina**. A tabela de sensibilidade mostra que t pequeno (50–100) prejudica sobretudo a GRS, que precisa de muitas amostras para acertar o pico.

## Problema 6 — Seno multimodal (maximização, domínio [-1, 3]²)

### Ótimo de referência (não é um dos algoritmos avaliados)

Obtido por busca exaustiva em grade 4001x4001 + zoom 12x(201x201): **x\* = (2,6274; 2,6274), f(x\*) = 6,2524** (célula da moda: (2,6; 2,6)). A grade 801×801 detecta 100 máximos locais; os principais:

| # | x | f(x) |
|---|---|---|
| 1 | (2,627; 2,627) | 6,2524 |
| 2 | (2,627; 2,128) | 5,7527 |
| 3 | (2,128; 2,627) | 5,7527 |
| 4 | (2,627; 1,629) | 5,2531 |
| 5 | (1,629; 2,627) | 5,2531 |
| 6 | (2,128; 2,128) | 5,2530 |

### Busca do menor eps — HC

| eps | moda x | freq. | f (mediana na moda) | moda = ótimo? | % na célula do ótimo | % precisas (Δf ≤ 0,01) | f médio | iter. médias |
|---|---|---|---|---|---|---|---|---|
| 0,10 | (-1,0; -1,0) | 100 | 1,0000 | não | 0 | 0 | 1,0000 | 500 |
| 0,20 | (-1,0; -1,0) | 100 | 1,0000 | não | 0 | 0 | 1,0000 | 500 |
| 0,30 | (-0,6; -0,6) | 91 | 2,2558 | não | 0 | 0 | 2,2434 | 839 |
| 0,40 | (-0,6; -0,6) | 74 | 2,2546 | não | 0 | 0 | 2,2461 | 831 |
| 0,50 | (-0,6; -0,6) | 67 | 2,2512 | não | 0 | 0 | 2,3899 | 821 |
| 0,60 | (-0,6; -0,6) | 62 | 2,2504 | não | 1 | 0 | 2,3878 | 817 |
| 0,70 | (-0,6; -0,6) | 57 | 2,2432 | não | 4 | 1 | 2,7196 | 844 |
| 0,80 | (-0,6; -0,6) | 39 | 2,2382 | não | 10 | 1 | 3,2309 | 869 |
| 0,90 | (-0,6; -0,6) | 26 | 2,2379 | não | 14 | 1 | 3,8494 | 853 |
| 1,00 | (2,6; 2,6) | 19 | 6,1531 | **sim** | 19 | 1 | 4,1420 | 855 |
| 1,50 | (2,6; 2,6) | 30 | 6,0732 | **sim** | 30 | 3 | 5,4529 | 869 |
| 2,00 | (2,6; 2,6) | 18 | 5,9312 | **sim** | 18 | 2 | 5,4664 | 831 |
| 2,50 | (2,6; 2,1) | 16 | 5,5403 | empate | 9 | 0 | 5,3686 | 846 |
| 3,00 | (2,6; 2,6) | 12 | 5,9479 | **sim** | 12 | 0 | 5,2030 | 851 |
| 3,50 | (2,6; 2,1) | 9 | 5,5890 | empate | 9 | 0 | 5,1496 | 812 |
| 4,00 | (2,6; 2,1) | 12 | 5,4735 | não | 5 | 0 | 4,9997 | 841 |
| 4,50 | (2,1; 2,6) | 9 | 5,2746 | não | 7 | 0 | 4,9396 | 806 |
| 5,00 | (2,6; 2,6) | 7 | 5,9689 | empate | 7 | 0 | 4,8051 | 782 |
| 6,00 | (2,1; 2,6) | 8 | 5,3291 | não | 2 | 0 | 4,5795 | 830 |
| 7,00 | (2,1; 2,1) | 6 | 5,0989 | empate | 6 | 0 | 4,4954 | 807 |
| 8,00 | (3,0; 2,6) | 9 | 3,6065 | não | 5 | 0 | 4,3163 | 794 |
| 9,00 | (2,6; 3,0) | 7 | 3,6211 | não | 1 | 0 | 4,2299 | 783 |
| 10,00 | (2,6; -1,0) | 9 | 3,6174 | não | 1 | 0 | 4,1358 | 783 |
| 11,00 | (3,0; 2,6) | 14 | 3,6131 | não | 2 | 0 | 4,0347 | 791 |
| 12,00 | (3,0; 2,6) | 19 | 3,6082 | não | 4 | 0 | 4,0656 | 808 |
| 13,00 | (-1,0; 2,6) | 14 | 3,6135 | não | 0 | 0 | 3,9284 | 808 |
| 14,00 | (-1,0; 2,6) | 14 | 3,6255 | não | 1 | 0 | 3,8819 | 811 |
| 15,00 | (-1,0; 2,6) | 15 | 3,6131 | empate | 1 | 0 | 3,7953 | 808 |
| 16,00 | (-1,0; 2,6) | 16 | 3,6098 | não | 0 | 0 | 3,7693 | 793 |
| 17,00 | (3,0; 2,6) | 22 | 3,6235 | não | 1 | 0 | 3,8371 | 785 |
| 18,00 | (2,6; 3,0) | 26 | 3,6169 | não | 0 | 0 | 3,7407 | 785 |
| 19,00 | (3,0; 2,6) | 21 | 3,5953 | não | 1 | 0 | 3,7087 | 793 |
| 20,00 | (2,6; 3,0) | 27 | 3,6133 | não | 0 | 0 | 3,6440 | 777 |

Valores da grade cuja moda (semente base) é o ótimo: 1,00, 1,50, 2,00, 3,00. Teste de reprodutibilidade em 5 sementes extras (moda = ótimo em quantas): eps=1,00 → 1/5; eps=1,50 → 5/5.

**Menor eps que encontra o ótimo (de forma reprodutível, ≥ 3/5): 1,50.**

### Busca do menor sigma — LRS

| sigma | moda x | freq. | f (mediana na moda) | moda = ótimo? | % na célula do ótimo | % precisas (Δf ≤ 0,01) | f médio | iter. médias |
|---|---|---|---|---|---|---|---|---|
| 0,01 | (0,6; 1,6) | 4 | 3,2569 | empate | 3 | 3 | 3,2986 | 854 |
| 0,02 | (1,1; 1,6) | 5 | 3,7547 | não | 3 | 3 | 3,2437 | 834 |
| 0,05 | (-0,6; 0,6) | 5 | 2,2598 | empate | 4 | 4 | 3,3663 | 843 |
| 0,10 | (2,6; 2,6) | 5 | 6,2455 | **sim** | 5 | 4 | 3,4850 | 844 |
| 0,15 | (-0,6; 2,6) | 11 | 4,2500 | não | 3 | 2 | 3,8814 | 885 |
| 0,20 | (-0,6; 2,6) | 21 | 4,2501 | não | 18 | 7 | 4,7464 | 937 |
| 0,25 | (2,6; 2,6) | 26 | 6,2321 | **sim** | 26 | 8 | 4,9203 | 916 |
| 0,30 | (2,6; 2,6) | 40 | 6,2188 | **sim** | 40 | 7 | 5,1200 | 913 |
| 0,35 | (2,6; 2,6) | 47 | 6,1993 | **sim** | 47 | 6 | 5,2687 | 904 |
| 0,40 | (2,6; 2,6) | 45 | 6,1862 | **sim** | 45 | 4 | 5,3301 | 908 |
| 0,45 | (2,6; 2,6) | 54 | 6,2034 | **sim** | 54 | 4 | 5,3525 | 896 |
| 0,50 | (2,6; 2,6) | 51 | 6,1738 | **sim** | 51 | 5 | 5,5843 | 900 |
| 0,55 | (2,6; 2,6) | 40 | 6,1709 | **sim** | 40 | 6 | 5,2769 | 870 |
| 0,60 | (2,6; 2,6) | 50 | 6,1685 | **sim** | 50 | 4 | 5,5302 | 886 |
| 0,65 | (2,6; 2,6) | 41 | 6,1542 | **sim** | 41 | 2 | 5,4647 | 840 |
| 0,70 | (2,6; 2,6) | 46 | 6,1621 | **sim** | 46 | 6 | 5,6601 | 865 |
| 0,75 | (2,6; 2,6) | 35 | 6,1388 | **sim** | 35 | 2 | 5,5490 | 839 |
| 0,80 | (2,6; 2,6) | 34 | 6,0949 | **sim** | 34 | 1 | 5,6043 | 848 |
| 0,85 | (2,6; 2,6) | 47 | 6,1482 | **sim** | 47 | 2 | 5,7865 | 901 |
| 0,90 | (2,6; 2,6) | 31 | 6,1486 | **sim** | 31 | 2 | 5,6646 | 872 |
| 0,95 | (2,6; 2,6) | 37 | 6,0489 | **sim** | 37 | 0 | 5,6756 | 858 |
| 0,99 | (2,6; 2,6) | 34 | 6,1096 | **sim** | 34 | 1 | 5,7002 | 854 |

Valores da grade cuja moda (semente base) é o ótimo: 0,10, 0,25, 0,30, 0,35, 0,40, 0,45, 0,50, 0,55, 0,60, 0,65, 0,70, 0,75, 0,80, 0,85, 0,90, 0,95, 0,99. Teste de reprodutibilidade em 5 sementes extras (moda = ótimo em quantas): sigma=0,10 → 0/5; sigma=0,25 → 5/5.

**Menor sigma que encontra o ótimo (de forma reprodutível, ≥ 3/5): 0,25.**
Limiar estável (moda = ótimo para todo sigma ≥ limiar na grade): **0,25** (robustez em 5 sementes extras: 5/5).

### Tabela final — moda das 100 rodadas (t = 500)

| Algoritmo | hiperparâmetro | moda x | moda f (mediana) | freq. moda | moda = ótimo? | robustez (5 sementes) | f médio | desvio f | melhor f | pior f |
|---|---|---|---|---|---|---|---|---|---|---|
| HC | eps = 1,50 | (2,6; 2,6) | 6,0732 | 30 | sim | 5/5 | 5,4529 | 0,8363 | 6,2481 | 2,2451 |
| LRS | sigma = 0,25 | (2,6; 2,6) | 6,2321 | 26 | sim | 5/5 | 4,9203 | 1,1611 | 6,2523 | 2,2421 |
| GRS | — | (2,6; 2,6) | 5,9951 | 24 | sim | 5/5 | 5,5785 | 0,3954 | 6,2486 | 4,2702 |
| Referência | grade + zoom | (2,6274; 2,6274) | 6,2524 | — | — | — | — | — | — | — |

### Sensibilidade ao critério de parada t (hiperparâmetro da tabela final)

| Algoritmo | t | moda x | freq. | moda = ótimo? | % na célula do ótimo | f médio | iter. médias |
|---|---|---|---|---|---|---|---|
| HC | 50 | (2,6; -1,0) | 11 | não | 3 | 3,9101 | 112 |
| HC | 100 | (2,6; 2,6) | 9 | sim | 9 | 4,3844 | 218 |
| HC | 250 | (2,6; 2,6) | 18 | sim | 18 | 5,1777 | 513 |
| HC | 500 | (2,6; 2,6) | 30 | sim | 30 | 5,4529 | 869 |
| HC | 1000 | (2,6; 2,6) | 24 | sim | 24 | 5,3539 | 1000 |
| LRS | 50 | (2,6; -0,6) | 6 | não | 5 | 3,9969 | 109 |
| LRS | 100 | (2,6; 2,6) | 9 | sim | 9 | 4,4208 | 230 |
| LRS | 250 | (2,6; 2,6) | 30 | sim | 30 | 4,9626 | 643 |
| LRS | 500 | (2,6; 2,6) | 26 | sim | 26 | 4,9203 | 916 |
| LRS | 1000 | (2,6; 2,6) | 42 | sim | 42 | 5,2358 | 1000 |
| GRS | 50 | (2,1; 2,1) | 6 | não | 4 | 4,6152 | 89 |
| GRS | 100 | (2,6; 2,1) | 9 | não | 8 | 4,9996 | 180 |
| GRS | 250 | (2,6; 2,6) | 16 | sim | 16 | 5,3622 | 459 |
| GRS | 500 | (2,6; 2,6) | 24 | sim | 24 | 5,5785 | 787 |
| GRS | 1000 | (2,6; 2,6) | 38 | sim | 38 | 5,7284 | 1000 |

Figuras: `figures/p6_superficie.png`, `figures/p6_solucoes.png`, `figures/p6_convergencia.png`, `figures/p6_busca_hp.png`.

### Análise

**Paisagem.** f(x) = x1·sen(4πx1) + x2·sen(4πx2) + 1 (pois −sen(θ+π) = sen θ) é separável e altamente multimodal: cada termo tem picos a cada 0,5 com altura crescente em |x|, gerando ≈ 100 máximos locais no domínio. O ótimo global é x* ≈ (2,6274; 2,6274), f* ≈ 6,2524; os vizinhos imediatos (2,63; 2,13) e (2,13; 2,63) valem 5,75. O ponto inicial do HC, (−1, −1), é ele próprio um máximo local (f = 1) por causa do recorte na borda.

**Hill Climbing.** Com eps = 0,1 e 0,2 o HC não sai do canto (−1, −1) (100% das rodadas param ali em 500 iterações); com 0,3 ≤ eps ≤ 0,9 ele fica preso no máximo local seguinte (−0,6; −0,6), f ≈ 2,26. A partir de eps = 1,0 a moda passa a ser a célula do ótimo com a semente base, mas isso só se repete em 1/5 sementes extras; o **menor eps que encontra o ótimo de forma reprodutível é 1,5** (5/5 sementes, 30% das rodadas na célula do ótimo, f médio 5,45). Para eps ≥ 2,5 a vizinhança fica grande demais: as rodadas se dividem entre picos vizinhos (2,6; 2,1), (2,1; 2,6) e a borda x = 3, a moda passa a empatar ou sair do ótimo e a precisão cai. O mesmo conflito do P5 aparece: eps precisa ser grande para atravessar os vales (largura ≈ 0,5), mas pequeno para refinar — mesmo em eps = 1,5 só 3% das rodadas atingem |f − f*| ≤ 0,01.

**LRS.** Com sigma ≤ 0,2 os passos gaussianos raramente atravessam um vale, e cada rodada converge para o pico mais próximo do x0 sorteado (moda dispersa, f médio ≈ 3,3–3,5; o "acerto" em sigma = 0,10 foi acaso: 0/5 sementes extras). O **menor sigma reprodutível é 0,25** (5/5 sementes), e daí em diante a moda é sempre o ótimo (limiar estável 0,25), com até ≈ 50% das rodadas na célula do ótimo para sigma ≈ 0,45–0,6. Como sigma < 1 e o pico global tem largura ≈ 0,1, a LRS é a que melhor combina exploração e refinamento: a mediana de f nas rodadas da moda é 6,23 (sigma = 0,25), contra 6,07 do HC e 5,99 da GRS.

**GRS.** A GRS encontra a célula do ótimo como moda (24 rodadas, reprodutível em 5/5 sementes) e tem a maior média (5,58) e o menor desvio (0,40), pois sempre amostra a região de x grande onde ficam os melhores picos. Por outro lado, é a menos precisa dentro da célula (mediana 5,99; só 1% das rodadas com |f − f*| ≤ 0,01): amostras uniformes raramente caem exatamente no topo de um pico de largura ≈ 0,1. Com t pequeno (50–100) a GRS para cedo e a moda migra para picos vizinhos, o que justifica t = 500.
