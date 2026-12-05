# Parte 2.2 — Caixeiro viajante 3D (drone) com Algoritmo Genético

Código: `src/parte2/tsp_ga.py` (rodar com `python -m src.parte2.tsp_ga`).
Figuras: `figures/tsp_rota_3d.png`, `figures/tsp_convergencia.png`. Dados brutos: `results/tsp_ga.json`.

## Dados

`data/CaixeiroGruposGA.csv` (colunas x, y, z, grupo) tem 161 linhas: **1 linha do grupo 0 em (0, 0, 0)**,
que usamos como **origem/base do drone** (conferido), e 40 pontos em cada uma das regiões 1–4.
A rota sai da origem, visita todos os pontos uma vez e volta à origem. O custo é a soma das distâncias
euclidianas 3D.

## Decisões de projeto e justificativas

| Item | Escolha | Justificativa |
|---|---|---|
| Pontos por região (30 < Npontos < 60) | **Npontos = 40** (k = 160 pontos no cromossomo) | É exatamente o que o arquivo fornece; usar tudo evita descartar dados. Fica como parâmetro `n_por_regiao`: um valor entre 31 e 39 faz subamostragem determinística (semente `seed`). Valores acima de 40 são rejeitados porque não há pontos suficientes. |
| Representação | permutação dos índices 0..159 (a origem fica fora do cromossomo) | Garante que a origem é sempre o início e o fim da rota, e os operadores só precisam preservar a propriedade de permutação. |
| Tamanho da população N | **200** | Com N = 100 a convergência prematura foi pior (≈2,46× a referência em 3000 gerações). N = 300–500 não melhorou o resultado e custa 2–5× mais tempo. 200 fica num bom meio-termo: cerca de 1,4 ms por geração, o que deixa viável a análise de muitas rodadas (agente 9). |
| Máximo de gerações | **5000** | Nos testes, o critério de estagnação parou as rodadas entre ≈1500 e ≈4600 gerações. 5000 funciona como teto de segurança e raramente é atingido. |
| Seleção | **torneio**, tamanho 3 | Pressão seletiva moderada. Com tamanho 5 a convergência foi mais rápida e para um custo pior. Com tamanho 2 ela é lenta demais no início. |
| Recombinação | **dois pontos para permutações (variação OX)**, p_c = 0,9 | Sorteiam-se dois cortes a < b. O trecho `p1[a:b]` vai para o filho **nas mesmas posições**. As posições restantes, da esquerda para a direita, recebem os genes de `p2` na ordem em que aparecem, pulando os que já foram copiados (sem repetição). Para o segundo filho os papéis se invertem. |
| Mutação | **swap** de dois genes do mesmo cromossomo, com probabilidade **1% por filho** | Como pede o enunciado. |
| Elitismo | `n_elite = 0` no experimento de referência (parâmetro da API) | A análise com e sem elitismo fica com o agente 9. |
| Critério de "ótimo aceitável" | **estagnação**: parar quando o melhor custo (acumulado) passar **300 gerações seguidas sem melhorar mais de 0,1%** (relativo) | Ver a seção abaixo. |

### Critério de parada ("ótimo aceitável")

A regra do slide 31/61 não estava disponível. Por isso a API aceita duas regras documentadas, que podem ser combinadas em
`criterio_aceitavel`:

1. **Estagnação (adotada):** `{"paciencia": P, "tol": t}`. O AG para quando, em P gerações consecutivas, o melhor custo
   não cair mais que `t·custo` em relação à última melhoria registrada. Valores usados: P = 300 e t = 1e-3.
   Nesse ponto a população já convergiu (o custo médio fica praticamente igual ao melhor, ver a figura de convergência),
   e o progresso que sobra vem só da mutação de 1%, que é muito lenta. Na prática, continuar rodando não compensa.
   `parou_por = "estagnacao"`.
2. **Referência:** `{"custo_ref": C, "delta": d}`. Para quando `melhor_custo ≤ (1+d)·C`. A referência C vem do
   **vizinho mais próximo + 2-opt** (melhor de 10 partidas): **C = 1614,4** (`custo_referencia()` no módulo).
   `parou_por = "otimo_aceitavel"`.
   Não adotamos essa regra como padrão porque, com os operadores fixados pelo enunciado (OX + swap a 1%), o AG
   fica em ≈1,7–2,6× C. Um d "razoável" (10–20%) nunca seria atingido, e o AG sempre pararia por `max_geracoes`.

## Resultado do experimento de referência

Parâmetros: N = 200, max_geracoes = 5000, torneio = 3, p_c = 0,9, p_m = 0,01, n_elite = 0,
critério = estagnação (300 gerações, 0,1%), seed = 42.

| Métrica | Valor |
|---|---|
| Melhor custo (AG) | **3655,1** |
| Gerações executadas | 2121 (parou por estagnação) |
| Tempo | ≈4,2 s |
| Referência 2-opt | 1614,4 |
| Razão AG / referência | 2,26 |
| Trocas de região ao longo da rota | 22 (o mínimo seria 3) |

Variabilidade (8 sementes, mesmos parâmetros, critério de estagnação):

- sem elitismo: parada entre 1474 e 4570 gerações, razão para a referência entre 1,85 e 2,64;
- com `n_elite = 2`: parada entre 1941 e 5000 gerações, razão entre 2,07 e 2,61.

## Discussão

- Os operadores **sempre** geram permutações válidas. `verificar_operadores()` testa 2000 pares aleatórios
  (k de 2 a 160) e um caso determinístico. Por exemplo, com cortes (2, 5), `p1 = 0..7` e `p2 = 7..0`, o filho é `[7, 6, 2, 3, 4, 5, 1, 0]`.
  O `main` também confere que o custo da melhor rota recalculado por `custo_rota` é igual ao custo interno.
- A curva de convergência mostra queda rápida nas ~150 primeiras gerações e depois um platô longo. O custo médio
  encosta no melhor custo, sinal de **perda de diversidade (convergência prematura)**. Com mutação de só 1% por filho
  e um OX que não usa a informação de distância, o AG puro não consegue desfazer cruzamentos de arestas. Por isso
  a rota ainda sai e volta das regiões várias vezes (22 trocas de região contra o mínimo de 3).
- O AG fica longe da heurística 2-opt (≈2×). É o esperado para um AG "puro" com k = 160. Melhorias naturais,
  fora do escopo do enunciado, seriam: mutação mais forte (inversão, ou p_m maior), uma busca local 2-opt nos
  filhos (algoritmo memético) e população inicial semeada com o vizinho mais próximo.

## API (para reuso — agente 9)

```python
from src.parte2.tsp_ga import carregar_pontos, custo_rota, ga_tsp, custo_referencia, CRITERIO_PADRAO
origem, pontos, grupos = carregar_pontos('data/CaixeiroGruposGA.csv', n_por_regiao=40, seed=0)
res = ga_tsp(origem, pontos, N=200, max_geracoes=5000, tam_torneio=3, p_crossover=0.9,
             p_mutacao=0.01, n_elite=0, criterio_aceitavel={"paciencia": 300, "tol": 1e-3}, seed=None)
# res: melhor_rota (ndarray de índices em `pontos`), melhor_custo, geracoes (int),
#      historico_melhor, historico_medio (ndarray, len = geracoes+1), parou_por
#      ("max_geracoes" | "estagnacao" | "otimo_aceitavel")
```
