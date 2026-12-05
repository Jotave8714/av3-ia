# Parte 2.3 — AG não canônico (codificação real) na função de Rastrigin (n = 50)

## 1. Problema

Minimizar

f(x) = 10·n + Σ_{i=1..n} (x_i² − 10·cos(π·x_i)),  n = 50.

* Implementado **exatamente como no enunciado**, com cos(π·x_i) (a Rastrigin
  clássica usa cos(2π·x_i)). Com π, os mínimos locais de cada coordenada ficam
  em x_i ≈ 0, ±2, ±4 (período 2); cada coordenada "presa" em ±2 custa ≈ 4
  unidades de f, em ±4 custa ≈ 16.
* Mínimo global: **f = 0 em x = 0**.
* O domínio não é dado no enunciado: adotamos o domínio padrão da Rastrigin,
  **x_i ∈ [−5.12, 5.12]**.
* Função objetivo compartilhada com o método de baixa memória (agente 7) em
  `src/parte2/rastrigin.py` (`rastrigin(x)` e a versão vetorizada
  `rastrigin_pop(X)`), garantindo comparação justa.

## 2. Projeto do AG (`src/parte2/ga_rastrigin.py`)

| Componente | Escolha | Justificativa |
|---|---|---|
| Representação | vetor real x ∈ [−5.12, 5.12]^50 | AG não canônico: evita discretização binária e a codificação/decodificação de 50 variáveis |
| População inicial | uniforme no domínio | cobertura sem viés |
| Seleção | torneio binário (k = 2) | pressão seletiva baixa/moderada; k = 3 ou 5 causou convergência prematura (ver ablação) |
| Recombinação | **SBX, η = 1**, p_cross = 0.9, cada gene recombinado com prob. 0.5 | exigido pelo enunciado; η = 1 é muito exploratório (filhos distantes dos pais). Implementado com **tratamento de limites** (Deb & Goyal): a distribuição de β é truncada de modo que os filhos nunca saem de [−5.12, 5.12], sem necessidade de reparo |
| Mutação | **gaussiana**, x_i ← x_i + N(0, σ²), **σ = 0.1**, **p_mut = 1/n = 0.02** por gene, seguida de clipping | 1/n ⇒ em média 1 gene mutado por indivíduo (regra clássica: perturbação pequena, não destrói blocos bons). σ = 0.1 ≈ 1% do domínio: refinamento local dentro de uma bacia (largura ≈ 2); a exploração entre bacias fica a cargo do SBX η = 1 |
| Substituição | geracional + **elitismo (n_elite = 2)** | sem elitismo, o SBX η = 1 destrói as melhores soluções a cada geração (f médio 188 vs 29 — ver ablação). 2 elites (1% de N = 200) preservam o melhor sem reduzir a diversidade |
| Parada | `max_geracoes` **ou** `max_avaliacoes` | permite os dois cenários de análise. O orçamento é respeitado exatamente (a última geração é truncada) |

Contagem de custo: a população inicial gasta N avaliações e cada geração gasta
N − n_elite (elites não são reavaliados).

Interface:
`ga_real(N, max_geracoes, max_avaliacoes=None, eta=1.0, sigma_mut=0.1,
p_mut=1/50, tam_torneio=2, n_elite=2, p_cross=0.9, seed=None)` →
`dict(melhor_x, melhor_f, historico_melhor, historico_avaliacoes, avaliacoes,
tempo_s, geracoes)`.

## 3. Protocolo experimental (`src/parte2/run_ga_rastrigin.py`)

* N ∈ {20, 50, 100, 200, 400, 800}, **20 sementes independentes** (0–19) por N.
* **Cenário A — orçamento fixo de 200 000 avaliações** (referência para a
  comparação com o método de baixa memória). É a comparação justa entre
  tamanhos de população: todos gastam o mesmo custo em avaliações.
* **Cenário B — número fixo de 500 gerações**: o custo cresce linearmente com N.
* Tempo de parede medido com `time.perf_counter` (Python 3.9 + NumPy,
  avaliação vetorizada da população). Observação: os tempos foram medidos com
  outros processos rodando na máquina; servem para comparação relativa.

## 4. Resultados — análise do tamanho da população

### Cenário A: orçamento fixo (200 000 avaliações)

| N | f médio ± desvio | mediana | melhor | pior | gerações | tempo médio (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 20  | 130.61 ± 25.59 | 123.53 | 94.09 | 199.93 | 11 110 | 2.45 |
| 50  | 66.67 ± 18.35 | 68.73 | 31.44 | 107.16 | 4 166 | 1.53 |
| 100 | 38.19 ± 12.05 | 37.72 | 16.28 | 67.08 | 2 040 | 0.74 |
| **200** | **28.86 ± 11.55** | **27.40** | **8.87** | **48.14** | 1 010 | 0.48 |
| 400 | 38.52 ± 8.27 | 39.07 | 26.16 | 52.45 | 502 | 0.48 |
| 800 | 143.36 ± 23.00 | 143.07 | 95.71 | 193.00 | 250 | 0.68 |

### Cenário B: 500 gerações fixas

| N | f médio ± desvio | mediana | melhor | avaliações | tempo médio (s) |
|---:|---:|---:|---:|---:|---:|
| 20  | 184.10 ± 24.83 | 186.36 | 141.26 | 9 020 | 0.10 |
| 50  | 114.36 ± 21.42 | 113.96 | 62.13 | 24 050 | 0.17 |
| 100 | 69.90 ± 14.66 | 67.71 | 30.28 | 49 100 | 0.30 |
| 200 | 44.78 ± 14.99 | 46.33 | 17.12 | 99 200 | 0.55 |
| 400 | 38.59 ± 8.23 | 39.11 | 26.16 | 199 400 | 1.11 |
| 800 | 54.14 ± 15.61 | 50.84 | 28.60 | 399 800 | 2.24 |

Figuras: `figures/rastrigin_ga_convergencia.png` (melhor f × avaliações,
mediana e IQR das 20 sementes, por N) e `figures/rastrigin_ga_popsize.png`
(f final e tempo × N nos dois cenários).

### Interpretação

* **Populações pequenas (N = 20, 50)** convergem muito rápido (queda abrupta
  nas primeiras ~5 000 avaliações) e depois **estagnam**: a diversidade se
  perde e o AG fica preso em ótimos locais (muitas coordenadas em ±2, ±4).
  Gastar mais avaliações quase não ajuda. Além disso, com orçamento fixo elas
  são as mais lentas em tempo de parede (mais gerações ⇒ mais overhead de
  Python por avaliação).
* **Populações muito grandes (N = 800)** mantêm diversidade, mas com
  200 000 avaliações só fazem 250 gerações: **não convergem** dentro do
  orçamento (curva ainda em queda no fim). No cenário B (500 gerações) N = 800
  melhora para 54, mas a um custo 2× maior (≈ 2.2 s) que N = 400 e ainda pior que ele.
* **N = 200** é o ponto de equilíbrio: com o mesmo custo (200 000 avaliações)
  obtém o menor f médio (28.9), a menor mediana (27.4) e a melhor solução
  (8.87); seu tempo por execução empata com N = 400 como o menor do cenário A (≈ 0.5 s). N = 100 e
  N = 400 ficam próximos (≈ 38), N = 400 com menor variância porém sem chegar
  aos melhores valores.
* No cenário B o f final cai monotonicamente até N = 400, mas isso é
  confundido pelo custo: N = 400 gasta 2× as avaliações de N = 200. Comparado
  por avaliações gastas, o cenário A é o critério correto.

**N recomendado: 200** (≈ 1 000 gerações para 200 000 avaliações).

### Ablação no N recomendado (N = 200, 200 000 avaliações, 20 sementes)

| Variação (demais parâmetros padrão) | f médio ± desvio | melhor |
|---|---:|---:|
| padrão (σ=0.1, p_mut=1/n, k=2, 2 elites) | 28.86 ± 11.55 | 8.87 |
| sem elitismo | 187.55 ± 21.26 | 134.33 |
| 1 elite | 42.06 ± 14.47 | 14.40 |
| σ = 0.05 | 24.82 ± 9.58 | 11.99 |
| σ = 0.3 | 56.31 ± 13.11 | 34.22 |
| p_mut = 0.05 | 56.69 ± 12.89 | 30.11 |
| torneio k = 3 | 49.29 ± 11.85 | 23.56 |

* **Elitismo é essencial** com SBX η = 1: sem ele, o melhor indivíduo é
  frequentemente substituído por filhos muito distantes e o AG não converge.
* σ pequeno (0.05–0.1) é melhor; σ = 0.05 ficou ligeiramente melhor que 0.1,
  mas a diferença está dentro de um desvio padrão. Mutações maiores ou mais
  frequentes tiram indivíduos do fundo da bacia.
* Pressão seletiva maior (k = 3) acelera a perda de diversidade e piora o
  resultado.

## 5. Conclusão

O AG real (SBX η = 1 + mutação gaussiana σ = 0.1, p_mut = 1/n, torneio
binário, 2 elites) com **N = 200** e **200 000 avaliações** alcança
f = 28.86 ± 11.55 (melhor 8.87) em 20 sementes, isto é, a maioria das 50
coordenadas no ótimo global e algumas presas em ±2. Não alcança o ótimo
global f = 0 neste orçamento: a Rastrigin com n = 50 tem ~5^50 bacias e o SBX
η = 1, muito exploratório, dificulta o refinamento final. A memória do AG é
O(N·n) = 200 × 50 = 10 000 floats, contra O(n) de métodos de trajetória única
(comparação feita pelo agente 10).

Os valores por semente do N recomendado e a curva melhor-f × avaliações
(média e mediana, grade a cada 1 000 avaliações) estão em
`results/rastrigin_ga.json`, chave `comparacao`.

Reprodução: `.venv/bin/python -m src.parte2.run_ga_rastrigin` (≈ 4 min).
