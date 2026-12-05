# Parte 2.3 — Método de baixa memória para comparação com o AG (Rastrigin, n = 50)

Código: `src/parte2/rastrigin_sa.py` (executar com `.venv/bin/python src/parte2/rastrigin_sa.py`;
`--sem-ajuste` pula a etapa de ajuste). Função objetivo compartilhada com o AG: `src/parte2/rastrigin.py`.

```
f(x) = 10·n + Σ (x_i² − 10·cos(π·x_i)),   n = 50,   x_i ∈ [-5.12, 5.12],   mínimo global f(0) = 0
```

Saídas: `results/rastrigin_sa.json` (f final por semente, curva média de melhor f × avaliações,
grade de ajuste) e `figures/rastrigin_sa_convergencia.png`.

## 1. Escolha do método e justificativa

O enunciado pede "qualquer um dos métodos de busca que custam menos da memória e que foram
estudados em sala". Os métodos de solução única vistos em sala são Subida de Encosta, LRS, GRS e
Têmpera Simulada. Escolhemos:

- **Têmpera Simulada (SA) contínua** como método principal: é o único dos métodos de solução única
  que aceita pioras de forma controlada (critério de Metropolis), o que permite escapar dos
  muitos mínimos locais da Rastrigin. Em 50 dimensões, com mínimos locais em torno de cada inteiro
  par, Subida de Encosta e LRS ficam presas no primeiro vale.
- **LRS** como linha de base simples, exatamente como vista em sala, para mostrar o que acontece
  sem aceitação de pioras.

**Memória.** A SA guarda só a solução corrente `x`, o candidato `y` e a melhor solução `x_best`:
3 vetores de n reais, ou seja, **O(n)**: 3 · 50 · 8 B = **1.200 B**. A LRS guarda `x_best` e `y`:
2 · 50 · 8 B = **800 B**. O AG mantém uma população de N indivíduos (mais os filhos e o vetor de
aptidões), ou seja, **O(N·n)**. Com N = 100, por exemplo, são 100 · 50 · 8 B = 40 KB só para a
população, ~33× mais (≈ 67× contando a geração de filhos). O histórico de convergência é usado só para os
gráficos e não entra nessa conta.

**Orçamento.** Igual ao do AG: **200.000 avaliações da função objetivo** por execução
(1 avaliação inicial + 199.999 candidatos), sem parada antecipada.

## 2. Projeto dos algoritmos

### Têmpera Simulada (`sa_continuo`)
- `x0 ~ U(-5.12, 5.12)^n`.
- **Perturbação:** sorteia `k_coords` coordenadas e soma `N(0, σ_t)` a cada uma
  (`k_coords=None` ⇒ todas as coordenadas, a versão "de sala"); o candidato fora do domínio é
  recortado para o limite (mesma restrição caixa da Parte 1).
- **Aceitação (Metropolis):** se Δ = f(y) − f(x) ≤ 0, aceita; senão aceita com probabilidade
  exp(−Δ/T). A melhor solução já vista é guardada à parte.
- **Resfriamento geométrico por avaliação:** T ← α·T, com α = (T_final/T0)^(1/200000), de modo que
  T vai de T0 a T_final ao longo do orçamento.
- **Passo decrescente:** σ também decai geometricamente de σ0 até σ_final, explorando no início
  (saltos entre vales) e refinando no fim.

### LRS (`lrs_continuo`)
`x0 ~ U(-5.12, 5.12)^n`; candidato `y = x_best + N(0, σ)` em todas as coordenadas, recortado ao
domínio; aceita somente se `f(y) < f(x_best)`.

## 3. Ajuste de hiperparâmetros

Grade curta com **orçamento reduzido (50.000 avaliações)** e **sementes 100, 101 e 102**, que
não são as do experimento final (0 a 9), para não ajustar no conjunto de teste. Os valores são
a média ± desvio do melhor f nas 3 sementes (todos em `results/rastrigin_sa.json`, chave `ajuste`).

**Etapa 1: perturbação e temperatura inicial** (T_final = 1e-6, σ_final = 0.01). Melhor
média por combinação (k_coords, σ0), variando T0 ∈ {0.3, 1, 10, 50}:

| k_coords | σ0 = 0.3 | σ0 = 1.0 | σ0 = 2.0 | σ0 = 3.0 |
|---|---|---|---|---|
| todas (50) | 187.2 | 204.2 | 197.7 | 186.0 |
| 1 | 300.6 | 37.9 | **7.1e-05** (T0 = 0.3) / **8.0e-05** (T0 = 1) | 7.2e-05 (T0 = 0.3) |
| 3 | 227.4 | 73.2 | 31.4 | 20.9 |

Conclusões:
- Perturbar **todas** as 50 coordenadas de uma vez (versão de sala) é ruim: quase todo salto
  que muda o vale de uma coordenada também piora as outras 49, e a SA estaciona em f ≈ 190.
- Perturbar **uma coordenada por vez** com **σ0 ≥ 2** faz a diferença. O passo precisa ser
  grande o bastante para cruzar a barreira entre vales vizinhos (os mínimos locais de
  `x² − 10cos(πx)` ficam perto dos inteiros pares, separados por ~2 unidades).
- **T0 pequeno (0.3 a 1)** funciona melhor. Com T0 ≥ 10, a temperatura passa muito tempo alta, a
  busca vira passeio aleatório e sobra pouco orçamento para o resfriamento. Entre T0 = 0.3 e
  T0 = 1 a diferença é desprezível. Ficamos com **T0 = 1**, que é mais conservador
  (mais exploração no início).

**Etapa 2: fim do resfriamento** (k = 1, σ0 = 2, T0 = 1):

| T_final \ σ_final | 0.05 | 0.01 |
|---|---|---|
| 1e-3 | 2.4e-02 | 1.6e-02 |
| 1e-4 | 3.5e-03 | 2.1e-03 |
| 1e-5 | 8.5e-04 | 2.8e-04 |
| 1e-6 | 5.1e-04 | **8.0e-05** |

Com T_final alto, a SA ainda aceita pioras pequenas no fim e fica "vibrando" em volta de x = 0
(energia residual ≈ n·T/2). Baixar T_final e σ_final melhora o refinamento final.

**LRS:** σ ∈ {0.01, 0.03, 0.1, 0.3, 1.0} → 396, **393**, 407, 465, 496. Escolhido **σ = 0.03**. A
diferença entre os valores é pequena porque a LRS sempre para no primeiro mínimo local.

**Configuração final:** SA com `k_coords=1, T0=1, T_final=1e-6 (α ≈ 0.999931), σ0=2, σ_final=0.01`;
LRS com `σ=0.03`.

## 4. Resultados (10 execuções, sementes 0 a 9, 200.000 avaliações cada)

| Método | Média f | Desvio | Melhor | Pior | Mediana | Tempo médio (s) | Memória aprox. |
|---|---|---|---|---|---|---|---|
| **SA (k=1)** | **2.99e-05** | 5.2e-06 | 1.96e-05 | 3.62e-05 | 3.05e-05 | 2.57 | 1.200 B (3·n floats) |
| LRS (σ=0.03) | 384.48 | 32.11 | 334.69 | 432.65 | 379.85 | 1.51 | 800 B (2·n floats) |

f final por semente:

| Semente | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| SA (×1e-5) | 3.56 | 3.30 | 2.61 | 3.33 | 3.44 | 3.62 | 2.47 | 2.81 | 2.80 | 1.96 |
| LRS | 385.68 | 365.94 | 354.38 | 350.40 | 374.01 | 416.88 | 420.97 | 409.18 | 334.69 | 432.65 |

(Os tempos foram medidos em Python puro com numpy, com outros processos rodando na mesma máquina, e
servem só como ordem de grandeza.)

![Convergência](../figures/rastrigin_sa_convergencia.png)

Na figura (média ± desvio de 10 execuções, eixo y em escala log), a SA desce de ~900 para ~20
nas primeiras ~5.000 avaliações (fase quente, com saltos entre vales). Depois a queda é
log-linear até ~3e-5, enquanto T e σ diminuem. A LRS converge em ~1.000 avaliações para um mínimo
local (f ≈ 384) e não sai mais dele.

## 5. Discussão para a comparação com o AG

- **Qualidade:** a SA de uma coordenada por vez **chegou ao mínimo global em todas as 10 execuções**
  (todas as coordenadas no vale de x = 0, com f ≈ 3e-5, erro residual só de precisão contínua), com
  variância muito baixa. A LRS, sem mecanismo para escapar de mínimos locais, termina em f ≈ 384.
- **Memória:** SA = O(n) (1,2 KB) contra AG = O(N·n). Com o mesmo número de avaliações, a SA usa
  memória dezenas de vezes menor.
- **Ressalva honesta:** parte do sucesso da SA vem de a Rastrigin ser **separável** (soma de termos
  independentes por coordenada). Perturbar uma coordenada por vez aproveita isso diretamente: cada
  passo decide o vale de uma única variável sem atrapalhar as outras. Em funções não separáveis
  (com variáveis acopladas, ou rotacionadas) essa vantagem diminui, e o cruzamento do AG pode
  compensar. A mesma SA perturbando todas as coordenadas (versão "de sala") parou em f ≈ 190 na
  etapa de ajuste.
