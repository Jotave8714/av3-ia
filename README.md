# AV3 — Inteligência Artificial (UNIFOR): Busca/Otimização Meta-heurística

Implementações próprias, sem bibliotecas com os métodos prontos, de:

- **Parte 1:** Hill Climbing (HC), Busca Local Aleatória (LRS) e Busca Aleatória Global (GRS) em seis funções contínuas 2D;
- **Parte 2.1:** Têmpera Simulada (SA) para o problema das 8 rainhas, incluindo a obtenção das 92 soluções;
- **Parte 2.2:** Algoritmo Genético (AG) para o caixeiro-viajante 3D (drone);
- **Parte 2.3:** AG não canônico (SBX com η = 1 e mutação gaussiana) comparado com a SA contínua e a LRS na função de Rastrigin com n = 50.

Bibliotecas usadas: apenas **NumPy** (vetores e números aleatórios) e **Matplotlib** (gráficos).

## Estrutura

```
data/        CaixeiroGruposGA.csv (pontos do caixeiro-viajante)
src/parte1/  funcoes.py (f1..f6), algoritmos.py (HC, LRS, GRS), experimento.py (R rodadas + moda),
             run_p1_p2.py, run_p3_p4.py, run_p5_p6.py (experimentos por par de problemas)
src/parte2/  rainhas_sa.py (8 rainhas), tsp_ga.py (AG do caixeiro), tsp_analise.py (moda de gerações e elitismo),
             rastrigin.py (função objetivo comum), ga_rastrigin.py + run_ga_rastrigin.py (AG não canônico),
             rastrigin_sa.py (SA contínua e LRS), comparacao_rastrigin.py (figura AG x SA x LRS)
results/     tabelas e análises (*.md) e dados brutos (*.json) de cada experimento
figures/     figuras (*.png) usadas no relatório
relatorio/   relatorio.tex (LaTeX) e relatorio.pdf
requirements/ enunciado do trabalho (PDF)
```

## Configuração do ambiente

Com [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv
uv pip install --python .venv/bin/python numpy matplotlib
```

Sem o uv: `python3 -m venv .venv && .venv/bin/pip install numpy matplotlib`.

## Como executar

Todos os comandos devem ser rodados **a partir da raiz do repositório**. As sementes são fixas, então os resultados são reprodutíveis.
Cada script grava `results/*.md`, `results/*.json` e `figures/*.png`.

| Parte | Comando | Tempo aprox. |
|---|---|---|
| 1 — problemas 1 e 2 | `.venv/bin/python -m src.parte1.run_p1_p2` | minutos |
| 1 — problemas 3 e 4 | `.venv/bin/python -m src.parte1.run_p3_p4` | minutos |
| 1 — problemas 5 e 6 | `.venv/bin/python -m src.parte1.run_p5_p6` | minutos |
| 2.1 — 8 rainhas | `.venv/bin/python -m src.parte2.rainhas_sa` | ≈ 16 s para as 92 soluções, mais o estudo de sensibilidade |
| 2.2 — caixeiro (experimento de referência) | `.venv/bin/python -m src.parte2.tsp_ga` | segundos |
| 2.2 — moda de gerações e elitismo | `.venv/bin/python -m src.parte2.tsp_analise` | ≈ 4,5 min (8 núcleos) |
| 2.3 — AG não canônico (tamanho da população) | `.venv/bin/python -m src.parte2.run_ga_rastrigin` | ≈ 4 min |
| 2.3 — SA contínua e LRS | `.venv/bin/python -m src.parte2.rastrigin_sa` (`--sem-ajuste` pula o ajuste) | minutos |
| 2.3 — figura comparativa | `.venv/bin/python -m src.parte2.comparacao_rastrigin` | segundos (lê os JSON) |

O relatório pode ser compilado no Overleaf (pdfLaTeX) ou localmente com `cd relatorio && tectonic relatorio.tex`.
O `\graphicspath` aponta para `../figures/`. No Overleaf, envie a pasta `figures/` junto com o `.tex`.

## Itens do enunciado → arquivos

| Item do enunciado | Implementação | Resultados / figuras |
|---|---|---|
| Parte 1: HC (início no limite inferior, \|x_best − y\| ≤ ε), LRS (0 < σ < 1), GRS; restrição caixa; máx. 1000 iterações + parada antecipada t | `src/parte1/algoritmos.py`, `src/parte1/funcoes.py` | — |
| Parte 1: 100 rodadas, tabela da moda, menor ε/σ que encontra o ótimo (problemas 1–2) | `src/parte1/run_p1_p2.py` | `results/parte1_p1_p2.md`, `figures/p1_*.png`, `figures/p2_*.png` |
| Idem, problemas 3–4 | `src/parte1/run_p3_p4.py` | `results/parte1_p3_p4.md`, `figures/p3_*.png`, `figures/p4_*.png` |
| Idem, problemas 5–6 (com ótimo de referência por grade) | `src/parte1/run_p5_p6.py` | `results/parte1_p5_p6.md`, `figures/p5_*.png`, `figures/p6_*.png` |
| 2.1: f(x) = 28 − h(x) (maximização), T0, decaimento, perturbação controlada, parada | `src/parte2/rainhas_sa.py` | `results/rainhas.md`, `figures/rainhas_convergencia.png`, `figures/rainhas_tabuleiro.png` |
| 2.1: as 92 soluções e o custo computacional | `src/parte2/rainhas_sa.py` (`coletar_92`) | `results/rainhas.md`, `figures/rainhas_92_progresso.png` |
| 2.2: Npontos, N, gerações, torneio, recombinação de dois pontos sem repetição, mutação por troca a 1%, parada | `src/parte2/tsp_ga.py` | `results/tsp_ga.md`, `figures/tsp_rota_3d.png`, `figures/tsp_convergencia.png` |
| 2.2: moda de gerações e necessidade de elitismo | `src/parte2/tsp_analise.py` | `results/tsp_analise.md`, `figures/tsp_hist_geracoes.png`, `figures/tsp_elitismo*.png` |
| 2.3: AG não canônico (SBX η = 1, mutação gaussiana) e tamanho da população | `src/parte2/ga_rastrigin.py`, `src/parte2/run_ga_rastrigin.py` | `results/rastrigin_ga.md`, `figures/rastrigin_ga_*.png` |
| 2.3: método de baixa memória (SA contínua e LRS) e comparação | `src/parte2/rastrigin_sa.py`, `src/parte2/comparacao_rastrigin.py` | `results/rastrigin_sa.md`, `figures/rastrigin_sa_convergencia.png`, `figures/rastrigin_comparacao.png` |
| Relatório (título, resumo, introdução, metodologia, resultados, conclusões, referências) | `relatorio/relatorio.tex` | `relatorio/relatorio.pdf` |

## Observações

- **Moda em problemas contínuos:** as soluções são arredondadas antes do cálculo da moda. A resolução foi escolhida por problema: 1 casa decimal nos problemas 1 e 3–6 e 2 casas no problema 2. A paciência t da parada antecipada também varia: 100 (P1–P2), 300 (P3–P4) e 500 (P5–P6). A justificativa está na Metodologia do relatório.
- **Caixeiro-viajante:** a regra de "ótimo aceitável" do slide 31/61 não estava disponível. Usou-se um critério de estagnação: 300 gerações sem melhora relativa maior que 0,1%.
- **Rastrigin (Parte 2.3):** a função foi implementada exatamente como no enunciado, com cos(π·xᵢ), no domínio [−5,12; 5,12]ⁿ.
