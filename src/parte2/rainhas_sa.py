"""Parte 2.1 — Problema das 8 rainhas resolvido com Têmpera Simulada (Simulated Annealing).

Representação (conforme o enunciado):
  * colunas numeradas da esquerda para a direita (1..8);
  * linhas numeradas de forma decrescente de cima para baixo (linha 8 no topo,
    linha 1 na base);
  * uma rainha por coluna; o candidato é um vetor x de 8 inteiros em {1..8},
    em que o índice é a coluna e o valor é a linha. Ex.: x = [5 1 4 2 6 1 4 7].

Aptidão: f(x) = 28 - h(x), em que h(x) é o número de pares de rainhas que se
atacam (há C(8,2) = 28 pares possíveis). Trata-se de um problema de
MAXIMIZAÇÃO: o ótimo global é f(x) = 28 (nenhum par se atacando).

Nenhuma biblioteca com implementação pronta de meta-heurística é usada; numpy
serve apenas para o gerador de números aleatórios e matplotlib para figuras.

Execução (a partir da raiz do repositório):
    .venv/bin/python -m src.parte2.rainhas_sa
"""
import json
import math
import time
from pathlib import Path

import numpy as np

N = 8
PARES = N * (N - 1) // 2  # 28
F_OTIMO = float(PARES)  # 28.0

RAIZ = Path(__file__).resolve().parents[2]
DIR_FIG = RAIZ / "figures"
DIR_RES = RAIZ / "results"

# Hiperparâmetros do projeto (justificados em results/rainhas.md)
SEED = 42
P_ACEITE_INICIAL = 0.8   # prob. desejada de aceitar uma piora "média" no início
ALFA = 0.995             # decaimento geométrico T_{k+1} = ALFA * T_k
K_VIZ = 3                # perturbação: rainha move-se no máximo ±K_VIZ linhas
MAX_IT = 5000            # critério de parada por número máximo de iterações


# --------------------------------------------------------------------------
# 1) Função de aptidão
# --------------------------------------------------------------------------
def h(x):
    """Número de pares de rainhas que se atacam (mesma linha ou mesma diagonal).
    Rainhas em colunas distintas por construção, então não há ataque vertical."""
    ataques = 0
    for i in range(N):
        xi = x[i]
        for j in range(i + 1, N):
            d = xi - x[j]
            if d == 0 or abs(d) == j - i:
                ataques += 1
    return ataques


def f(x):
    """Aptidão f(x) = 28 - h(x). Recebe vetor de 8 componentes e devolve um real."""
    return float(PARES - h(x))


# --------------------------------------------------------------------------
# 4) Perturbação controlada
# --------------------------------------------------------------------------
def perturbar(x, rng, k=K_VIZ):
    """Gera um vizinho movendo UMA rainha (coluna sorteada) para outra linha
    distante no máximo ±k da atual (respeitando 1..8). Não acessa todo o espaço
    de estados: cada vizinhança tem no máximo 8 * 2k = 48 candidatos (k = 3) dentre os
    8^8 = 16.777.216 estados possíveis."""
    y = list(x)
    c = int(rng.integers(N))
    opcoes = [r for r in range(x[c] - k, x[c] + k + 1) if 1 <= r <= N and r != x[c]]
    y[c] = int(opcoes[rng.integers(len(opcoes))])
    return y


def estado_aleatorio(rng):
    return [int(v) for v in rng.integers(1, N + 1, size=N)]


# --------------------------------------------------------------------------
# 2) Temperatura inicial
# --------------------------------------------------------------------------
def temperatura_inicial(rng, amostras=2000, p0=P_ACEITE_INICIAL):
    """Estima T0 a partir de uma amostra de pioras |Δf| em perturbações de
    estados aleatórios, de modo que exp(-Δ_médio / T0) = p0 (critério clássico
    de Kirkpatrick/Johnson: no início aceita-se ~80% das pioras típicas)."""
    pioras = []
    for _ in range(amostras):
        x = estado_aleatorio(rng)
        d = f(perturbar(x, rng)) - f(x)
        if d < 0:
            pioras.append(-d)
    delta_medio = float(np.mean(pioras))
    return -delta_medio / math.log(p0), delta_medio


# --------------------------------------------------------------------------
# Têmpera simulada (3: escalonamento geométrico; 5: critério de parada)
# --------------------------------------------------------------------------
def tempera_simulada(T0, rng, alfa=ALFA, max_it=MAX_IT, k=K_VIZ, historico=False):
    """Executa uma rodada de SA (maximização). Para quando f = 28 ou ao atingir
    max_it iterações. Devolve dicionário com a melhor solução e contadores."""
    x = estado_aleatorio(rng)
    fx = f(x)
    n_aval = 1
    melhor, f_melhor = list(x), fx
    T = T0
    hist_f, hist_T, hist_fm = [fx], [T], [fx]
    it = 0
    while it < max_it and f_melhor < F_OTIMO:
        it += 1
        y = perturbar(x, rng, k)
        fy = f(y)
        n_aval += 1
        delta = fy - fx  # > 0 é melhora (maximização)
        if delta >= 0 or rng.random() < math.exp(delta / T):
            x, fx = y, fy
            if fx > f_melhor:
                melhor, f_melhor = list(x), fx
        T = alfa * T
        if historico:
            hist_f.append(fx)
            hist_T.append(T)
            hist_fm.append(f_melhor)
    res = {"x": melhor, "f": f_melhor, "iteracoes": it, "avaliacoes": n_aval,
           "sucesso": f_melhor == F_OTIMO}
    if historico:
        res.update(hist_f=hist_f, hist_T=hist_T, hist_fm=hist_fm)
    return res


# --------------------------------------------------------------------------
# Coleta das 92 soluções
# --------------------------------------------------------------------------
def coletar_92(T0, rng, alvo=92, max_rodadas=100000):
    """Repete o SA até encontrar `alvo` soluções distintas."""
    distintas = {}           # tupla -> índice da rodada em que apareceu
    contagem = {}            # tupla -> nº de vezes em que foi encontrada
    progresso = []           # nº de distintas após cada rodada
    rod = sucessos = dup = falhas = it_tot = aval_tot = 0
    t0 = time.perf_counter()
    while len(distintas) < alvo and rod < max_rodadas:
        rod += 1
        r = tempera_simulada(T0, rng)
        it_tot += r["iteracoes"]
        aval_tot += r["avaliacoes"]
        if r["sucesso"]:
            sucessos += 1
            chave = tuple(r["x"])
            contagem[chave] = contagem.get(chave, 0) + 1
            if chave in distintas:
                dup += 1
            else:
                distintas[chave] = rod
        else:
            falhas += 1
        progresso.append(len(distintas))
    tempo = time.perf_counter() - t0
    return {
        "solucoes": sorted(distintas),
        "rodada_descoberta": {"".join(map(str, s)): distintas[s] for s in sorted(distintas)},
        "contagem": {"".join(map(str, s)): contagem[s] for s in sorted(contagem)},
        "progresso": progresso,
        "rodadas": rod, "sucessos": sucessos, "duplicatas": dup, "falhas": falhas,
        "iteracoes_totais": it_tot, "avaliacoes_totais": aval_tot, "tempo_s": tempo,
    }


def sensibilidade(T0, seed=SEED + 1, rodadas=200, alfas=(0.99, 0.995, 0.999), ks=(1, 2, 3, 7)):
    """Estudo auxiliar de sensibilidade (justifica a escolha de ALFA e K_VIZ):
    taxa de sucesso e custo médio (iterações por solução ótima) para cada par."""
    tabela = []
    for a in alfas:
        for k in ks:
            rng = np.random.default_rng(seed)
            rs = [tempera_simulada(T0, rng, alfa=a, k=k) for _ in range(rodadas)]
            taxa = float(np.mean([r["sucesso"] for r in rs]))
            it = float(np.mean([r["iteracoes"] for r in rs]))
            tabela.append({"alfa": a, "k": k, "taxa_sucesso": taxa, "iteracoes_medias": it,
                           "iteracoes_por_sucesso": it / taxa if taxa else None})
    return tabela


def forca_bruta_backtracking():
    """APENAS PARA VERIFICAÇÃO: enumera por backtracking todas as soluções das
    8 rainhas (não faz parte do método de otimização)."""
    sols = []

    def rec(parcial):
        c = len(parcial)
        if c == N:
            sols.append(tuple(parcial))
            return
        for r in range(1, N + 1):
            if all(r != p and abs(r - p) != c - i for i, p in enumerate(parcial)):
                parcial.append(r)
                rec(parcial)
                parcial.pop()

    rec([])
    return sorted(sols)


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
def fig_convergencia(run, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    it = np.arange(len(run["hist_f"]))
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(it, run["hist_f"], color="#1f77b4", lw=1, label="f(x) corrente")
    ax1.plot(it, run["hist_fm"], color="#2ca02c", lw=1.8, label="melhor f até a iteração")
    ax1.axhline(F_OTIMO, color="gray", ls="--", lw=0.8)
    ax1.set_xlabel("Iteração")
    ax1.set_ylabel("Aptidão f(x) = 28 − h(x)")
    ax1.set_ylim(min(run["hist_f"]) - 1, F_OTIMO + 0.8)
    ax2 = ax1.twinx()
    ax2.plot(it, run["hist_T"], color="#d62728", lw=1.2, label="temperatura T")
    ax2.set_ylabel("Temperatura T")
    l1, n1 = ax1.get_legend_handles_labels()
    l2, n2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, n1 + n2, loc="center right")
    ax1.set_title(f"8 rainhas — Têmpera Simulada (uma rodada, {run['iteracoes']} iterações)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def fig_tabuleiro(x, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5.8))
    for c in range(N):          # coluna 1..8 → x = c
        for r in range(N):      # linha 1..8 → y = r (linha 8 no topo)
            cor = "#f0d9b5" if (c + r) % 2 else "#b58863"
            ax.add_patch(plt.Rectangle((c, r), 1, 1, color=cor))
    for c, linha in enumerate(x):
        ax.text(c + 0.5, linha - 1 + 0.5, "♛", ha="center", va="center",
                fontsize=30, color="black")
    ax.set_xlim(0, N)
    ax.set_ylim(0, N)
    ax.set_xticks(np.arange(N) + 0.5)
    ax.set_xticklabels(range(1, N + 1))
    ax.set_yticks(np.arange(N) + 0.5)
    ax.set_yticklabels(range(1, N + 1))
    ax.set_xlabel("Coluna (índice do vetor)")
    ax.set_ylabel("Linha (valor do componente)")
    ax.set_aspect("equal")
    ax.set_title(f"x = [{' '.join(map(str, x))}]   f(x) = {f(x):.0f}")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def fig_progresso(col, esperado_uniforme, p_suc, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prog = col["progresso"]
    rod = np.arange(1, len(prog) + 1)
    # curva esperada se cada rodada tivesse sucesso com prob. p_suc e, quando bem-
    # sucedida, sorteasse uniformemente 1 das 92 soluções
    esperado = 92 * (1 - (1 - p_suc / 92) ** rod)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(rod, prog, lw=1.8, label="SA (observado)")
    ax.plot(rod, esperado, ls="--", color="gray", label=f"esperado se uniforme: 92·(1−(1−p/92)^n), p = {p_suc:.3f}")
    ax.axhline(92, color="black", lw=0.6)
    ax.axvline(esperado_uniforme, color="orange", ls=":", label=f"92·H₉₂/p ≈ {esperado_uniforme:.0f} rodadas")
    ax.set_xlabel("Número de rodadas do SA")
    ax.set_ylabel("Soluções distintas encontradas")
    ax.set_title(f"Coleta das 92 soluções — {col['rodadas']} rodadas")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Principal
# --------------------------------------------------------------------------
def main():
    DIR_FIG.mkdir(exist_ok=True)
    DIR_RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    # exemplo do enunciado
    ex = [5, 1, 4, 2, 6, 1, 4, 7]
    print(f"Exemplo do enunciado x = {ex}: h = {h(ex)}, f = {f(ex)}")

    T0, delta_medio = temperatura_inicial(rng)
    print(f"T0 = {T0:.4f}  (|Δf| médio de pioras = {delta_medio:.4f}, p0 = {P_ACEITE_INICIAL})")
    T_final = T0 * ALFA ** MAX_IT
    it_T_1pct = math.log(0.01) / math.log(ALFA)

    # uma rodada com histórico para a figura de convergência
    run = tempera_simulada(T0, rng, historico=True)
    print(f"Rodada exemplo: f = {run['f']}, iterações = {run['iteracoes']}, x = {run['x']}")
    fig_convergencia(run, DIR_FIG / "rainhas_convergencia.png")
    fig_tabuleiro(run["x"], DIR_FIG / "rainhas_tabuleiro.png")

    # coleta das 92
    col = coletar_92(T0, rng)
    H92 = sum(1 / i for i in range(1, 93))
    esperado = 92 * H92
    print(f"Distintas: {len(col['solucoes'])} em {col['rodadas']} rodadas "
          f"(sucessos {col['sucessos']}, duplicatas {col['duplicatas']}, falhas {col['falhas']})")
    print(f"Iterações totais: {col['iteracoes_totais']}, avaliações de f: {col['avaliacoes_totais']}, "
          f"tempo: {col['tempo_s']:.2f} s")
    print(f"Esperado (coletor de cupons, uniforme): 92·H92 = {esperado:.1f} rodadas bem-sucedidas")
    p_suc = col["sucessos"] / col["rodadas"]
    esperado_rodadas = esperado / p_suc
    freq = np.array(list(col["contagem"].values()))
    print(f"Taxa de sucesso p = {p_suc:.4f}; rodadas esperadas se uniforme = 92·H92/p = {esperado_rodadas:.1f}")
    print(f"Frequência por solução: min {freq.min()}, máx {freq.max()}, média {freq.mean():.2f}, "
          f"desvio {freq.std():.2f} (uniforme ~ Poisson: desvio ≈ {np.sqrt(freq.mean()):.2f})")
    fig_progresso(col, esperado_rodadas, p_suc, DIR_FIG / "rainhas_92_progresso.png")

    # sensibilidade de alfa e k (estudo auxiliar)
    sens = sensibilidade(T0)
    for linha in sens:
        print("  sens:", linha)

    # verificação independente
    ref = forca_bruta_backtracking()
    confere = [tuple(s) for s in col["solucoes"]] == ref
    todas_validas = all(f(s) == F_OTIMO for s in col["solucoes"])
    print(f"Backtracking: {len(ref)} soluções; conjunto coincide com o do SA: {confere}")

    # frequência de cada solução entre os sucessos não é guardada; estatísticas de esforço
    sucesso_it_medio = col["iteracoes_totais"] / col["rodadas"]

    saida = {
        "parametros": {"seed": SEED, "T0": T0, "delta_medio_pioras": delta_medio,
                       "p_aceite_inicial": P_ACEITE_INICIAL, "alfa": ALFA, "k_vizinhanca": K_VIZ,
                       "max_iteracoes": MAX_IT, "T_final_teorica": T_final,
                       "iteracoes_ate_T_1pct_de_T0": it_T_1pct},
        "exemplo_enunciado": {"x": ex, "h": h(ex), "f": f(ex)},
        "rodada_exemplo": {k: run[k] for k in ("x", "f", "iteracoes", "avaliacoes", "sucesso")},
        "custo_92": {k: col[k] for k in ("rodadas", "sucessos", "duplicatas", "falhas",
                                         "iteracoes_totais", "avaliacoes_totais", "tempo_s")},
        "iteracoes_medias_por_rodada": sucesso_it_medio,
        "coletor_cupons": {"H92": H92, "sucessos_esperados_uniforme": esperado,
                           "taxa_sucesso": p_suc, "rodadas_esperadas_uniforme": esperado_rodadas,
                           "freq_min": int(freq.min()), "freq_max": int(freq.max()),
                           "freq_media": float(freq.mean()), "freq_desvio": float(freq.std())},
        "contagem_por_solucao": col["contagem"],
        "verificacao_backtracking": {"n_solucoes": len(ref), "conjunto_coincide": confere,
                                     "todas_f_28": todas_validas},
        "sensibilidade": sens,
        "rodada_descoberta": col["rodada_descoberta"],
        "progresso": col["progresso"],
        "solucoes": [list(s) for s in col["solucoes"]],
    }
    with open(DIR_RES / "rainhas.json", "w", encoding="utf-8") as fp:
        json.dump(saida, fp, ensure_ascii=False, indent=1)
    return saida


if __name__ == "__main__":
    main()
