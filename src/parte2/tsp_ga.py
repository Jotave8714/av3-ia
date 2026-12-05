"""Parte 2.2 - Caixeiro viajante 3D (drone) resolvido com Algoritmo Genético.

Representação: cada cromossomo é uma permutação dos índices 0..k-1 dos pontos
(a origem/base do drone NÃO entra no cromossomo; a rota sempre sai da origem,
visita todos os pontos na ordem do cromossomo e volta à origem).

Operadores (implementados do zero, sem bibliotecas de AG/TSP):
- seleção por torneio;
- recombinação de dois pontos para permutações (variação estilo OX): o trecho
  entre dois cortes aleatórios do pai 1 é propagado ao filho nas mesmas
  posições; as posições restantes são preenchidas, da esquerda para a direita,
  com os genes do pai 2 na ordem em que aparecem, sem repetição;
- mutação (prob. 1% por filho): troca (swap) de dois genes do mesmo cromossomo.

Critério de parada: max_geracoes OU "ótimo aceitável" (ver `ga_tsp`).

Uso:  python -m src.parte2.tsp_ga
"""
import json
import os
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV_PADRAO = os.path.join(RAIZ, "data", "CaixeiroGruposGA.csv")


# ----------------------------------------------------------------------------
# Dados e função custo
# ----------------------------------------------------------------------------
def carregar_pontos(caminho=CSV_PADRAO, n_por_regiao=40, seed=0):
    """Lê o CSV (x, y, z, grupo).

    A linha do grupo 0 é a origem/base do drone (no arquivo é (0,0,0)).
    Os grupos 1..4 são as regiões, com 40 pontos cada. Se `n_por_regiao` < 40,
    faz uma subamostragem determinística (controlada por `seed`) em cada região.
    Exige 30 < n_por_regiao < 60 (enunciado) e n_por_regiao <= pontos disponíveis.

    Retorna (origem ndarray(3,), pontos ndarray(k,3), grupos ndarray(k,) int).
    """
    if not os.path.isabs(caminho) and not os.path.exists(caminho):
        caminho = os.path.join(RAIZ, caminho)
    dados = np.loadtxt(caminho, delimiter=",")
    grp = dados[:, 3].astype(int)
    origens = dados[grp == 0, :3]
    if len(origens) != 1:
        raise ValueError(f"esperava 1 linha do grupo 0 (origem), achei {len(origens)}")
    origem = origens[0]
    if not 30 < n_por_regiao < 60:
        raise ValueError("enunciado exige 30 < Npontos < 60 por região")
    rng = np.random.default_rng(seed)
    P, G = [], []
    for g in sorted(set(grp) - {0}):
        idx = np.flatnonzero(grp == g)
        if n_por_regiao > len(idx):
            raise ValueError(f"região {g} tem só {len(idx)} pontos (< {n_por_regiao})")
        if n_por_regiao < len(idx):
            idx = np.sort(rng.choice(idx, n_por_regiao, replace=False))
        P.append(dados[idx, :3])
        G.append(np.full(len(idx), g))
    return origem, np.vstack(P), np.concatenate(G)


def matriz_distancias(origem, pontos):
    """Matriz (k+1)x(k+1) de distâncias euclidianas 3D; índice 0 = origem."""
    todos = np.vstack([origem, pontos])
    dif = todos[:, None, :] - todos[None, :, :]
    return np.sqrt((dif ** 2).sum(-1))


def custo_rota(rota, origem, pontos):
    """Comprimento da rota fechada origem -> pontos[rota] -> origem (euclid. 3D)."""
    seq = np.vstack([origem, pontos[np.asarray(rota)], origem])
    return float(np.sqrt((np.diff(seq, axis=0) ** 2).sum(1)).sum())


def _custos_pop(pop, D):
    """Custo vetorizado de toda a população usando a matriz D (origem = 0)."""
    p = pop + 1  # desloca: índice 0 de D é a origem
    return D[0, p[:, 0]] + D[p[:, :-1], p[:, 1:]].sum(1) + D[p[:, -1], 0]


# ----------------------------------------------------------------------------
# Operadores genéticos
# ----------------------------------------------------------------------------
def torneio(custos, n_sel, tam_torneio, rng):
    """Seleção por torneio: sorteia `tam_torneio` indivíduos e fica com o de menor custo.
    Retorna `n_sel` índices selecionados."""
    comp = rng.integers(0, len(custos), size=(n_sel, tam_torneio))
    return comp[np.arange(n_sel), np.argmin(custos[comp], axis=1)]


def crossover_dois_pontos_perm(p1, p2, rng):
    """Recombinação de dois pontos para permutações (variação OX).

    1. sorteia dois cortes a < b;
    2. o filho recebe p1[a:b] nas mesmas posições;
    3. as demais posições (da esquerda p/ direita) recebem os genes de p2 na
       ordem em que aparecem em p2, pulando os que já estão no trecho copiado.
    Gera dois filhos (papéis dos pais invertidos)."""
    k = len(p1)
    a, b = np.sort(rng.choice(k + 1, 2, replace=False))

    def filho(pa, pb):
        f = np.empty(k, dtype=pa.dtype)
        trecho = pa[a:b]
        f[a:b] = trecho
        presente = np.zeros(k, dtype=bool)
        presente[trecho] = True
        resto = pb[~presente[pb]]          # genes de pb na ordem, sem repetição
        f[:a] = resto[:a]
        f[b:] = resto[a:]
        return f

    return filho(p1, p2), filho(p2, p1)


def mutacao_swap(c, rng):
    """Troca dois genes (posições distintas) do mesmo cromossomo (in-place)."""
    i, j = rng.choice(len(c), 2, replace=False)
    c[i], c[j] = c[j], c[i]
    return c


def eh_permutacao(c, k):
    return len(c) == k and np.array_equal(np.sort(c), np.arange(k))


# ----------------------------------------------------------------------------
# Referência (baseline) para o critério de "ótimo aceitável"
# ----------------------------------------------------------------------------
def _two_opt(rota, D):
    """2-opt (primeira melhoria) sobre a rota fechada com origem (índices de D)."""
    r = np.concatenate([[0], np.asarray(rota) + 1, [0]])
    n = len(r)
    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(1, n - 2):
            a, b = r[i - 1], r[i]
            j = np.arange(i + 1, n - 1)
            c, d = r[j], r[j + 1]
            ganho = D[a, b] + D[c, d] - D[a, c] - D[b, d]
            m = np.argmax(ganho)
            if ganho[m] > 1e-9:
                jj = j[m]
                r[i:jj + 1] = r[i:jj + 1][::-1]
                melhorou = True
    return r[1:-1] - 1


def custo_referencia(origem, pontos, n_inicios=10, seed=0):
    """Custo de referência: melhor de `n_inicios` execuções de 2-opt partindo
    de rotas do vizinho mais próximo (início na origem + inícios aleatórios).
    Não é o ótimo exato, mas é uma boa estimativa (heurística clássica)."""
    D = matriz_distancias(origem, pontos)
    k = len(pontos)
    rng = np.random.default_rng(seed)
    melhor, melhor_rota = np.inf, None
    for t in range(n_inicios):
        # vizinho mais próximo começando no ponto mais próximo da origem (t=0)
        # ou em um ponto aleatório (t>0)
        atual = int(np.argmin(D[0, 1:])) if t == 0 else int(rng.integers(k))
        visit = np.zeros(k, bool)
        rota = [atual]
        visit[atual] = True
        for _ in range(k - 1):
            dist = D[atual + 1, 1:].copy()
            dist[visit] = np.inf
            atual = int(np.argmin(dist))
            visit[atual] = True
            rota.append(atual)
        rota = _two_opt(np.array(rota), D)
        c = custo_rota(rota, origem, pontos)
        if c < melhor:
            melhor, melhor_rota = c, rota
    return melhor, melhor_rota


# ----------------------------------------------------------------------------
# Algoritmo genético
# ----------------------------------------------------------------------------
CRITERIO_PADRAO = {"paciencia": 300, "tol": 1e-3}


def ga_tsp(origem, pontos, N=200, max_geracoes=5000, tam_torneio=3,
           p_crossover=0.9, p_mutacao=0.01, n_elite=0,
           criterio_aceitavel=CRITERIO_PADRAO, seed=None):
    """AG para o caixeiro viajante 3D.

    criterio_aceitavel (dict ou None), chaves opcionais e combináveis:
      - "custo_ref" e "delta": para quando melhor_custo <= (1+delta)*custo_ref
        (parou_por = "otimo_aceitavel");
      - "paciencia" e "tol": para quando, em `paciencia` gerações seguidas, o
        melhor custo não melhorar mais que `tol` (relativo)
        (parou_por = "estagnacao").
      None => só max_geracoes.

    Retorna dict(melhor_rota, melhor_custo, geracoes, historico_melhor,
                 historico_medio, parou_por).
    `geracoes` = número de gerações efetivamente executadas.
    """
    rng = np.random.default_rng(seed)
    D = matriz_distancias(origem, pontos)
    k = len(pontos)
    crit = criterio_aceitavel or {}
    alvo = (1 + crit.get("delta", 0.0)) * crit["custo_ref"] if "custo_ref" in crit else None
    paciencia = crit.get("paciencia")
    tol = crit.get("tol", 0.0)

    pop = np.array([rng.permutation(k) for _ in range(N)])
    custos = _custos_pop(pop, D)
    ib = int(np.argmin(custos))
    melhor_rota, melhor_custo = pop[ib].copy(), float(custos[ib])
    hist_melhor, hist_medio = [melhor_custo], [float(custos.mean())]
    ultimo_ganho_ref, sem_melhora = melhor_custo, 0
    parou_por = "max_geracoes"
    g = 0

    if alvo is not None and melhor_custo <= alvo:
        parou_por = "otimo_aceitavel"
    else:
        for g in range(1, max_geracoes + 1):
            n_filhos = N - n_elite
            pais = pop[torneio(custos, n_filhos + (n_filhos % 2), tam_torneio, rng)]
            filhos = pais.copy()
            for i in range(0, len(pais) - 1, 2):
                if rng.random() < p_crossover:
                    filhos[i], filhos[i + 1] = crossover_dois_pontos_perm(pais[i], pais[i + 1], rng)
            filhos = filhos[:n_filhos]
            for i in np.flatnonzero(rng.random(n_filhos) < p_mutacao):
                mutacao_swap(filhos[i], rng)
            if n_elite > 0:
                elite = pop[np.argsort(custos)[:n_elite]]
                filhos = np.vstack([elite, filhos])
            pop = filhos
            custos = _custos_pop(pop, D)

            ib = int(np.argmin(custos))
            if custos[ib] < melhor_custo:
                melhor_custo, melhor_rota = float(custos[ib]), pop[ib].copy()
            hist_melhor.append(melhor_custo)
            hist_medio.append(float(custos.mean()))

            if alvo is not None and melhor_custo <= alvo:
                parou_por = "otimo_aceitavel"
                break
            if paciencia is not None:
                if melhor_custo < ultimo_ganho_ref * (1 - tol):
                    ultimo_ganho_ref, sem_melhora = melhor_custo, 0
                else:
                    sem_melhora += 1
                    if sem_melhora >= paciencia:
                        parou_por = "estagnacao"
                        break

    return {
        "melhor_rota": melhor_rota,
        "melhor_custo": melhor_custo,
        "geracoes": g,
        "historico_melhor": np.array(hist_melhor),
        "historico_medio": np.array(hist_medio),
        "parou_por": parou_por,
    }


# ----------------------------------------------------------------------------
# Verificações unitárias dos operadores
# ----------------------------------------------------------------------------
def verificar_operadores(n_testes=2000, k=160, seed=123):
    """Confere que crossover e mutação SEMPRE geram permutações válidas e que o
    trecho do pai 1 é preservado no filho. Lança AssertionError se falhar."""
    rng = np.random.default_rng(seed)
    for _ in range(n_testes):
        kk = int(rng.integers(2, k + 1))
        p1, p2 = rng.permutation(kk), rng.permutation(kk)
        f1, f2 = crossover_dois_pontos_perm(p1, p2, rng)
        assert eh_permutacao(f1, kk) and eh_permutacao(f2, kk)
        m = mutacao_swap(f1.copy(), rng)
        assert eh_permutacao(m, kk) and (m != f1).sum() == 2
    # caso determinístico: trecho propagado + resto na ordem de p2
    class _R:  # rng falso que devolve cortes fixos (2, 5)
        def choice(self, *a, **kw):
            return np.array([5, 2])
    f1, _ = crossover_dois_pontos_perm(np.arange(8), np.array([7, 6, 5, 4, 3, 2, 1, 0]), _R())
    assert f1.tolist() == [7, 6, 2, 3, 4, 5, 1, 0], f1
    return True


# ----------------------------------------------------------------------------
# Experimento de referência
# ----------------------------------------------------------------------------
CORES = {1: "tab:blue", 2: "tab:orange", 3: "tab:green", 4: "tab:purple"}


def _figuras(origem, pontos, grupos, res, ref, pasta_fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(pasta_fig, exist_ok=True)
    rota = res["melhor_rota"]
    seq = np.vstack([origem, pontos[rota], origem])
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(seq[:, 0], seq[:, 1], seq[:, 2], "-", color="0.45", lw=0.9, label="rota")
    for g in sorted(set(grupos)):
        m = grupos == g
        ax.scatter(*pontos[m].T, s=18, color=CORES.get(g), label=f"região {g}")
    ax.scatter(*origem, s=160, marker="*", color="red", edgecolor="k", label="origem (base)")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(f"Melhor rota do AG — custo {res['melhor_custo']:.1f} "
                 f"({res['geracoes']} gerações, parou por: {res['parou_por']})")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(pasta_fig, "tsp_rota_3d.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(res["historico_melhor"], label="melhor custo (acumulado)")
    ax.plot(res["historico_medio"], label="custo médio da população", alpha=0.7)
    ax.axhline(ref, color="k", ls="--", lw=1, label=f"referência 2-opt ({ref:.1f})")
    ax.set_xlabel("geração"); ax.set_ylabel("comprimento da rota")
    ax.set_title("Convergência do AG — caixeiro viajante 3D")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(pasta_fig, "tsp_convergencia.png"), dpi=150)
    plt.close(fig)


def main():
    verificar_operadores()
    print("Operadores verificados: crossover e mutação geram permutações válidas.")

    origem, pontos, grupos = carregar_pontos(n_por_regiao=40)
    print(f"origem = {origem}, k = {len(pontos)} pontos")

    t0 = time.time()
    ref, _ = custo_referencia(origem, pontos)
    print(f"custo de referência (vizinho mais próximo + 2-opt): {ref:.3f}")

    params = dict(N=PARAMS_REF["N"], max_geracoes=PARAMS_REF["max_geracoes"],
                  tam_torneio=PARAMS_REF["tam_torneio"], p_crossover=PARAMS_REF["p_crossover"],
                  p_mutacao=0.01, n_elite=PARAMS_REF["n_elite"],
                  criterio_aceitavel=dict(CRITERIO_PADRAO), seed=PARAMS_REF["seed"])
    t0 = time.time()
    res = ga_tsp(origem, pontos, **params)
    dt = time.time() - t0
    custo_check = custo_rota(res["melhor_rota"], origem, pontos)
    assert abs(custo_check - res["melhor_custo"]) < 1e-6
    assert eh_permutacao(res["melhor_rota"], len(pontos))
    print(f"AG: custo {res['melhor_custo']:.3f} em {res['geracoes']} gerações "
          f"({res['parou_por']}), {dt:.1f}s; razão p/ referência = {res['melhor_custo']/ref:.3f}")

    _figuras(origem, pontos, grupos, res, ref, os.path.join(RAIZ, "figures"))
    os.makedirs(os.path.join(RAIZ, "results"), exist_ok=True)
    rota = res["melhor_rota"]
    trocas = int((np.diff(grupos[rota]) != 0).sum())
    saida = {
        "n_por_regiao": 40, "k_pontos": int(len(pontos)), "origem": origem.tolist(),
        "parametros": {kk: v for kk, v in params.items()},
        "custo_referencia_2opt": ref,
        "melhor_custo": res["melhor_custo"],
        "razao_custo_referencia": res["melhor_custo"] / ref,
        "geracoes": res["geracoes"], "parou_por": res["parou_por"],
        "tempo_s": dt,
        "trocas_de_regiao_na_rota": trocas,
        "melhor_rota": rota.tolist(),
        "historico_melhor": res["historico_melhor"].tolist(),
        "historico_medio": res["historico_medio"].tolist(),
    }
    with open(os.path.join(RAIZ, "results", "tsp_ga.json"), "w") as f:
        json.dump(saida, f, ensure_ascii=False, indent=1)
    return saida


PARAMS_REF = {"N": 200, "max_geracoes": 5000, "tam_torneio": 3,
              "p_crossover": 0.9, "n_elite": 0, "seed": 42}

if __name__ == "__main__":
    main()
