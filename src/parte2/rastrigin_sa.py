"""Parte 2.3 (lado da comparação): métodos de solução única e baixa memória
aplicados à função de Rastrigin com n = 50.

    f(x) = 10·n + Σ (x_i² − 10·cos(π·x_i)),   x_i ∈ [-5.12, 5.12]

O enunciado pede "qualquer um dos métodos de busca que custam menos da memória
e que foram estudados em sala" para comparar com o AG. Escolhemos:

* Têmpera Simulada (Simulated Annealing, SA) para variáveis contínuas — método
  principal. Guarda apenas a solução corrente, o candidato e a melhor solução
  (3 vetores de n reais => O(n) memória), contra O(N·n) do AG (população N).
* Busca Local Aleatória (LRS) — linha de base simples, exatamente como vista em
  sala: candidato = x_best + N(0, σ) em todas as coordenadas, aceita só se melhor.

Nenhuma biblioteca de otimização é usada; apenas numpy.
Todos os algoritmos contam *avaliações da função objetivo* para usar o mesmo
orçamento do AG (200.000 avaliações).
"""
import json
import os
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.parte2.rastrigin import LOWER, N_DIM, UPPER, rastrigin  # noqa: E402
else:
    from .rastrigin import LOWER, N_DIM, UPPER, rastrigin

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BYTES_FLOAT = 8


def _registrar(hist, avals, f_best, passo):
    """Subamostra o histórico (melhor f × avaliações) a cada `passo` avaliações."""
    if avals % passo == 0:
        hist.append((avals, float(f_best)))


# ---------------------------------------------------------------------------
# Têmpera Simulada contínua
# ---------------------------------------------------------------------------
def sa_continuo(max_avaliacoes=200_000, T0=1.0, T_final=1e-6, alfa=None,
                sigma=2.0, sigma_final=0.01, k_coords=1, n=N_DIM,
                seed=None, passo_hist=1000):
    """Têmpera Simulada para variáveis contínuas.

    Perturbação: escolhe `k_coords` coordenadas aleatórias e soma N(0, σ_t) a
    cada uma (k_coords=None => todas as coordenadas, versão "de sala");
    candidato fora de [LOWER, UPPER] é recortado para o limite.
    Aceitação (critério de Metropolis): se Δ = f(y) − f(x) ≤ 0 aceita; senão
    aceita com probabilidade exp(−Δ / T).
    Resfriamento geométrico: T ← alfa·T a cada avaliação. Se `alfa` for None,
    é calculado para que T vá de T0 até T_final ao fim do orçamento:
    alfa = (T_final / T0)^(1 / max_avaliacoes).
    O passo σ também decai geometricamente de `sigma` até `sigma_final`
    (exploração no início, refinamento no fim).
    """
    rng = np.random.default_rng(seed)
    t_ini = time.perf_counter()
    if alfa is None:
        alfa = (T_final / T0) ** (1.0 / max_avaliacoes)
    beta_sigma = (sigma_final / sigma) ** (1.0 / max_avaliacoes)

    x = rng.uniform(LOWER, UPPER, size=n)          # solução corrente
    fx = rastrigin(x)
    x_best, f_best = x.copy(), fx                  # melhor solução encontrada
    avals = 1
    hist = [(1, float(f_best))]
    T, s = T0, sigma
    y = np.empty_like(x)                           # buffer do candidato

    while avals < max_avaliacoes:
        y[:] = x
        if k_coords is None:
            y += rng.normal(0.0, s, size=n)
        else:
            idx = rng.integers(0, n, size=k_coords)
            y[idx] += rng.normal(0.0, s, size=k_coords)
        np.clip(y, LOWER, UPPER, out=y)
        fy = rastrigin(y)
        avals += 1

        delta = fy - fx
        if delta <= 0 or rng.random() < np.exp(-delta / T):
            x, y = y, x                            # troca de buffers (sem alocar)
            fx = fy
            if fx < f_best:
                x_best[:] = x
                f_best = fx
        T *= alfa
        s *= beta_sigma
        _registrar(hist, avals, f_best, passo_hist)

    if hist[-1][0] != avals:
        hist.append((avals, float(f_best)))
    return {
        "melhor_x": x_best,
        "melhor_f": float(f_best),
        "historico_melhor": hist,
        "avaliacoes": avals,
        "tempo_s": time.perf_counter() - t_ini,
        # x corrente, candidato y e x_best: 3 vetores de n floats de 64 bits
        "memoria_aprox_bytes": 3 * n * BYTES_FLOAT,
    }


# ---------------------------------------------------------------------------
# Busca Local Aleatória (LRS) — linha de base
# ---------------------------------------------------------------------------
def lrs_continuo(max_avaliacoes=200_000, sigma=0.03, n=N_DIM, seed=None,
                 passo_hist=1000):
    """LRS como vista em sala: x0 ~ U(LOWER, UPPER); candidato
    y = x_best + N(0, σ) (todas as coordenadas), recortado ao domínio;
    aceita apenas se f(y) < f(x_best). Sem critério de parada antecipada:
    consome todo o orçamento de avaliações (mesmo orçamento do AG)."""
    rng = np.random.default_rng(seed)
    t_ini = time.perf_counter()
    x_best = rng.uniform(LOWER, UPPER, size=n)
    f_best = rastrigin(x_best)
    avals = 1
    hist = [(1, float(f_best))]
    while avals < max_avaliacoes:
        y = np.clip(x_best + rng.normal(0.0, sigma, size=n), LOWER, UPPER)
        fy = rastrigin(y)
        avals += 1
        if fy < f_best:
            x_best, f_best = y, fy
        _registrar(hist, avals, f_best, passo_hist)
    if hist[-1][0] != avals:
        hist.append((avals, float(f_best)))
    return {
        "melhor_x": x_best,
        "melhor_f": float(f_best),
        "historico_melhor": hist,
        "avaliacoes": avals,
        "tempo_s": time.perf_counter() - t_ini,
        # x_best e candidato y: 2 vetores de n floats
        "memoria_aprox_bytes": 2 * n * BYTES_FLOAT,
    }


# ---------------------------------------------------------------------------
# Ajuste de hiperparâmetros (busca em grade curta, orçamento reduzido)
# ---------------------------------------------------------------------------
def ajustar(orcamento=50_000, seeds=(100, 101, 102)):
    """Grade pequena avaliada com orçamento reduzido e sementes distintas das
    usadas no experimento final (evita "ajustar no conjunto de teste")."""
    linhas = []

    def media(fn, **kw):
        fs = [fn(max_avaliacoes=orcamento, seed=s, **kw)["melhor_f"] for s in seeds]
        return float(np.mean(fs)), float(np.std(fs))

    for k in (None, 1, 3):
        for sigma in (0.3, 1.0, 2.0, 3.0):
            for T0 in (0.3, 1.0, 10.0, 50.0):
                m, d = media(sa_continuo, k_coords=k, sigma=sigma, T0=T0)
                cfg = {"k_coords": k, "sigma": sigma, "T0": T0}
                linhas.append(("SA", cfg, m, d))
                print(f"SA  {cfg} -> {m:9.3f} ± {d:7.3f}", flush=True)
    # Etapa 2: com (k=1, σ0=2, T0=1) fixos, ajusta o fim do resfriamento
    # (T_final) e o passo final (σ_final), que controlam o refinamento.
    for T_final in (1e-3, 1e-4, 1e-5, 1e-6):
        for sigma_final in (0.05, 0.01):
            m, d = media(sa_continuo, k_coords=1, sigma=2.0, T0=1.0,
                         T_final=T_final, sigma_final=sigma_final)
            cfg = {"k_coords": 1, "sigma": 2.0, "T0": 1.0,
                   "T_final": T_final, "sigma_final": sigma_final}
            linhas.append(("SA", cfg, m, d))
            print(f"SA  {cfg} -> {m:9.6f} ± {d:9.6f}", flush=True)
    for sigma in (0.01, 0.03, 0.1, 0.3, 1.0):
        m, d = media(lrs_continuo, sigma=sigma)
        cfg = {"sigma": sigma}
        linhas.append(("LRS", cfg, m, d))
        print(f"LRS {cfg} -> {m:9.3f} ± {d:7.3f}", flush=True)
    return linhas


# ---------------------------------------------------------------------------
# Experimento final
# ---------------------------------------------------------------------------
def _curva_media(resultados):
    """Curva média de melhor f × avaliações (todas as execuções têm a mesma grade)."""
    avals = [a for a, _ in resultados[0]["historico_melhor"]]
    F = np.array([[f for _, f in r["historico_melhor"]] for r in resultados])
    return avals, F.mean(axis=0), F.std(axis=0)


def _resumo(resultados):
    fs = np.array([r["melhor_f"] for r in resultados])
    ts = np.array([r["tempo_s"] for r in resultados])
    return {
        "media": float(fs.mean()), "desvio": float(fs.std()),
        "melhor": float(fs.min()), "pior": float(fs.max()),
        "mediana": float(np.median(fs)),
        "tempo_medio_s": float(ts.mean()),
        "memoria_aprox_bytes": int(resultados[0]["memoria_aprox_bytes"]),
    }


def main(n_exec=10, max_avaliacoes=200_000, cfg_sa=None, cfg_lrs=None, fazer_ajuste=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg_sa = cfg_sa or {"T0": 1.0, "T_final": 1e-6, "sigma": 2.0,
                        "sigma_final": 0.01, "k_coords": 1}
    cfg_lrs = cfg_lrs or {"sigma": 0.03}
    os.makedirs(os.path.join(RAIZ, "results"), exist_ok=True)
    os.makedirs(os.path.join(RAIZ, "figures"), exist_ok=True)

    ajuste = ajustar() if fazer_ajuste else []

    seeds = list(range(n_exec))
    res = {"SA": [], "LRS": []}
    for s in seeds:
        res["SA"].append(sa_continuo(max_avaliacoes=max_avaliacoes, seed=s, **cfg_sa))
        res["LRS"].append(lrs_continuo(max_avaliacoes=max_avaliacoes, seed=s, **cfg_lrs))
        print(f"semente {s}: SA f={res['SA'][-1]['melhor_f']:.4f} "
              f"({res['SA'][-1]['tempo_s']:.1f}s) | LRS f={res['LRS'][-1]['melhor_f']:.4f}",
              flush=True)

    saida = {"funcao": "Rastrigin (cos(pi*x))", "n": N_DIM,
             "dominio": [LOWER, UPPER], "max_avaliacoes": max_avaliacoes,
             "sementes": seeds, "metodos": {}}
    fig, ax = plt.subplots(figsize=(8, 5))
    cores = {"SA": "#1f6fb4", "LRS": "#d9822b"}
    for nome, cfg in (("SA", cfg_sa), ("LRS", cfg_lrs)):
        avals, med, dp = _curva_media(res[nome])
        saida["metodos"][nome] = {
            "hiperparametros": cfg,
            "resumo": _resumo(res[nome]),
            "f_final_por_semente": {str(s): r["melhor_f"] for s, r in zip(seeds, res[nome])},
            "curva_media": {"avaliacoes": avals, "melhor_f_medio": med.tolist(),
                            "desvio": dp.tolist()},
        }
        ax.plot(avals, med, color=cores[nome], label=f"{nome} (média de {n_exec} execuções)")
        ax.fill_between(avals, np.maximum(med - dp, med * 0.05), med + dp,
                        color=cores[nome], alpha=0.2)
    if ajuste:
        saida["ajuste"] = [{"metodo": m, "config": c, "media": a, "desvio": d}
                           for m, c, a, d in ajuste]
    ax.set_yscale("log")
    ax.set_xlabel("Avaliações da função objetivo")
    ax.set_ylabel("Melhor f(x) encontrado (escala log)")
    ax.set_title(f"Rastrigin n={N_DIM}: convergência da Têmpera Simulada e da LRS")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RAIZ, "figures", "rastrigin_sa_convergencia.png"), dpi=150)

    with open(os.path.join(RAIZ, "results", "rastrigin_sa.json"), "w", encoding="utf-8") as fh:
        json.dump(saida, fh, ensure_ascii=False, indent=2)
    return saida


if __name__ == "__main__":
    main(fazer_ajuste="--sem-ajuste" not in sys.argv)
