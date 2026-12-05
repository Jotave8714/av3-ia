"""Parte 2.3 — Algoritmo Genético não canônico (codificação real) para a
função de Rastrigin modificada (n = 50), definida em rastrigin.py.

Componentes (todos implementados aqui, sem bibliotecas de AG):
  * Representação: vetor real x ∈ [LOWER, UPPER]^n.
  * Seleção: torneio de tamanho `tam_torneio` (padrão 2).
  * Recombinação: SBX (Simulated Binary Crossover, Deb & Agrawal 1995) com
    índice de distribuição η = 1, na versão com tratamento de limites
    (Deb & Goyal 1996 / implementação do NSGA-II): a distribuição do fator de
    espalhamento β é truncada para que os filhos nunca saiam de [LOWER, UPPER].
  * Mutação: gaussiana, x_i ← x_i + N(0, σ²) com probabilidade p_mut por gene,
    seguida de "clipping" aos limites.
  * Elitismo: os `n_elite` melhores indivíduos da geração anterior são copiados
    para a próxima (substituem os piores filhos).
"""
import time

import numpy as np

from .rastrigin import LOWER, N_DIM, UPPER, rastrigin_pop


# ---------------------------------------------------------------------------
# Operadores
# ---------------------------------------------------------------------------
def selecao_torneio(f, n_sel, tam, rng):
    """Retorna `n_sel` índices escolhidos por torneio (minimização)."""
    cand = rng.integers(0, len(f), size=(n_sel, tam))
    venc = np.argmin(f[cand], axis=1)
    return cand[np.arange(n_sel), venc]


def sbx(p1, p2, eta, rng, lo=LOWER, hi=UPPER, p_var=0.5):
    """SBX com limites, vetorizado. p1, p2: arrays (m, n) de pais pareados.

    Para cada gene (com prob. p_var e se os pais diferem) sorteia u ~ U(0,1) e
    calcula β_q a partir da distribuição polinomial de índice η, truncada de
    modo que y1 ≥ lo e y2 ≤ hi:
        β   = 1 + 2·(y1−lo)/(y2−y1)        (resp. 1 + 2·(hi−y2)/(y2−y1))
        α   = 2 − β^{−(η+1)}
        β_q = (u·α)^{1/(η+1)}               se u ≤ 1/α
              (1/(2 − u·α))^{1/(η+1)}       caso contrário
        c   = 0.5·[(y1+y2) ∓ β_q·(y2−y1)]
    Retorna dois arrays de filhos (m, n).
    """
    c1, c2 = p1.copy(), p2.copy()
    m, n = p1.shape
    y1 = np.minimum(p1, p2)
    y2 = np.maximum(p1, p2)
    dif = y2 - y1
    ativo = (rng.random((m, n)) <= p_var) & (dif > 1e-14)
    if not ativo.any():
        return c1, c2
    y1a, y2a, da = y1[ativo], y2[ativo], dif[ativo]
    e1 = 1.0 / (eta + 1.0)

    def beta_q(beta, u):
        alpha = 2.0 - beta ** (-(eta + 1.0))
        return np.where(u <= 1.0 / alpha,
                        (u * alpha) ** e1,
                        (1.0 / (2.0 - u * alpha)) ** e1)

    u = rng.random(da.shape)
    bq1 = beta_q(1.0 + 2.0 * (y1a - lo) / da, u)
    bq2 = beta_q(1.0 + 2.0 * (hi - y2a) / da, u)
    f1 = np.clip(0.5 * ((y1a + y2a) - bq1 * da), lo, hi)
    f2 = np.clip(0.5 * ((y1a + y2a) + bq2 * da), lo, hi)
    # troca aleatória de qual filho recebe cada valor (evita viés posicional)
    troca = rng.random(da.shape) < 0.5
    a = np.where(troca, f2, f1)
    b = np.where(troca, f1, f2)
    c1[ativo], c2[ativo] = a, b
    return c1, c2


def mutacao_gaussiana(X, sigma, p_mut, rng, lo=LOWER, hi=UPPER):
    """Perturba cada gene com prob. p_mut por N(0, σ²); aplica clipping."""
    mask = rng.random(X.shape) < p_mut
    X = X + mask * rng.normal(0.0, sigma, X.shape)
    return np.clip(X, lo, hi)


# ---------------------------------------------------------------------------
# AG
# ---------------------------------------------------------------------------
def ga_real(N=100, max_geracoes=1000, max_avaliacoes=None, eta=1.0,
            sigma_mut=0.1, p_mut=1.0 / N_DIM, tam_torneio=2, n_elite=2,
            p_cross=0.9, n=N_DIM, seed=None):
    """AG de codificação real para minimizar a Rastrigin modificada.

    Critério de parada: `max_geracoes` gerações OU `max_avaliacoes` avaliações
    da função objetivo (o que ocorrer primeiro). A população inicial conta N
    avaliações; cada geração consome N − n_elite avaliações (elites não são
    reavaliados). Se a próxima geração ultrapassasse o orçamento, só a fração
    que cabe é avaliada (os demais filhos são descartados), de modo que o
    orçamento é respeitado exatamente.

    Retorna dict com melhor_x, melhor_f, historico_melhor (melhor f após cada
    geração, incluindo a geração 0), historico_avaliacoes (avaliações
    acumuladas correspondentes), avaliacoes, tempo_s e geracoes.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if max_avaliacoes is None:
        max_avaliacoes = np.inf
    n_elite = int(min(n_elite, N))

    P = rng.uniform(LOWER, UPPER, size=(N, n))
    F = rastrigin_pop(P)
    aval = N
    i_best = int(np.argmin(F))
    melhor_x, melhor_f = P[i_best].copy(), float(F[i_best])
    hist_f, hist_av = [melhor_f], [aval]
    g = 0

    n_filhos = N - n_elite
    while g < max_geracoes and aval < max_avaliacoes:
        restante = max_avaliacoes - aval
        n_aval = int(min(n_filhos, restante))
        if n_aval <= 0:
            break
        # --- seleção de pais (pares) ---
        n_pares = (n_filhos + 1) // 2
        idx = selecao_torneio(F, 2 * n_pares, tam_torneio, rng)
        p1, p2 = P[idx[0::2]], P[idx[1::2]]
        # --- recombinação SBX (com prob. p_cross por par) ---
        c1, c2 = sbx(p1, p2, eta, rng)
        sem_cross = rng.random(n_pares) >= p_cross
        c1[sem_cross], c2[sem_cross] = p1[sem_cross], p2[sem_cross]
        filhos = np.vstack([c1, c2])[:n_filhos]
        # --- mutação gaussiana ---
        filhos = mutacao_gaussiana(filhos, sigma_mut, p_mut, rng)
        filhos = filhos[:n_aval]
        Ff = rastrigin_pop(filhos)
        aval += n_aval
        # --- substituição geracional + elitismo ---
        if n_elite > 0:
            el = np.argsort(F)[:n_elite]
            P = np.vstack([P[el], filhos])
            F = np.concatenate([F[el], Ff])
        else:
            P, F = filhos, Ff
        g += 1
        i_best = int(np.argmin(F))
        if F[i_best] < melhor_f:
            melhor_f, melhor_x = float(F[i_best]), P[i_best].copy()
        hist_f.append(melhor_f)
        hist_av.append(aval)
        if n_aval < n_filhos:  # orçamento esgotado no meio da geração
            break

    return {
        "melhor_x": melhor_x,
        "melhor_f": melhor_f,
        "historico_melhor": np.array(hist_f),
        "historico_avaliacoes": np.array(hist_av),
        "avaliacoes": int(aval),
        "tempo_s": time.perf_counter() - t0,
        "geracoes": g,
    }
