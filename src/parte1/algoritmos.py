"""Hill Climbing, Local Random Search (LRS) e Global Random Search (GRS).

Implementação própria (sem bibliotecas de otimização). Todos os algoritmos:
- respeitam a restrição caixa (candidato fora do limite é recortado para o limite);
- param em `max_it` iterações (padrão 1000) ou antecipadamente se não houver
  melhoria em `t` iterações consecutivas;
- retornam um dicionário {x, f, iteracoes, historico}.
"""
import numpy as np

from .funcoes import Problema


def _melhor(a, b, maximizar):
    """True se o valor `a` é estritamente melhor que `b`."""
    return a > b if maximizar else a < b


def _restringir(y, p: Problema):
    """Teste de restrição caixa: valores fora de [lower, upper] voltam ao limite."""
    return np.clip(y, p.lower, p.upper)


def _laco(p: Problema, x0, gerar, max_it, t):
    x_best = x0
    f_best = p.f(x_best)
    historico = [f_best]
    sem_melhora = 0
    it = 0
    for it in range(1, max_it + 1):
        y = _restringir(gerar(x_best), p)
        f_y = p.f(y)
        if _melhor(f_y, f_best, p.maximizar):
            x_best, f_best = y, f_y
            sem_melhora = 0
        else:
            sem_melhora += 1
        historico.append(f_best)
        if sem_melhora >= t:
            break
    return {"x": x_best, "f": float(f_best), "iteracoes": it, "historico": historico}


def hill_climbing(p: Problema, eps=0.1, max_it=1000, t=100, rng=None):
    """Subida de encosta. Ponto inicial = limite inferior do domínio.
    Vizinhança: y ~ U(x_best - eps, x_best + eps), i.e. |x_best - y| <= eps."""
    rng = rng or np.random.default_rng()
    x0 = p.lower.copy()
    return _laco(p, x0, lambda x: x + rng.uniform(-eps, eps, size=x.shape), max_it, t)


def lrs(p: Problema, sigma=0.5, max_it=1000, t=100, rng=None):
    """Busca local aleatória. x0 ~ U(lower, upper); y = x_best + N(0, sigma)."""
    rng = rng or np.random.default_rng()
    x0 = rng.uniform(p.lower, p.upper)
    return _laco(p, x0, lambda x: x + rng.normal(0.0, sigma, size=x.shape), max_it, t)


def grs(p: Problema, max_it=1000, t=100, rng=None):
    """Busca aleatória global. Todo candidato ~ U(lower, upper) (não usa sigma)."""
    rng = rng or np.random.default_rng()
    x0 = rng.uniform(p.lower, p.upper)
    return _laco(p, x0, lambda x: rng.uniform(p.lower, p.upper), max_it, t)


ALGORITMOS = {"HC": hill_climbing, "LRS": lrs, "GRS": grs}
