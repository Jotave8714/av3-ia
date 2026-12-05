"""Utilitários de experimento: R rodadas, moda das soluções, busca de hiperparâmetro."""
from collections import Counter

import numpy as np

from .algoritmos import ALGORITMOS
from .funcoes import PROBLEMAS


def rodar(problema_id, alg, R=100, seed=0, casas=3, **hp):
    """Executa `alg` R vezes no problema e devolve lista de resultados + moda.

    A moda é calculada sobre as soluções arredondadas em `casas` casas decimais
    (valores contínuos raramente se repetem exatamente)."""
    p = PROBLEMAS[problema_id]
    rng = np.random.default_rng(seed)
    resultados = [ALGORITMOS[alg](p, rng=rng, **hp) for _ in range(R)]
    chaves = [tuple(np.round(r["x"], casas)) + (round(r["f"], casas),) for r in resultados]
    (moda, freq), = Counter(chaves).most_common(1)
    return {
        "problema": problema_id,
        "alg": alg,
        "hp": hp,
        "resultados": resultados,
        "moda_x": moda[:-1],
        "moda_f": moda[-1],
        "freq_moda": freq,
        "f_vals": np.array([r["f"] for r in resultados]),
    }


def encontra_otimo(res, f_otimo, tol=1e-2):
    """True se a moda da função objetivo está a `tol` do ótimo de referência."""
    return abs(res["moda_f"] - f_otimo) <= tol


def menor_hiperparametro(problema_id, alg, nome_hp, valores, f_otimo, R=100, seed=0, tol=1e-2, **fixos):
    """Varre `valores` em ordem crescente e devolve o menor que leva a moda ao ótimo.
    Retorna (valor_encontrado ou None, lista de (valor, moda_f, freq))."""
    tabela = []
    for v in sorted(valores):
        res = rodar(problema_id, alg, R=R, seed=seed, **{nome_hp: v}, **fixos)
        tabela.append((v, res["moda_f"], res["freq_moda"]))
        if encontra_otimo(res, f_otimo, tol):
            return v, tabela
    return None, tabela
