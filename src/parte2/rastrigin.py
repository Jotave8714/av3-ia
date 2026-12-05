"""Função objetivo comum (Parte 2.3) — Rastrigin modificada, n = 50.

f(x) = 10·n + Σ_{i=1..n} (x_i² − 10·cos(π·x_i))

Observação: o enunciado usa cos(π·x_i) (e não cos(2π·x_i) da Rastrigin
clássica); implementamos exatamente como dado. Mínimo global: f = 0 em x = 0.
O domínio não é especificado; adotamos o domínio padrão da Rastrigin,
x_i ∈ [-5.12, 5.12].

Este módulo é compartilhado pelo AG (ga_rastrigin.py) e pelo método de baixa
memória (rastrigin_sa.py) para permitir uma comparação justa.
"""
import numpy as np

N_DIM = 50
LOWER = -5.12
UPPER = 5.12


def rastrigin(x):
    """Avalia um único vetor x (shape (n,))."""
    x = np.asarray(x, dtype=float)
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(np.pi * x))


def rastrigin_pop(X):
    """Avalia uma população X (shape (pop, n)); retorna vetor (pop,)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return 10 * X.shape[1] + np.sum(X ** 2 - 10 * np.cos(np.pi * X), axis=1)
